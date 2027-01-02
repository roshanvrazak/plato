(function () {
  'use strict';

  const STEPS = [
    {
      name: 'Chat',
      intro: 'Send a live JSON chat completion request through the gateway as the active Demo Tenant.',
    },
    {
      name: 'Policies',
      intro: 'Inspect gateway policy rejections for denied models, token buckets, and daily spend budgets.',
    },
    {
      name: 'Retrieval',
      intro: 'Upload synthetic documents and query the tenant-isolated handbook index.',
    },
    {
      name: 'Evidence',
      intro: 'Match browser outcomes to request IDs, trace IDs, and recorded usage.',
    },
  ];

  const DEFAULT_PROMPT = 'Explain why an LLM gateway rate-limits requests.';
  const DEMO_INDEX_NAME = 'handbook';
  const DEFAULT_RAG_QUERY = 'What is the review window?';
  const POLICY_PRESETS = [
    {
      id: 'deny-model',
      label: 'Deny model',
      description: 'Requests an unpermitted model (403 allowlist denial — Tenant A or B).',
    },
    {
      id: 'token-limit',
      label: 'Hit token rate limit',
      description: 'Exceeds Tenant A chat token bucket (429 rate_limit_exceeded, bucket: tokens).',
    },
    {
      id: 'spend-budget',
      label: 'Exceed spend budget',
      description: 'Exceeds Tenant B London-day simulated budget (429 daily_budget_exceeded).',
    },
  ];
  const RAG_SAMPLES = {
    A: {
      text: 'onboarding-tenant-a.txt',
      pdf: 'operations-tenant-a.pdf',
    },
    B: {
      text: 'onboarding-tenant-b.txt',
      pdf: 'operations-tenant-b.pdf',
    },
  };

  const els = {
    headerControls: document.getElementById('header-controls'),
    runBadge: document.getElementById('run-badge'),
    freshRunBtn: document.getElementById('fresh-run-btn'),
    logoutBtn: document.getElementById('logout-btn'),
    authView: document.getElementById('auth-view'),
    authLockedNotice: document.getElementById('auth-locked-notice'),
    loginForm: document.getElementById('login-form'),
    passphraseInput: document.getElementById('passphrase-input'),
    loginBtn: document.getElementById('login-btn'),
    loginError: document.getElementById('login-error'),
    workspaceView: document.getElementById('workspace-view'),
    position: document.getElementById('position'),
    runNotice: document.getElementById('run-notice'),
    stepNav: document.getElementById('step-nav'),
    activePanel: document.getElementById('active-panel'),
    evidenceContent: document.getElementById('evidence-content'),
  };

  let session = {
    authenticated: false,
    session_locked: false,
    active_tenant: null,
    run_id: null,
    run_number: null,
    busy: false,
    reset_in_progress: false,
    telemetry_links: {},
    tenant_profiles: {},
  };

  let activeStep = 0;
  let activeGeneration = 0;
  let activeAbortController = null;
  let resetInProgress = false;
  let runNotice = null;
  let viewStates = new Map();

  function isResetActive() {
    return resetInProgress || Boolean(session.reset_in_progress);
  }

  function isAnyOpPending() {
    if (isResetActive() || session.busy || activeAbortController !== null) {
      return true;
    }
    for (const st of viewStates.values()) {
      if (st.pending || st.policyPending || st.ragPending) return true;
    }
    return false;
  }

  function setRunNotice(kind, text) {
    runNotice = text ? { kind, text } : null;
  }

  function renderRunNotice() {
    if (!runNotice || !runNotice.text) {
      els.runNotice.hidden = true;
      els.runNotice.textContent = '';
      els.runNotice.className = 'notice';
      els.runNotice.setAttribute('role', 'status');
      return;
    }
    els.runNotice.hidden = false;
    els.runNotice.textContent = runNotice.text;
    els.runNotice.className = runNotice.kind === 'error'
      ? 'notice error'
      : (runNotice.kind === 'ok' ? 'notice ok' : 'notice');
    els.runNotice.setAttribute('role', runNotice.kind === 'error' ? 'alert' : 'status');
  }

  function stateKey(runId, tenant) {
    return `${runId}:${tenant}`;
  }

  function getViewState(runId, tenant) {
    const key = stateKey(runId, tenant);
    if (!viewStates.has(key)) {
      viewStates.set(key, {
        prompt: DEFAULT_PROMPT,
        pending: false,
        result: null,
        policyPending: false,
        policyResults: {},
        ragQuery: DEFAULT_RAG_QUERY,
        ragPending: false,
        ragUploadResult: null,
        ragQueryResult: null,
        latest: null,
        spendState: {
          status: 'idle',
          data: null,
          error: null,
          reqSeq: 0,
        },
      });
    }
    return viewStates.get(key);
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === 'className') node.className = v;
        else if (k === 'textContent') node.textContent = String(v);
        else if (k === 'value') node.value = String(v);
        else node.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function currentProfile(tenant) {
    return (session.tenant_profiles && session.tenant_profiles[tenant]) || null;
  }

  function statusSummary(result) {
    if (!result) return 'No request yet';
    if (result.pending) return result.streaming ? 'Streaming…' : 'Sending request…';
    if (result.stopped) return 'Stream stopped';
    if (result.streaming) return 'Streaming…';
    if (result.kind === 'policy') {
      if (result.ok) {
        return `${result.status_code} Allowed`;
      }
      if (result.status_code === 403 && result.policy_type === 'model_denied') {
        return '403 Model denied';
      }
      if (result.status_code === 403) {
        return `${result.status_code} Forbidden`;
      }
      if (result.policy_type === 'token_rate_limit') {
        return `${result.status_code} Rate limited (tokens)`;
      }
      if (result.policy_type === 'request_rate_limit') {
        return `${result.status_code} Rate limited (requests)`;
      }
      if (result.policy_type === 'spend_budget_exceeded') {
        return `${result.status_code} Spend budget exceeded`;
      }
      if (result.policy_type === 'token_allowance_exceeded') {
        return `${result.status_code} Token allowance exceeded`;
      }
      return `${result.status_code} Policy rejected`;
    }
    if (result.kind === 'rag_upload') {
      if (result.ok) {
        if (result.status_code === 200 && (result.outcome === 'noop' || result.outcome === 'already_indexed')) {
          return `${result.status_code} Already indexed`;
        }
        if (result.outcome === 'replaced') {
          return `${result.status_code} Document updated`;
        }
        return `${result.status_code} Document indexed`;
      }
      return `${result.status_code} Upload rejected`;
    }
    if (result.kind === 'rag_query') {
      if (result.ok) {
        const count = Array.isArray(result.results) ? result.results.length : 0;
        return `${result.status_code} ${count} chunk${count === 1 ? '' : 's'} retrieved`;
      }
      if (result.status_code === 404 && result.error_code === 'index_not_found') {
        return '404 Index not found';
      }
      return `${result.status_code} Search rejected`;
    }
    if (result.ok) {
      return result.is_stream ? `${result.status_code} Stream complete` : `${result.status_code} JSON response`;
    }
    return `${result.status_code} Request rejected`;
  }

  function showLoginError(message) {
    if (!message) {
      els.loginError.hidden = true;
      els.loginError.textContent = '';
      return;
    }
    els.loginError.textContent = message;
    els.loginError.hidden = false;
  }

  function applySession(next) {
    const wasAuth = Boolean(session.authenticated);
    const runChanged = Boolean(next.run_id && next.run_id !== session.run_id);
    const tenantChanged = Boolean(next.active_tenant && next.active_tenant !== session.active_tenant);
    if (runChanged || tenantChanged || !next.authenticated) {
      cancelInFlightDisplay();
    }
    if (!next.authenticated || runChanged) {
      viewStates = new Map();
    }
    if (!next.authenticated) {
      setRunNotice(null, '');
    }
    session = next;
    render();
    if (next.authenticated && (!wasAuth || runChanged || tenantChanged)) {
      refreshSpendEvidence(next.active_tenant, next.run_id);
    }
  }

  function cancelInFlightDisplay() {
    activeGeneration += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    if (session.run_id && session.active_tenant) {
      const st = getViewState(session.run_id, session.active_tenant);
      if (st.pending && st.result && st.result.is_stream) {
        st.result = {
          ...st.result,
          pending: false,
          streaming: false,
          stopped: true,
          ok: false,
        };
        st.latest = st.result;
      }
      st.pending = false;
      st.policyPending = false;
      st.ragPending = false;
    }
  }

  function renderAuth() {
    els.headerControls.hidden = true;
    els.workspaceView.hidden = true;
    els.authView.hidden = false;
    els.authLockedNotice.hidden = !session.session_locked;
  }

  function renderStepNav() {
    clearNode(els.stepNav);
    STEPS.forEach((step, index) => {
      const btn = el(
        'button',
        {
          type: 'button',
          'data-step': String(index),
          className: index === activeStep ? 'primary' : '',
          'aria-current': index === activeStep ? 'step' : null,
        },
        el('span', { textContent: `0${index + 1}` }),
        step.name,
      );
      els.stepNav.appendChild(btn);
    });
  }

  function makeDetailRow(label, value) {
    return el(
      'div',
      { className: 'detail-item' },
      el('span', { className: 'evidence-label', textContent: label }),
      el('code', { textContent: value }),
    );
  }

  function renderChatResult(container, st) {
    clearNode(container);
    if (st.pending && !(st.result && st.result.is_stream)) {
      container.appendChild(el('div', { role: 'status', className: 'status', textContent: 'Sending request…' }));
      container.appendChild(el('p', { className: 'muted', textContent: 'Waiting for gateway JSON response…' }));
      return;
    }

    const res = st.result;
    if (!res) {
      container.appendChild(el('p', { className: 'muted', textContent: 'No result yet. Enter a prompt and run chat.' }));
      return;
    }

    const statusClass = res.stopped
      ? 'status stopped'
      : (res.streaming || res.pending || res.ok ? 'status' : 'status rejected');
    const statusEl = el('div', {
      role: 'status',
      className: statusClass,
      textContent: statusSummary(res),
    });
    container.appendChild(statusEl);

    let outputText;
    if (res.streaming || res.stopped || res.ok) {
      outputText = res.content || (res.streaming ? 'Waiting for first chunk…' : '(Empty completion)');
    } else {
      outputText = res.error || 'Request failed';
    }
    container.appendChild(el('div', { className: 'result-output', textContent: outputText }));

    if (!res.ok && !res.streaming && !res.stopped && res.retry_after) {
      container.appendChild(
        el('p', {
          className: 'notice',
          textContent: `Retry after ${res.retry_after}s before trying again.`,
        }),
      );
    }

    const details = el('details', null, el('summary', { textContent: 'Request details' }));
    const list = el('div', { className: 'detail-list' });
    if (res.status_code) {
      list.appendChild(makeDetailRow('HTTP status', String(res.status_code)));
    }
    if (res.model) {
      list.appendChild(makeDetailRow('Model', res.model));
    }
    list.appendChild(makeDetailRow('Pricing', res.simulated_price ? 'Simulated price' : 'Free local alias'));
    if (res.is_stream && typeof res.chunk_count === 'number') {
      list.appendChild(makeDetailRow('Chunks received', String(res.chunk_count)));
    }
    if (res.request_id) {
      list.appendChild(makeDetailRow('Request ID', res.request_id));
    }
    if (res.trace_id) {
      list.appendChild(makeDetailRow('Trace ID', res.trace_id));
    }
    if (res.retry_after) {
      list.appendChild(makeDetailRow('Retry-After', `${res.retry_after}s`));
    }
    if (res.error) {
      list.appendChild(makeDetailRow('Error', res.error));
    }
    if (res.raw_detail) {
      list.appendChild(makeDetailRow('Detail', res.raw_detail));
    }
    details.appendChild(list);
    container.appendChild(details);
  }

  function policyBadgeClass(res) {
    if (res.ok) return 'status policy-allowed';
    if (res.policy_type === 'spend_budget_exceeded') return 'status policy-budget';
    if (res.policy_type === 'token_rate_limit' || res.policy_type === 'request_rate_limit') {
      return 'status policy-rate';
    }
    return 'status rejected';
  }

  function formatPolicyRetryGuidance(res) {
    const fields = res.policy_fields || {};
    const secs = res.retry_after || (fields.retry_after_seconds !== undefined ? String(fields.retry_after_seconds) : null);
    if (!secs) return null;
    if (res.policy_type === 'spend_budget_exceeded') {
      return `Retry after ${secs}s (until next Europe/London midnight).`;
    }
    return `Retry after ${secs}s before trying again.`;
  }

  function renderPolicyResults(container, st) {
    clearNode(container);
    if (st.policyPending) {
      container.appendChild(
        el('div', { role: 'status', className: 'status', textContent: 'Checking policy against gateway…' }),
      );
    }

    const entries = POLICY_PRESETS
      .map((preset) => [preset, st.policyResults && st.policyResults[preset.id]])
      .filter(([, res]) => Boolean(res));

    if (!entries.length) {
      if (!st.policyPending) {
        container.appendChild(
          el('p', {
            className: 'muted',
            textContent: `No policy checks run for Tenant ${session.active_tenant} in this Demo Run yet.`,
          }),
        );
      }
      return;
    }

    const list = el('div', { className: 'policy-list' });
    for (const [preset, res] of entries) {
      const fields = res.policy_fields || {};
      const cardHeader = el(
        'div',
        { className: 'policy-card-header' },
        el('div', {
          role: 'status',
          className: policyBadgeClass(res),
          textContent: statusSummary(res),
        }),
        el('span', { className: 'meta-pill', textContent: preset.label }),
        res.model ? el('code', { textContent: res.model }) : null,
        res.simulated_price
          ? el('span', { className: 'price-badge simulated', textContent: 'Simulated price' })
          : null,
      );

      const card = el('article', {
        className: 'policy-card',
        id: `policy-card-${preset.id}`,
      }, cardHeader);

      if (res.ok) {
        card.appendChild(
          el('p', {
            className: 'result-output',
            textContent: res.content || 'Gateway allowed this request (no rejection returned).',
          }),
        );
      } else {
        const messageText = fields.detail || res.error || 'Policy rejected request';
        if (res.policy_type === 'model_denied' || res.status_code === 403) {
          card.appendChild(el('p', { className: 'result-output', textContent: messageText }));
        } else {
          const grid = el('div', { className: 'detail-list' });
          if (fields.type) grid.appendChild(makeDetailRow('Error type', String(fields.type)));
          if (fields.bucket) grid.appendChild(makeDetailRow('Bucket', String(fields.bucket)));
          if (fields.tokens_remaining !== undefined) {
            grid.appendChild(makeDetailRow('Tokens remaining', String(fields.tokens_remaining)));
          }
          if (fields.reason) grid.appendChild(makeDetailRow('Reason', String(fields.reason)));
          if (fields.spent_today_pence !== undefined) {
            grid.appendChild(makeDetailRow('spent_today_pence', String(fields.spent_today_pence)));
          }
          if (fields.budget_pence !== undefined) {
            grid.appendChild(makeDetailRow('budget_pence', String(fields.budget_pence)));
          }
          if (fields.estimated_cost_pence !== undefined) {
            grid.appendChild(makeDetailRow('estimated_cost_pence', String(fields.estimated_cost_pence)));
          }
          if (fields.tokens_used !== undefined) {
            grid.appendChild(makeDetailRow('tokens_used', String(fields.tokens_used)));
          }
          if (fields.daily_token_budget !== undefined) {
            grid.appendChild(makeDetailRow('daily_token_budget', String(fields.daily_token_budget)));
          }
          if (fields.retry_after_seconds !== undefined) {
            grid.appendChild(makeDetailRow('retry_after_seconds', `${fields.retry_after_seconds}s`));
          }
          if (!grid.hasChildNodes()) {
            card.appendChild(el('p', { className: 'result-output', textContent: messageText }));
          } else {
            card.appendChild(grid);
          }
        }
      }

      const retryGuidance = !res.ok ? formatPolicyRetryGuidance(res) : null;
      if (retryGuidance) {
        card.appendChild(el('p', { className: 'notice', textContent: retryGuidance }));
      }

      const details = el('details', null, el('summary', { textContent: 'Policy details' }));
      const dlist = el('div', { className: 'detail-list' });
      dlist.appendChild(makeDetailRow('HTTP status', String(res.status_code)));
      dlist.appendChild(makeDetailRow('Policy outcome', String(res.policy_type || 'unknown')));
      if (res.model) dlist.appendChild(makeDetailRow('Model', res.model));
      dlist.appendChild(makeDetailRow('Pricing', res.simulated_price ? 'Simulated price' : 'Free local alias'));
      if (res.retry_after) dlist.appendChild(makeDetailRow('Retry-After', `${res.retry_after}s`));
      if (res.request_id) dlist.appendChild(makeDetailRow('Request ID', res.request_id));
      if (res.trace_id) dlist.appendChild(makeDetailRow('Trace ID', res.trace_id));
      if (res.error) dlist.appendChild(makeDetailRow('Error', res.error));
      if (res.raw_detail) dlist.appendChild(makeDetailRow('Detail', res.raw_detail));
      details.appendChild(dlist);
      card.appendChild(details);

      list.appendChild(card);
    }

    container.appendChild(list);
  }

  function renderRagUploadResult(container, st) {
    clearNode(container);
    if (st.ragPending && !st.ragUploadResult) {
      container.appendChild(el('div', { role: 'status', className: 'status', textContent: 'Uploading sample…' }));
      return;
    }
    const res = st.ragUploadResult;
    if (!res) {
      container.appendChild(
        el('p', {
          className: 'muted',
          textContent: `No document uploaded for Tenant ${session.active_tenant} yet.`,
        }),
      );
      return;
    }

    container.appendChild(
      el('div', {
        role: 'status',
        className: `status${res.ok ? '' : ' rejected'}`,
        textContent: statusSummary(res),
      }),
    );

    if (res.ok) {
      const meta = el(
        'div',
        { className: 'chunk-meta' },
        el('code', { textContent: res.filename || '' }),
        res.revision !== null && res.revision !== undefined
          ? el('span', { className: 'meta-pill', textContent: `v${res.revision}` })
          : null,
        res.chunk_count !== null && res.chunk_count !== undefined
          ? el('span', { className: 'meta-pill', textContent: `${res.chunk_count} chunk${res.chunk_count === 1 ? '' : 's'}` })
          : null,
      );
      container.appendChild(meta);
    } else {
      container.appendChild(el('p', { className: 'result-output', textContent: res.error || 'Upload failed' }));
    }

    const details = el('details', null, el('summary', { textContent: 'Upload details' }));
    const list = el('div', { className: 'detail-list' });
    list.appendChild(makeDetailRow('HTTP status', String(res.status_code)));
    if (res.index) list.appendChild(makeDetailRow('Index', res.index));
    if (res.filename) list.appendChild(makeDetailRow('Filename', res.filename));
    if (res.document_id) list.appendChild(makeDetailRow('Document ID', res.document_id));
    if (res.revision !== null && res.revision !== undefined) {
      list.appendChild(makeDetailRow('Document version', `v${res.revision}`));
    }
    if (res.outcome) list.appendChild(makeDetailRow('Gateway outcome', res.outcome));
    if (res.request_id) list.appendChild(makeDetailRow('Request ID', res.request_id));
    if (res.trace_id) list.appendChild(makeDetailRow('Trace ID', res.trace_id));
    if (res.retry_after) list.appendChild(makeDetailRow('Retry-After', `${res.retry_after}s`));
    if (res.error_code) list.appendChild(makeDetailRow('Error code', res.error_code));
    if (res.error) list.appendChild(makeDetailRow('Error', res.error));
    details.appendChild(list);
    container.appendChild(details);
  }

  function renderRagQueryResult(container, st) {
    clearNode(container);
    const res = st.ragQueryResult;
    if (!res) {
      container.appendChild(
        el('p', {
          className: 'muted',
          textContent: `Run a search to retrieve ranked chunks from Tenant ${session.active_tenant}'s ${DEMO_INDEX_NAME} index.`,
        }),
      );
      return;
    }

    container.appendChild(
      el('div', {
        role: 'status',
        className: `status${res.ok ? '' : ' rejected'}`,
        textContent: statusSummary(res),
      }),
    );

    if (!res.ok) {
      container.appendChild(el('p', { className: 'result-output', textContent: res.error || 'Search failed' }));
    } else if (!Array.isArray(res.results) || res.results.length === 0) {
      container.appendChild(el('p', { className: 'muted', textContent: 'No matching chunks returned.' }));
    } else {
      const list = el('div', { className: 'chunk-list' });
      res.results.forEach((chunk, index) => {
        const header = el(
          'div',
          { className: 'chunk-meta' },
          el('span', { className: 'meta-pill rank-pill', textContent: `#${index + 1}` }),
          el('code', { textContent: chunk.filename || 'unknown' }),
          chunk.revision !== null && chunk.revision !== undefined
            ? el('span', { className: 'meta-pill', textContent: `v${chunk.revision}` })
            : null,
          chunk.position !== null && chunk.position !== undefined
            ? el('span', { className: 'meta-pill', textContent: `chunk ${chunk.position}` })
            : null,
        );
        const card = el(
          'article',
          { className: 'chunk-card' },
          header,
          el('p', { className: 'chunk-text', textContent: chunk.text || '' }),
          chunk.document_id
            ? el('small', { className: 'chunk-source', textContent: `Document ID: ${chunk.document_id}` })
            : null,
        );
        list.appendChild(card);
      });
      container.appendChild(list);
    }

    const details = el('details', null, el('summary', { textContent: 'Search details' }));
    const detailList = el('div', { className: 'detail-list' });
    detailList.appendChild(makeDetailRow('HTTP status', String(res.status_code)));
    detailList.appendChild(makeDetailRow('Index', res.index || DEMO_INDEX_NAME));
    if (res.request_id) detailList.appendChild(makeDetailRow('Request ID', res.request_id));
    if (res.trace_id) detailList.appendChild(makeDetailRow('Trace ID', res.trace_id));
    if (res.retry_after) detailList.appendChild(makeDetailRow('Retry-After', `${res.retry_after}s`));
    if (res.error_code) detailList.appendChild(makeDetailRow('Error code', res.error_code));
    if (res.error) detailList.appendChild(makeDetailRow('Error', res.error));
    details.appendChild(detailList);
    container.appendChild(details);
  }

  function isVerifiedZeroSpend(spentStr) {
    return typeof spentStr === 'string' && /^0(?:\.0+)?$/.test(spentStr.trim());
  }

  function buildSpendDisplay(spendState) {
    const s = spendState || { status: 'idle', data: null, error: null };
    if (s.status === 'pending' || s.status === 'idle') {
      return el(
        'div',
        { className: 'evidence-row' },
        el('span', { className: 'evidence-label', textContent: 'Simulated spend today' }),
        el('span', { className: 'spend-value spend-pending', textContent: 'Pending…' }),
        el('small', { textContent: 'Fetching recorded Europe/London day usage from gateway.' }),
      );
    }
    if (s.status === 'unavailable' || !s.data || typeof s.data.spent_today_pence !== 'string') {
      return el(
        'div',
        { className: 'evidence-row' },
        el('span', { className: 'evidence-label', textContent: 'Simulated spend today' }),
        el('span', { className: 'spend-value spend-unavailable', textContent: 'Unavailable' }),
        el('small', { textContent: s.error || 'Usage summary unavailable.' }),
        el('small', { textContent: 'Not a verified zero. Retry when the gateway responds.' }),
      );
    }
    const spent = s.data.spent_today_pence.trim();
    const isZero = isVerifiedZeroSpend(spent);
    return el(
      'div',
      { className: 'evidence-row' },
      el('span', { className: 'evidence-label', textContent: 'Simulated spend today' }),
      el(
        'div',
        { className: 'spend-inline' },
        el('strong', {
          className: `spend-value ${isZero ? 'spend-zero' : 'spend-recorded'}`,
          textContent: `${spent}p`,
        }),
        el('span', {
          className: `meta-pill ${isZero ? 'spend-pill-zero' : 'spend-pill-recorded'}`,
          textContent: isZero ? 'Verified zero' : 'Recorded spend',
        }),
      ),
      el('small', { textContent: 'Europe/London day · simulated spend only (zero billing)' }),
    );
  }

  function renderTelemetryLinks(target) {
    const links = session.telemetry_links || {};
    const linkEntries = [];
    if (links.grafana_url) linkEntries.push(['Grafana (authenticated)', links.grafana_url]);
    if (links.tempo_url) linkEntries.push(['Tempo (authenticated)', links.tempo_url]);
    if (!linkEntries.length) return;
    const linksBox = el('div', { className: 'links-list' });
    linksBox.appendChild(
      el('small', {
        className: 'telemetry-note',
        textContent: 'Requires separate authenticated private access. Do not use anonymous admin views.',
      }),
    );
    for (const [label, href] of linkEntries) {
      linksBox.appendChild(
        el('a', { href, target: '_blank', rel: 'noopener noreferrer', textContent: label }),
      );
    }
    target.appendChild(linksBox);
  }

  function renderEvidenceItems(target, tenant, runId, st) {
    clearNode(target);
    const profile = currentProfile(tenant);
    const latest = st.latest;

    const list = el('div', { className: 'evidence-list' });
    list.appendChild(
      el(
        'div',
        { className: 'evidence-row' },
        el('strong', { textContent: `Tenant ${tenant} · Demo Run #${session.run_number}` }),
        el('code', { textContent: `run_id: ${runId}` }),
      ),
    );

    if (profile) {
      list.appendChild(
        el(
          'div',
          { className: 'evidence-row' },
          el('span', { className: 'evidence-label', textContent: 'Chat model & pricing' }),
          el('code', { textContent: profile.model }),
          el('span', {
            className: `price-badge${profile.simulated_price ? ' simulated' : ''}`,
            textContent: profile.simulated_price ? 'Simulated price' : 'Free local alias',
          }),
        ),
      );
    }

    list.appendChild(buildSpendDisplay(st.spendState));

    list.appendChild(
      el(
        'div',
        { className: 'evidence-row' },
        el('span', { className: 'evidence-label', textContent: 'Latest status' }),
        el('strong', { textContent: statusSummary(st.pending ? (st.result || { pending: true }) : latest) }),
      ),
    );

    if (latest && latest.request_id) {
      list.appendChild(
        el(
          'div',
          { className: 'evidence-row' },
          el('span', { className: 'evidence-label', textContent: 'Request ID' }),
          el('code', { textContent: latest.request_id }),
        ),
      );
    }

    if (latest && latest.trace_id) {
      list.appendChild(
        el(
          'div',
          { className: 'evidence-row' },
          el('span', { className: 'evidence-label', textContent: 'Trace ID' }),
          el('code', { textContent: latest.trace_id }),
        ),
      );
    }

    if (latest && latest.retry_after) {
      list.appendChild(
        el(
          'div',
          { className: 'evidence-row' },
          el('span', { className: 'evidence-label', textContent: 'Retry-After' }),
          el('code', { textContent: `${latest.retry_after}s` }),
        ),
      );
    }

    target.appendChild(list);
    renderTelemetryLinks(target);
  }

  function makeTableRow(label, valueNode) {
    return el(
      'tr',
      null,
      el('th', { scope: 'row', textContent: label }),
      el('td', null, valueNode),
    );
  }

  function renderEvidenceDetailPanel(target, tenant, runId, st) {
    clearNode(target);
    const spendState = st.spendState || { status: 'idle', data: null, error: null };
    const latest = st.latest;

    const refreshBtn = el('button', {
      type: 'button',
      id: 'refresh-evidence-btn',
      disabled: spendState.status === 'pending' || isResetActive(),
      textContent: spendState.status === 'pending' ? 'Refreshing…' : 'Refresh evidence',
    });
    refreshBtn.addEventListener('click', () => refreshSpendEvidence(tenant, runId));

    target.appendChild(el('div', { className: 'actions form-actions' }, refreshBtn));
    target.appendChild(buildSpendDisplay(spendState));

    const tbody = el('tbody', null);
    tbody.appendChild(makeTableRow('Demo Tenant', el('span', { textContent: `Tenant ${tenant}` })));
    tbody.appendChild(makeTableRow('Demo Run', el('code', { textContent: `Demo Run #${session.run_number} (${runId})` })));

    if (spendState.status === 'available' && spendState.data) {
      const d = spendState.data;
      tbody.appendChild(makeTableRow('Window', el('span', { textContent: 'Europe/London day' })));
      if (d.day_start_utc) {
        tbody.appendChild(makeTableRow('Day start (UTC)', el('code', { textContent: d.day_start_utc })));
      }
      tbody.appendChild(makeTableRow('Recorded spend', el('code', { textContent: `${d.spent_today_pence}p` })));
      if (typeof d.daily_budget_pence === 'string' && d.daily_budget_pence) {
        tbody.appendChild(makeTableRow('Daily budget', el('code', { textContent: `${d.daily_budget_pence}p` })));
      }
      if (typeof d.request_count === 'number') {
        tbody.appendChild(makeTableRow('Recorded requests', el('code', { textContent: String(d.request_count) })));
      }
      if (typeof d.simulated_request_count === 'number') {
        tbody.appendChild(makeTableRow('Simulated requests', el('code', { textContent: String(d.simulated_request_count) })));
      }
      if (typeof d.input_tokens === 'number') {
        tbody.appendChild(makeTableRow('Input tokens', el('code', { textContent: String(d.input_tokens) })));
      }
      if (typeof d.output_tokens === 'number') {
        tbody.appendChild(makeTableRow('Output tokens', el('code', { textContent: String(d.output_tokens) })));
      }
      if (d.latest_request_id) {
        tbody.appendChild(makeTableRow('Latest recorded request ID', el('code', { textContent: d.latest_request_id })));
      }
      if (d.pricing_note) {
        tbody.appendChild(makeTableRow('Pricing note', el('span', { textContent: d.pricing_note })));
      }
    }

    tbody.appendChild(
      makeTableRow(
        'Latest browser status',
        el('span', { textContent: statusSummary(st.pending ? (st.result || { pending: true }) : latest) }),
      ),
    );
    if (latest && latest.request_id) {
      tbody.appendChild(makeTableRow('Request ID', el('code', { textContent: latest.request_id })));
    }
    if (latest && latest.trace_id) {
      tbody.appendChild(makeTableRow('Trace ID', el('code', { textContent: latest.trace_id })));
    }
    if (latest && latest.retry_after) {
      tbody.appendChild(makeTableRow('Retry-After', el('code', { textContent: `${latest.retry_after}s` })));
    }

    target.appendChild(el('table', { className: 'evidence-table' }, tbody));
    renderTelemetryLinks(target);
  }

  function updateEvidenceDisplays() {
    if (!session.authenticated || !session.active_tenant || !session.run_id) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);
    renderEvidenceItems(els.evidenceContent, tenant, runId, st);
    if (activeStep === 3) {
      const panelEvidence = document.getElementById('evidence-panel-detail');
      if (panelEvidence) {
        renderEvidenceDetailPanel(panelEvidence, tenant, runId, st);
      }
    }
  }

  async function refreshSpendEvidence(targetTenant, targetRunId) {
    if (!session.authenticated) return;
    const tenant = targetTenant || session.active_tenant;
    const runId = targetRunId || session.run_id;
    if (!tenant || !runId) return;

    const st = getViewState(runId, tenant);
    const nextSeq = (st.spendState ? st.spendState.reqSeq : 0) + 1;
    st.spendState = {
      status: 'pending',
      data: null,
      error: null,
      reqSeq: nextSeq,
    };
    if (session.active_tenant === tenant && session.run_id === runId) {
      updateEvidenceDisplays();
    }

    const isStillCurrent = () => (
      session.authenticated
      && session.run_id === runId
      && session.active_tenant === tenant
      && viewStates.get(stateKey(runId, tenant)) === st
      && st.spendState.reqSeq === nextSeq
    );

    try {
      const url = `/api/evidence/spend?tenant=${encodeURIComponent(tenant)}&run_id=${encodeURIComponent(runId)}`;
      const resp = await fetch(url, { credentials: 'same-origin', cache: 'no-store' });
      const data = await readJsonSafe(resp);
      if (!isStillCurrent()) return;
      if (resp.status === 401) {
        await refreshSession();
        return;
      }
      if (
        resp.ok
        && data
        && data.status === 'available'
        && typeof data.spent_today_pence === 'string'
        && data.spent_today_pence.trim() !== ''
      ) {
        st.spendState = {
          status: 'available',
          data,
          error: null,
          reqSeq: nextSeq,
        };
      } else {
        st.spendState = {
          status: 'unavailable',
          data: null,
          error: (data && (data.error || data.detail)) || `Usage summary unavailable (HTTP ${resp.status})`,
          reqSeq: nextSeq,
        };
      }
      updateEvidenceDisplays();
    } catch {
      if (!isStillCurrent()) return;
      st.spendState = {
        status: 'unavailable',
        data: null,
        error: 'Network error while fetching recorded usage summary.',
        reqSeq: nextSeq,
      };
      updateEvidenceDisplays();
    }
  }

  function renderActivePanel() {
    clearNode(els.activePanel);
    const step = STEPS[activeStep];
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);

    els.activePanel.appendChild(el('p', { className: 'eyebrow', textContent: `Step 0${activeStep + 1} / 04` }));
    els.activePanel.appendChild(el('h2', { id: 'active-title', tabindex: '-1', textContent: step.name }));
    els.activePanel.appendChild(el('p', { className: 'muted', textContent: step.intro }));

    if (activeStep === 0) {
      const promptLabel = el('label', { for: 'prompt-input', textContent: 'Prompt' });
      const promptArea = el('textarea', {
        id: 'prompt-input',
        rows: '3',
        value: st.prompt,
      });
      promptArea.addEventListener('input', () => {
        st.prompt = promptArea.value;
      });

      const runBtn = el('button', {
        type: 'button',
        id: 'run-chat-btn',
        className: 'primary',
        disabled: st.pending || isResetActive(),
        textContent: st.pending ? 'Running…' : 'Run chat',
      });
      runBtn.addEventListener('click', () => runChat());

      const streamBtn = el('button', {
        type: 'button',
        id: 'run-stream-chat-btn',
        disabled: st.pending || isResetActive(),
        textContent: st.pending && st.result && st.result.streaming ? 'Streaming…' : 'Run streaming chat',
      });
      streamBtn.addEventListener('click', () => runStreamChat());

      const actions = el('div', { className: 'actions form-actions' }, runBtn, streamBtn);
      const resultBox = el('div', { className: 'result', id: 'chat-result' });
      renderChatResult(resultBox, st);

      els.activePanel.appendChild(promptLabel);
      els.activePanel.appendChild(promptArea);
      els.activePanel.appendChild(actions);
      els.activePanel.appendChild(resultBox);
    } else if (activeStep === 1) {
      const helperLine = el(
        'p',
        { className: 'policy-scope' },
        'Tenant ',
        el('strong', { textContent: 'A' }),
        ' demonstrates ',
        el('code', { textContent: 'token_limit' }),
        ' (leaving the request bucket usable for Retrieval). Tenant ',
        el('strong', { textContent: 'B' }),
        ' demonstrates ',
        el('code', { textContent: 'spend_budget' }),
        ' using ',
        el('code', { textContent: 'local-llama3-simulated' }),
        '.',
      );

      const policyActions = el('div', { className: 'actions form-actions' });
      for (const preset of POLICY_PRESETS) {
        const btn = el('button', {
          type: 'button',
          id: `policy-${preset.id}-btn`,
          disabled: st.policyPending || isResetActive(),
          title: preset.description,
          textContent: preset.label,
        });
        btn.addEventListener('click', () => runPolicyCheck(preset.id));
        policyActions.appendChild(btn);
      }

      const policyResultBox = el('div', { className: 'result', id: 'policy-results' });
      renderPolicyResults(policyResultBox, st);

      els.activePanel.appendChild(helperLine);
      els.activePanel.appendChild(policyActions);
      els.activePanel.appendChild(policyResultBox);
    } else if (activeStep === 2) {
      const sampleNames = RAG_SAMPLES[tenant] || RAG_SAMPLES.A;
      const scopeLine = el(
        'p',
        { className: 'rag-scope' },
        'Tenant ',
        el('strong', { textContent: tenant }),
        ' · Index ',
        el('code', { textContent: DEMO_INDEX_NAME }),
      );

      const uploadTextBtn = el('button', {
        type: 'button',
        id: 'rag-upload-text-btn',
        disabled: st.ragPending || isResetActive(),
        textContent: `Upload sample text (${sampleNames.text})`,
      });
      uploadTextBtn.addEventListener('click', () => runRagUpload('text'));

      const uploadPdfBtn = el('button', {
        type: 'button',
        id: 'rag-upload-pdf-btn',
        disabled: st.ragPending || isResetActive(),
        textContent: `Upload sample PDF (${sampleNames.pdf})`,
      });
      uploadPdfBtn.addEventListener('click', () => runRagUpload('pdf'));

      const uploadActions = el('div', { className: 'actions form-actions' }, uploadTextBtn, uploadPdfBtn);
      const uploadResultBox = el('div', { className: 'result', id: 'rag-upload-result' });
      renderRagUploadResult(uploadResultBox, st);

      const queryLabel = el('label', { for: 'rag-query-input', textContent: 'Query' });
      const queryArea = el('textarea', {
        id: 'rag-query-input',
        rows: '2',
        value: st.ragQuery,
      });
      queryArea.addEventListener('input', () => {
        st.ragQuery = queryArea.value;
      });

      const searchBtn = el('button', {
        type: 'button',
        id: 'rag-search-btn',
        className: 'primary',
        disabled: st.ragPending || isResetActive(),
        textContent: st.ragPending ? 'Working…' : `Search ${DEMO_INDEX_NAME}`,
      });
      searchBtn.addEventListener('click', () => runRagQuery());

      const searchActions = el('div', { className: 'actions form-actions' }, searchBtn);
      const queryResultBox = el('div', { className: 'result', id: 'rag-query-result' });
      renderRagQueryResult(queryResultBox, st);

      els.activePanel.appendChild(scopeLine);
      els.activePanel.appendChild(uploadActions);
      els.activePanel.appendChild(uploadResultBox);
      els.activePanel.appendChild(queryLabel);
      els.activePanel.appendChild(queryArea);
      els.activePanel.appendChild(searchActions);
      els.activePanel.appendChild(queryResultBox);
    } else {
      const evidenceBox = el('div', { className: 'result', id: 'evidence-panel-detail' });
      renderEvidenceDetailPanel(evidenceBox, tenant, runId, st);
      els.activePanel.appendChild(evidenceBox);
    }
  }

  function render() {
    if (!session.authenticated) {
      renderAuth();
      return;
    }

    els.authView.hidden = true;
    els.headerControls.hidden = false;
    els.workspaceView.hidden = false;

    const tenant = session.active_tenant;
    const runId = session.run_id;
    els.runBadge.textContent = `Demo Run #${session.run_number}`;
    els.position.textContent = `Demo Run #${session.run_number} · Tenant ${tenant} · Step ${activeStep + 1} of ${STEPS.length} · ${STEPS[activeStep].name}`;
    els.freshRunBtn.disabled = isAnyOpPending();
    els.freshRunBtn.textContent = isResetActive() ? 'Preparing run…' : 'Start fresh run';
    renderRunNotice();

    for (const btn of document.querySelectorAll('[data-tenant]')) {
      btn.setAttribute('aria-pressed', btn.getAttribute('data-tenant') === tenant ? 'true' : 'false');
      btn.disabled = isResetActive();
    }

    renderStepNav();
    renderActivePanel();
    renderEvidenceItems(els.evidenceContent, tenant, runId, getViewState(runId, tenant));
  }

  async function readJsonSafe(response) {
    try {
      return await response.json();
    } catch {
      return null;
    }
  }

  async function refreshSession() {
    const resp = await fetch('/api/session', { credentials: 'same-origin', cache: 'no-store' });
    const data = await readJsonSafe(resp);
    if (data) applySession(data);
  }

  async function handleLogin(event) {
    event.preventDefault();
    showLoginError('');
    els.loginBtn.disabled = true;
    try {
      const resp = await fetch('/api/login', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ passphrase: els.passphraseInput.value }),
      });
      const data = await readJsonSafe(resp);
      if (resp.ok && data) {
        els.passphraseInput.value = '';
        activeStep = 0;
        applySession(data);
        return;
      }
      if (resp.status === 409) {
        session = { ...session, session_locked: true };
        renderAuth();
      }
      showLoginError((data && data.detail) || `Sign-in failed (HTTP ${resp.status})`);
    } catch {
      showLoginError('Unable to reach the UI service. Please try again.');
    } finally {
      els.loginBtn.disabled = false;
    }
  }

  async function handleLogout() {
    cancelInFlightDisplay();
    try {
      const resp = await fetch('/api/logout', {
        method: 'POST',
        credentials: 'same-origin',
      });
      const data = await readJsonSafe(resp);
      if (data && typeof data.authenticated === 'boolean') {
        applySession(data);
      } else {
        await refreshSession();
      }
    } catch {
      await refreshSession();
    }
  }

  async function handleTenantSwitch(nextTenant) {
    if (!session.authenticated || nextTenant === session.active_tenant || isResetActive()) return;
    cancelInFlightDisplay();
    try {
      const resp = await fetch('/api/tenant', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tenant: nextTenant }),
      });
      const data = await readJsonSafe(resp);
      if (resp.status === 401 || resp.status === 409) {
        await refreshSession();
        return;
      }
      if (resp.ok && data) {
        applySession(data);
      }
    } catch {
      await refreshSession();
    }
  }

  async function handleFreshRun() {
    if (!session.authenticated || isAnyOpPending()) return;
    resetInProgress = true;
    setRunNotice('info', 'Preparing fresh Demo Run…');
    render();
    try {
      const resp = await fetch('/api/runs/fresh', {
        method: 'POST',
        credentials: 'same-origin',
      });
      const data = await readJsonSafe(resp);
      if (resp.status === 401) {
        resetInProgress = false;
        await refreshSession();
        return;
      }
      if (resp.ok && data && data.authenticated) {
        cancelInFlightDisplay();
        activeStep = 0;
        viewStates = new Map();
        resetInProgress = false;
        setRunNotice(
          'ok',
          `Started Demo Run #${data.run_number}. Both Demo Tenants have fresh buckets, spend, and indexes.`,
        );
        applySession(data);
        return;
      }
      const detail = (data && data.detail)
        || `Could not start a fresh run (HTTP ${resp.status}). The previous run is still active; you can retry.`;
      setRunNotice('error', detail);
    } catch {
      setRunNotice(
        'error',
        'Network error while starting a fresh run. The previous run is still active; you can retry.',
      );
    } finally {
      resetInProgress = false;
      render();
    }
  }

  async function runChat() {
    if (!session.authenticated || isResetActive()) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);
    const prompt = (st.prompt || '').trim();
    if (!prompt) {
      st.result = {
        ok: false,
        status_code: 422,
        tenant,
        run_id: runId,
        error: 'Prompt must not be empty',
        raw_detail: null,
        request_id: null,
        trace_id: null,
        retry_after: null,
        model: null,
        simulated_price: false,
      };
      render();
      return;
    }

    cancelInFlightDisplay();
    const myGeneration = activeGeneration;
    const controller = new AbortController();
    activeAbortController = controller;
    st.pending = true;
    render();

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ tenant, run_id: runId, prompt }),
      });
      const data = await readJsonSafe(resp);

      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }

      if (resp.status === 401) {
        await refreshSession();
        return;
      }

      if (data && typeof data.ok === 'boolean') {
        st.result = data;
        st.latest = data;
      } else {
        const fallback = {
          ok: false,
          status_code: resp.status,
          tenant,
          run_id: runId,
          request_id: null,
          trace_id: null,
          retry_after: resp.headers.get('retry-after'),
          model: null,
          simulated_price: false,
          content: null,
          error: (data && data.detail) || `Request failed (HTTP ${resp.status})`,
          raw_detail: null,
        };
        st.result = fallback;
        st.latest = fallback;
      }
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }
      const errResult = {
        ok: false,
        status_code: 0,
        tenant,
        run_id: runId,
        request_id: null,
        trace_id: null,
        retry_after: null,
        model: null,
        simulated_price: false,
        content: null,
        error: 'Network error while contacting the UI service.',
        raw_detail: null,
      };
      st.result = errResult;
      st.latest = errResult;
    } finally {
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      if (myGeneration === activeGeneration && session.run_id === runId && session.active_tenant === tenant) {
        st.pending = false;
        render();
        if (st.result && st.result.ok) {
          refreshSpendEvidence(tenant, runId);
        }
      }
    }
  }

  function updateStreamOutputInPlace(st) {
    const resultBox = document.getElementById('chat-result');
    if (!resultBox) return;
    const outputEl = resultBox.querySelector('.result-output');
    if (outputEl && st.result) {
      outputEl.textContent = st.result.content || 'Waiting for first chunk…';
    }
  }

  async function runStreamChat() {
    if (!session.authenticated || isResetActive()) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);
    const prompt = (st.prompt || '').trim();
    if (!prompt) {
      st.result = {
        ok: false,
        status_code: 422,
        tenant,
        run_id: runId,
        error: 'Prompt must not be empty',
        raw_detail: null,
        request_id: null,
        trace_id: null,
        retry_after: null,
        model: null,
        simulated_price: false,
        is_stream: true,
      };
      render();
      return;
    }

    cancelInFlightDisplay();
    const myGeneration = activeGeneration;
    const controller = new AbortController();
    activeAbortController = controller;
    const profile = currentProfile(tenant);

    const isCurrent = () => (
      myGeneration === activeGeneration
      && session.run_id === runId
      && session.active_tenant === tenant
    );

    st.pending = true;
    st.result = {
      ok: false,
      is_stream: true,
      streaming: true,
      stopped: false,
      pending: true,
      status_code: 0,
      tenant,
      run_id: runId,
      request_id: null,
      trace_id: null,
      retry_after: null,
      model: profile ? profile.model : null,
      simulated_price: Boolean(profile && profile.simulated_price),
      content: '',
      chunk_count: 0,
      error: null,
      raw_detail: null,
    };
    st.latest = st.result;
    render();

    try {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ tenant, run_id: runId, prompt }),
      });

      if (!isCurrent()) return;

      if (resp.status === 401) {
        await refreshSession();
        return;
      }

      const reqId = resp.headers.get('x-request-id');
      const traceId = resp.headers.get('x-trace-id');
      const retryAfter = resp.headers.get('retry-after');

      if (!resp.ok) {
        const rawText = await resp.text();
        if (!isCurrent()) return;
        let data = null;
        try {
          data = rawText ? JSON.parse(rawText) : null;
        } catch {
          data = null;
        }
        const errResult = (data && typeof data.ok === 'boolean')
          ? {
              ...data,
              is_stream: true,
              streaming: false,
              stopped: false,
              pending: false,
              request_id: data.request_id || reqId,
              trace_id: data.trace_id || traceId,
              retry_after: data.retry_after || retryAfter,
            }
          : {
              ok: false,
              is_stream: true,
              streaming: false,
              stopped: false,
              pending: false,
              status_code: resp.status,
              tenant,
              run_id: runId,
              request_id: reqId,
              trace_id: traceId,
              retry_after: retryAfter,
              model: profile ? profile.model : null,
              simulated_price: Boolean(profile && profile.simulated_price),
              content: null,
              error: (data && data.detail) || `Request failed (HTTP ${resp.status})`,
              raw_detail: rawText || null,
            };
        st.result = errResult;
        st.latest = errResult;
        return;
      }

      st.result = {
        ...st.result,
        status_code: resp.status,
        request_id: reqId,
        trace_id: traceId,
        retry_after: retryAfter,
      };
      st.latest = st.result;
      renderEvidenceItems(els.evidenceContent, tenant, runId, st);

      if (!resp.body || typeof resp.body.getReader !== 'function') {
        throw new Error('Streaming response body unavailable');
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let sawDone = false;

      const handleLine = (rawLine) => {
        if (!isCurrent()) return;
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (!line.startsWith('data:')) return;
        const payload = line.slice(5).trim();
        if (!payload) return;
        if (payload === '[DONE]') {
          sawDone = true;
          return;
        }
        let evt = null;
        try {
          evt = JSON.parse(payload);
        } catch {
          return;
        }
        if (!evt || typeof evt !== 'object') return;
        const choices = evt.choices;
        if (Array.isArray(choices) && choices.length > 0) {
          const delta = choices[0] && choices[0].delta;
          if (delta && typeof delta.content === 'string' && delta.content.length > 0) {
            st.result.content += delta.content;
            st.result.chunk_count += 1;
            updateStreamOutputInPlace(st);
          }
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (!isCurrent()) {
          try {
            await reader.cancel();
          } catch {
            // ignore cancel error
          }
          return;
        }
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();
        for (const line of lines) {
          handleLine(line);
          if (sawDone) break;
        }
        if (sawDone) break;
      }

      if (!isCurrent()) return;

      const tail = decoder.decode();
      if (tail || buffer) {
        for (const line of (buffer + tail).split('\n')) {
          handleLine(line);
          if (sawDone) break;
        }
      }

      if (!isCurrent()) return;

      st.result = {
        ...st.result,
        ok: true,
        pending: false,
        streaming: false,
        stopped: false,
      };
      st.latest = st.result;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (!isCurrent()) return;
      const errResult = {
        ok: false,
        is_stream: true,
        streaming: false,
        stopped: false,
        pending: false,
        status_code: 0,
        tenant,
        run_id: runId,
        request_id: st.result ? st.result.request_id : null,
        trace_id: st.result ? st.result.trace_id : null,
        retry_after: null,
        model: profile ? profile.model : null,
        simulated_price: Boolean(profile && profile.simulated_price),
        content: null,
        error: 'Network error while streaming from the UI service.',
        raw_detail: null,
      };
      st.result = errResult;
      st.latest = errResult;
    } finally {
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      if (isCurrent()) {
        st.pending = false;
        render();
        if (st.result && st.result.ok) {
          refreshSpendEvidence(tenant, runId);
        }
      }
    }
  }

  async function runPolicyCheck(presetId) {
    if (!session.authenticated || isResetActive()) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);

    cancelInFlightDisplay();
    const myGeneration = activeGeneration;
    const controller = new AbortController();
    activeAbortController = controller;
    st.policyPending = true;
    render();

    const isCurrent = () => (
      myGeneration === activeGeneration
      && session.run_id === runId
      && session.active_tenant === tenant
    );
    let policyRecord = null;

    try {
      const resp = await fetch(`/api/policy/${encodeURIComponent(presetId)}`, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ tenant, run_id: runId }),
      });
      const data = await readJsonSafe(resp);
      if (!isCurrent()) return;
      if (resp.status === 401) {
        await refreshSession();
        return;
      }
      const record = (data && typeof data.ok === 'boolean')
        ? { ...data, kind: 'policy' }
        : {
            kind: 'policy',
            ok: false,
            preset: presetId,
            status_code: resp.status,
            tenant,
            run_id: runId,
            model: null,
            simulated_price: false,
            policy_type: 'rejected',
            policy_fields: {},
            retry_after: resp.headers.get('retry-after'),
            request_id: null,
            trace_id: null,
            content: null,
            error: (data && data.detail) || `Policy check failed (HTTP ${resp.status})`,
            raw_detail: null,
          };
      policyRecord = record;
      st.policyResults = { ...(st.policyResults || {}), [presetId]: record };
      st.latest = record;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (!isCurrent()) return;
      const errRecord = {
        kind: 'policy',
        ok: false,
        preset: presetId,
        status_code: 0,
        tenant,
        run_id: runId,
        model: null,
        simulated_price: false,
        policy_type: 'network_error',
        policy_fields: {},
        retry_after: null,
        request_id: null,
        trace_id: null,
        content: null,
        error: 'Network error while contacting the UI service.',
        raw_detail: null,
      };
      st.policyResults = { ...(st.policyResults || {}), [presetId]: errRecord };
      st.latest = errRecord;
    } finally {
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      if (isCurrent()) {
        st.policyPending = false;
        render();
        if (policyRecord && policyRecord.ok) {
          refreshSpendEvidence(tenant, runId);
        }
      }
    }
  }

  async function runRagUpload(sampleKind) {
    if (!session.authenticated || isResetActive()) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);

    cancelInFlightDisplay();
    const myGeneration = activeGeneration;
    const controller = new AbortController();
    activeAbortController = controller;
    st.ragPending = true;
    render();

    try {
      const resp = await fetch('/api/rag/upload', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ tenant, run_id: runId, sample_kind: sampleKind }),
      });
      const data = await readJsonSafe(resp);
      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }
      if (resp.status === 401) {
        await refreshSession();
        return;
      }
      const record = data && typeof data.ok === 'boolean'
        ? { ...data, kind: 'rag_upload' }
        : {
            kind: 'rag_upload',
            ok: false,
            status_code: resp.status,
            tenant,
            run_id: runId,
            index: DEMO_INDEX_NAME,
            filename: (RAG_SAMPLES[tenant] || RAG_SAMPLES.A)[sampleKind],
            document_id: null,
            revision: null,
            chunk_count: null,
            outcome: null,
            request_id: null,
            trace_id: null,
            retry_after: resp.headers.get('retry-after'),
            error: (data && data.detail) || `Upload failed (HTTP ${resp.status})`,
            error_code: null,
          };
      st.ragUploadResult = record;
      st.latest = record;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }
      const errRecord = {
        kind: 'rag_upload',
        ok: false,
        status_code: 0,
        tenant,
        run_id: runId,
        index: DEMO_INDEX_NAME,
        filename: (RAG_SAMPLES[tenant] || RAG_SAMPLES.A)[sampleKind],
        document_id: null,
        revision: null,
        chunk_count: null,
        outcome: null,
        request_id: null,
        trace_id: null,
        retry_after: null,
        error: 'Network error while contacting the UI service.',
        error_code: null,
      };
      st.ragUploadResult = errRecord;
      st.latest = errRecord;
    } finally {
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      if (myGeneration === activeGeneration && session.run_id === runId && session.active_tenant === tenant) {
        st.ragPending = false;
        render();
      }
    }
  }

  async function runRagQuery() {
    if (!session.authenticated || isResetActive()) return;
    const tenant = session.active_tenant;
    const runId = session.run_id;
    const st = getViewState(runId, tenant);
    const query = (st.ragQuery || '').trim();
    if (!query) {
      st.ragQueryResult = {
        kind: 'rag_query',
        ok: false,
        status_code: 422,
        tenant,
        run_id: runId,
        index: DEMO_INDEX_NAME,
        query: '',
        results: [],
        request_id: null,
        trace_id: null,
        retry_after: null,
        error: 'Query must not be empty',
        error_code: 'invalid_query',
      };
      render();
      return;
    }

    cancelInFlightDisplay();
    const myGeneration = activeGeneration;
    const controller = new AbortController();
    activeAbortController = controller;
    st.ragPending = true;
    render();

    try {
      const resp = await fetch('/api/rag/query', {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ tenant, run_id: runId, query, top_k: 5 }),
      });
      const data = await readJsonSafe(resp);
      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }
      if (resp.status === 401) {
        await refreshSession();
        return;
      }
      const record = data && typeof data.ok === 'boolean'
        ? { ...data, kind: 'rag_query' }
        : {
            kind: 'rag_query',
            ok: false,
            status_code: resp.status,
            tenant,
            run_id: runId,
            index: DEMO_INDEX_NAME,
            query,
            results: [],
            request_id: null,
            trace_id: null,
            retry_after: resp.headers.get('retry-after'),
            error: (data && data.detail) || `Search failed (HTTP ${resp.status})`,
            error_code: null,
          };
      st.ragQueryResult = record;
      st.latest = record;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (myGeneration !== activeGeneration || session.run_id !== runId || session.active_tenant !== tenant) {
        return;
      }
      const errRecord = {
        kind: 'rag_query',
        ok: false,
        status_code: 0,
        tenant,
        run_id: runId,
        index: DEMO_INDEX_NAME,
        query,
        results: [],
        request_id: null,
        trace_id: null,
        retry_after: null,
        error: 'Network error while contacting the UI service.',
        error_code: null,
      };
      st.ragQueryResult = errRecord;
      st.latest = errRecord;
    } finally {
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      if (myGeneration === activeGeneration && session.run_id === runId && session.active_tenant === tenant) {
        st.ragPending = false;
        render();
      }
    }
  }

  els.loginForm.addEventListener('submit', handleLogin);
  els.freshRunBtn.addEventListener('click', handleFreshRun);
  els.logoutBtn.addEventListener('click', handleLogout);

  document.addEventListener('click', (event) => {
    const btn = event.target.closest('button');
    if (!btn) return;
    const targetTenant = btn.getAttribute('data-tenant');
    if (targetTenant) {
      handleTenantSwitch(targetTenant);
      return;
    }
    const targetStep = btn.getAttribute('data-step');
    if (targetStep !== null) {
      activeStep = Number(targetStep);
      render();
      if (activeStep === 3) {
        refreshSpendEvidence(session.active_tenant, session.run_id);
      }
      const heading = document.getElementById('active-title');
      if (heading) heading.focus();
    }
  });

  refreshSession();
})();
