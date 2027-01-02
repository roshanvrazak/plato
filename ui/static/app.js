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
      if (st.pending) return true;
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
        latest: null,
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
    if (result.pending) return 'Sending request…';
    if (result.ok) return `${result.status_code} JSON response`;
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
  }

  function cancelInFlightDisplay() {
    activeGeneration += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    if (session.run_id && session.active_tenant) {
      const st = getViewState(session.run_id, session.active_tenant);
      st.pending = false;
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
    if (st.pending) {
      container.appendChild(el('div', { role: 'status', className: 'status', textContent: 'Sending request…' }));
      container.appendChild(el('p', { className: 'muted', textContent: 'Waiting for gateway JSON response…' }));
      return;
    }

    const res = st.result;
    if (!res) {
      container.appendChild(el('p', { className: 'muted', textContent: 'No result yet. Enter a prompt and run chat.' }));
      return;
    }

    const statusEl = el('div', {
      role: 'status',
      className: `status${res.ok ? '' : ' rejected'}`,
      textContent: statusSummary(res),
    });
    container.appendChild(statusEl);

    const outputText = res.ok
      ? (res.content || '(Empty completion)')
      : (res.error || 'Request failed');
    container.appendChild(el('div', { className: 'result-output', textContent: outputText }));

    const details = el('details', null, el('summary', { textContent: 'Request details' }));
    const list = el('div', { className: 'detail-list' });
    list.appendChild(makeDetailRow('HTTP status', String(res.status_code)));
    if (res.model) {
      list.appendChild(makeDetailRow('Model', res.model));
    }
    list.appendChild(makeDetailRow('Pricing', res.simulated_price ? 'Simulated price' : 'Free local alias'));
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

    list.appendChild(
      el(
        'div',
        { className: 'evidence-row' },
        el('span', { className: 'evidence-label', textContent: 'Simulated spend today' }),
        el('strong', { textContent: 'Unavailable' }),
        el('small', { textContent: 'Recorded usage summary endpoint is not connected in this slice.' }),
      ),
    );

    list.appendChild(
      el(
        'div',
        { className: 'evidence-row' },
        el('span', { className: 'evidence-label', textContent: 'Latest status' }),
        el('strong', { textContent: st.pending ? 'Sending request…' : statusSummary(latest) }),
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

    const links = session.telemetry_links || {};
    const linkEntries = [];
    if (links.grafana_url) linkEntries.push(['Grafana (authenticated)', links.grafana_url]);
    if (links.tempo_url) linkEntries.push(['Tempo (authenticated)', links.tempo_url]);
    if (linkEntries.length) {
      const linksBox = el('div', { className: 'links-list' });
      for (const [label, href] of linkEntries) {
        linksBox.appendChild(
          el('a', { href, target: '_blank', rel: 'noopener noreferrer', textContent: label }),
        );
      }
      target.appendChild(linksBox);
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

      const actions = el('div', { className: 'actions form-actions' }, runBtn);
      const resultBox = el('div', { className: 'result', id: 'chat-result' });
      renderChatResult(resultBox, st);

      els.activePanel.appendChild(promptLabel);
      els.activePanel.appendChild(promptArea);
      els.activePanel.appendChild(actions);
      els.activePanel.appendChild(resultBox);
    } else if (activeStep === 1) {
      els.activePanel.appendChild(
        el(
          'div',
          { className: 'result' },
          el('p', {
            className: 'muted',
            textContent: 'Live policy rejection actions (model deny, token rate limit, and daily spend budget) will be connected in the next walkthrough slice.',
          }),
        ),
      );
    } else if (activeStep === 2) {
      els.activePanel.appendChild(
        el(
          'div',
          { className: 'result' },
          el('p', {
            className: 'muted',
            textContent: 'Live document upload and tenant-isolated handbook search will be connected in the next walkthrough slice.',
          }),
        ),
      );
    } else {
      const evidenceBox = el('div', { className: 'result' });
      renderEvidenceItems(evidenceBox, tenant, runId, st);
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
      const heading = document.getElementById('active-title');
      if (heading) heading.focus();
    }
  });

  refreshSession();
})();
