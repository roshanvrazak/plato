from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

TenantRole = Literal["A", "B"]


@dataclass(frozen=True)
class TenantChatPreset:
    model: str
    default_max_tokens: int
    simulated_price: bool


TENANT_CHAT_PRESETS: dict[TenantRole, TenantChatPreset] = {
    "A": TenantChatPreset(
        model="local-llama3",
        default_max_tokens=128,
        simulated_price=False,
    ),
    "B": TenantChatPreset(
        model="local-llama3-simulated",
        default_max_tokens=64,
        simulated_price=True,
    ),
}


@dataclass(frozen=True)
class TenantCreds:
    role: TenantRole
    api_key: str = field(repr=False)
    tenant_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ActiveOp:
    op_id: str
    kind: str
    tenant: TenantRole
    run_id: str
    started_at: float
    cancel_event: asyncio.Event | None = field(default=None, repr=False, compare=False)

    def cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()


@dataclass
class PresenterSession:
    session_id: str
    token_hash: str = field(repr=False)
    created_at: float
    last_seen: float
    tenants: dict[TenantRole, TenantCreds]
    active_tenant: TenantRole = "A"
    run_id: str = "run-1"
    run_number: int = 1
    active_ops: dict[str, ActiveOp] = field(default_factory=dict)
    reset_in_progress: bool = False
    previous_run_ids: set[str] = field(default_factory=set)


class InvalidPassphraseError(Exception):
    pass


class UnauthenticatedError(Exception):
    pass


class SessionLockedError(Exception):
    pass


class SessionBusyError(Exception):
    pass


class StaleRunError(Exception):
    pass


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def public_tenant_profiles() -> dict[str, dict[str, object]]:
    return {
        role: {
            "model": preset.model,
            "default_max_tokens": preset.default_max_tokens,
            "simulated_price": preset.simulated_price,
        }
        for role, preset in TENANT_CHAT_PRESETS.items()
    }


class SessionManager:
    def __init__(
        self,
        *,
        passphrase: str,
        tenant_a_key: str,
        tenant_b_key: str,
        idle_timeout_seconds: int = 3600,
        provision_token: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._passphrase_bytes = passphrase.encode("utf-8")
        self._initial_keys: dict[TenantRole, str] = {
            "A": tenant_a_key,
            "B": tenant_b_key,
        }
        self._provision_token = provision_token
        self._idle_timeout_seconds = idle_timeout_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._extra_secrets: set[str] = set()
        self._session: PresenterSession | None = None

    def _expire_if_idle(self) -> None:
        session = self._session
        if session is None:
            return
        if self._clock() - session.last_seen >= self._idle_timeout_seconds:
            self.cancel_operations(session)
            self._session = None

    def _matches_active_token(self, token: str | None) -> bool:
        if not token or self._session is None:
            return False
        return hmac.compare_digest(hash_token(token), self._session.token_hash)

    def verify_passphrase(self, candidate: str) -> bool:
        return hmac.compare_digest(candidate.encode("utf-8"), self._passphrase_bytes)

    def login(
        self,
        passphrase: str,
        *,
        existing_token: str | None = None,
    ) -> tuple[PresenterSession, str]:
        if not self.verify_passphrase(passphrase):
            raise InvalidPassphraseError("Invalid presenter passphrase")

        with self._lock:
            self._expire_if_idle()
            now = self._clock()

            if self._session is not None:
                if self._matches_active_token(existing_token):
                    new_token = secrets.token_urlsafe(32)
                    self._session.token_hash = hash_token(new_token)
                    self._session.last_seen = now
                    return self._session, new_token
                raise SessionLockedError("Another presenter session is already active")

            raw_token = secrets.token_urlsafe(32)
            session = PresenterSession(
                session_id=str(uuid.uuid4()),
                token_hash=hash_token(raw_token),
                created_at=now,
                last_seen=now,
                tenants={
                    "A": TenantCreds(role="A", api_key=self._initial_keys["A"]),
                    "B": TenantCreds(role="B", api_key=self._initial_keys["B"]),
                },
            )
            self._session = session
            return session, raw_token

    def require_session(
        self,
        token: str | None,
        *,
        conflict_on_wrong_token: bool = True,
    ) -> PresenterSession:
        with self._lock:
            self._expire_if_idle()
            if self._session is None:
                raise UnauthenticatedError("Presenter sign-in required")
            if not token:
                raise UnauthenticatedError("Presenter sign-in required")
            if not self._matches_active_token(token):
                if conflict_on_wrong_token:
                    raise SessionLockedError("Another presenter session is currently active")
                raise UnauthenticatedError("Invalid presenter session")
            self._session.last_seen = self._clock()
            return self._session

    def cancel_operations(
        self,
        session: PresenterSession,
        *,
        tenant: TenantRole | None = None,
    ) -> int:
        with self._lock:
            cancelled = 0
            for op in list(session.active_ops.values()):
                if tenant is not None and op.tenant != tenant:
                    continue
                op.cancel()
                cancelled += 1
            return cancelled

    def logout(self, token: str | None) -> None:
        with self._lock:
            session = self.require_session(token, conflict_on_wrong_token=False)
            self.cancel_operations(session)
            self._session = None

    def set_tenant(self, token: str | None, tenant: TenantRole) -> PresenterSession:
        with self._lock:
            session = self.require_session(token)
            if session.reset_in_progress:
                raise SessionBusyError("A fresh run is currently being prepared.")
            if session.active_tenant != tenant:
                old_tenant = session.active_tenant
                self.cancel_operations(session, tenant=old_tenant)
                session.active_tenant = tenant
            return session

    def register_ephemeral_secret(self, secret: str | None) -> None:
        if not secret:
            return
        with self._lock:
            self._extra_secrets.add(secret)

    def begin_reset(self, token: str | None) -> tuple[PresenterSession, str, int]:
        with self._lock:
            session = self.require_session(token)
            if session.reset_in_progress:
                raise SessionBusyError("A fresh run is already being prepared.")
            if session.active_ops:
                raise SessionBusyError(
                    "Wait for the active request to finish before starting a fresh run."
                )
            session.reset_in_progress = True
            next_number = session.run_number + 1
            next_run_id = f"run-{next_number}"
            return session, next_run_id, next_number

    def commit_reset(
        self,
        session: PresenterSession,
        *,
        run_id: str,
        run_number: int,
        tenant_a: TenantCreds,
        tenant_b: TenantCreds,
    ) -> PresenterSession:
        with self._lock:
            self._extra_secrets.add(tenant_a.api_key)
            self._extra_secrets.add(tenant_b.api_key)
            if self._session is not session:
                raise UnauthenticatedError("Presenter session is no longer active")
            session.previous_run_ids.add(session.run_id)
            session.tenants = {"A": tenant_a, "B": tenant_b}
            session.run_id = run_id
            session.run_number = run_number
            session.active_tenant = "A"
            session.reset_in_progress = False
            session.last_seen = self._clock()
            return session

    def abort_reset(self, session: PresenterSession) -> None:
        with self._lock:
            if self._session is session:
                session.reset_in_progress = False

    def start_operation(
        self,
        session: PresenterSession,
        *,
        kind: str,
        tenant: TenantRole,
        run_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> ActiveOp:
        with self._lock:
            if session.reset_in_progress:
                raise SessionBusyError("A fresh run is currently being prepared.")
            if run_id != session.run_id or run_id in session.previous_run_ids:
                raise StaleRunError("Stale demo run. Refresh the workspace to continue.")
            op = ActiveOp(
                op_id=str(uuid.uuid4()),
                kind=kind,
                tenant=tenant,
                run_id=run_id,
                started_at=self._clock(),
                cancel_event=cancel_event,
            )
            session.active_ops[op.op_id] = op
            return op

    def finish_operation(self, session: PresenterSession, op_id: str) -> None:
        with self._lock:
            session.active_ops.pop(op_id, None)

    def public_state(
        self,
        token: str | None,
        *,
        telemetry_links: dict[str, str] | None = None,
    ) -> dict[str, object]:
        with self._lock:
            self._expire_if_idle()
            if self._session is not None and self._matches_active_token(token):
                s = self._session
                return {
                    "authenticated": True,
                    "session_locked": False,
                    "active_tenant": s.active_tenant,
                    "run_id": s.run_id,
                    "run_number": s.run_number,
                    "busy": bool(s.active_ops) or s.reset_in_progress,
                    "reset_in_progress": s.reset_in_progress,
                    "telemetry_links": dict(telemetry_links or {}),
                    "tenant_profiles": public_tenant_profiles(),
                }
            return {
                "authenticated": False,
                "session_locked": self._session is not None,
                "active_tenant": None,
                "run_id": None,
                "run_number": None,
                "busy": False,
                "reset_in_progress": False,
                "telemetry_links": {},
                "tenant_profiles": public_tenant_profiles(),
            }

    def known_secrets(self) -> list[str]:
        with self._lock:
            values: list[str] = list(self._initial_keys.values())
            values.append(self._passphrase_bytes.decode("utf-8", errors="ignore"))
            if self._provision_token:
                values.append(self._provision_token)
            values.extend(self._extra_secrets)
            if self._session is not None:
                for creds in self._session.tenants.values():
                    values.append(creds.api_key)
            return sorted({v for v in values if v}, key=len, reverse=True)

    def redact(self, text: str | None, extra: Iterable[str] = ()) -> str | None:
        if text is None:
            return None
        redacted = text
        secrets_to_redact = sorted(
            {s for s in (*self.known_secrets(), *extra) if s},
            key=len,
            reverse=True,
        )
        for secret in secrets_to_redact:
            if secret in redacted:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted
