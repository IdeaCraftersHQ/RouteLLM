"""`/admin/v1`: the HTTP face of the application key store.

Callers are people holding an OIDC token; static and service keys are
refused here. Every route answers 404 unless the config has a
`key_authority:` section. Errors are `{"error": {"code", "message"}}`
and never echo a token or a key. See `routellm.app_keys` for the rules.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import fastapi
from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError
from starlette.concurrency import run_in_threadpool

from routellm.app_keys import (
    AppKeyRecord,
    AppKeyStore,
    KeyAuthorityError,
    current_source,
)
from routellm.auth import Principal, bearer_token
from routellm.auth_oidc import GroupsOverflowError

__all__ = ["BODY_LIMIT", "admin_router", "key_authority_error_handler"]

#: Largest request body, in bytes.
BODY_LIMIT = 16 * 1024

admin_router = fastapi.APIRouter(prefix="/admin/v1", include_in_schema=False)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _NewKey(_Body):
    name: StrictStr
    purpose: StrictStr
    department: StrictStr | None = None
    models: list[StrictStr] = Field(default_factory=list)
    reason: StrictStr | None = None
    expires_in_days: StrictInt | None = None


class _Approve(_Body):
    models: list[StrictStr] | None = None
    note: StrictStr | None = Field(default=None, max_length=1000)


class _Refuse(_Body):
    reason: StrictStr = ""


class _Renew(_Body):
    expires_in_days: StrictInt | None = None


class _Empty(_Body):
    pass


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resource(rec: AppKeyRecord, state: str | None = None) -> dict[str, Any]:
    """The JSON of one key: metadata only, never a secret or a digest."""
    return {
        "id": rec.id,
        "name": rec.name,
        "purpose": rec.purpose,
        "department": rec.department,
        "owner": {"oid": rec.owner_oid},
        "models": list(rec.models),
        "requested_models": list(rec.requested_models),
        "request_reason": rec.request_reason,
        "ttl_days": rec.ttl_days,
        "state": state or rec.state,
        "last4": rec.last4,
        "created_at": _iso(rec.created_at),
        "expires_at": _iso(rec.expires_at),
        "decided_by": {"oid": rec.decided_by} if rec.decided_by else None,
        "decided_at": _iso(rec.decided_at),
        "decision_note": rec.decision_note,
        "revoked_at": _iso(rec.revoked_at),
    }


async def key_authority_error_handler(_request: Request, exc: KeyAuthorityError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else None
    return JSONResponse(
        {"error": {"code": exc.code, "message": exc.message}},
        status_code=exc.status,
        headers=headers,
    )


def _server():
    from routellm import openai_server

    return openai_server


def _caller(request: Request) -> tuple[AppKeyStore, Principal]:
    """The store and the verified, eligible caller; raises `KeyAuthorityError` otherwise."""
    rt = _server().runtime(request)
    store: AppKeyStore | None = getattr(rt.auth, "app_keys", None)
    if store is None:
        raise KeyAuthorityError(404, "not_found", "not found")
    current_source.set(request.client.host if request.client else None)

    def refuse(status: int, code: str, message: str, who: str | None = None, persist=False):
        store.denied(code, actor_oid=who, persist=persist)
        return KeyAuthorityError(status, code, message)

    token = bearer_token(request.headers.get("authorization"))
    if token is None:
        raise refuse(401, "auth_required", "a bearer token is required")
    oidc = getattr(rt.auth, "oidc", None)
    if oidc is None or not (token.startswith("eyJ") and token.count(".") == 2):
        raise refuse(401, "auth_oidc_required", "an OIDC token is required")
    try:
        who = oidc.resolve(token, request.headers)
    except GroupsOverflowError:
        raise refuse(403, "auth_groups_overflow", "group claim overflow") from None
    if who is None:
        raise refuse(401, "auth_invalid", "the token was not accepted")
    if not store.is_eligible(who):
        raise refuse(403, "not_eligible", "this account may not use keys", who.oid, persist=True)
    return store, who


async def _body(request: Request, model: type[_Body]) -> Any:
    raw = await request.body()
    if len(raw) > BODY_LIMIT:
        raise KeyAuthorityError(413, "payload_too_large", f"body is over {BODY_LIMIT} bytes")
    if not raw.strip():
        raw = b"{}"
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        fields = ", ".join(sorted({str(e["loc"][0]) if e["loc"] else "body" for e in exc.errors()}))
        raise KeyAuthorityError(422, "invalid_request", f"invalid fields: {fields}") from None


async def _do(store: AppKeyStore, who: Principal, fn: Callable[[], Any]) -> Any:
    try:
        return await run_in_threadpool(fn)
    except KeyAuthorityError as exc:
        if exc.status == 403:
            store.denied(exc.code, actor_oid=who.oid, persist=True)
        raise


@admin_router.get("/options")
async def options(request: Request):
    store, _ = _caller(request)
    cfg = store.config
    return {
        "base_models": list(cfg.base_models),
        "approvable_models": list(cfg.approvable_models),
        "departments": list(cfg.departments),
        "ttl_days": {"default": cfg.ttl_default_days, "max": cfg.ttl_max_days},
        "endpoint_hint": cfg.endpoint_hint,
    }


@admin_router.get("/keys")
async def list_keys(request: Request, scope: str = "mine", state: str | None = None):
    store, who = _caller(request)
    rows = await _do(store, who, lambda: store.list(who, scope=scope, state=state))
    return {"keys": [resource(r, s) for r, s in rows]}


@admin_router.get("/keys/{key_id}")
async def get_key(request: Request, key_id: str):
    store, who = _caller(request)
    rec, state = await _do(store, who, lambda: store.get(key_id, who))
    return {"key": resource(rec, state)}


@admin_router.post("/keys")
async def request_key(request: Request):
    store, who = _caller(request)
    body = await _body(request, _NewKey)
    rec, secret = await _do(
        store,
        who,
        lambda: store.request(
            who,
            name=body.name,
            purpose=body.purpose,
            department=body.department,
            models=body.models,
            reason=body.reason,
            expires_in_days=body.expires_in_days,
        ),
    )
    if secret is None:
        return JSONResponse({"key": resource(rec)}, status_code=202)
    return JSONResponse(
        {"key": resource(rec), "secret": secret, "shown_once": True}, status_code=201
    )


@admin_router.post("/keys/{key_id}/claim")
async def claim_key(request: Request, key_id: str):
    store, who = _caller(request)
    await _body(request, _Empty)
    rec, secret = await _do(store, who, lambda: store.claim(key_id, who))
    return {"key": resource(rec), "secret": secret, "shown_once": True}


@admin_router.post("/keys/{key_id}/approve")
async def approve_key(request: Request, key_id: str):
    store, who = _caller(request)
    body = await _body(request, _Approve)
    rec = await _do(
        store, who, lambda: store.approve(key_id, who, models=body.models, note=body.note)
    )
    return {"key": resource(rec)}


@admin_router.post("/keys/{key_id}/refuse")
async def refuse_key(request: Request, key_id: str):
    store, who = _caller(request)
    body = await _body(request, _Refuse)
    rec = await _do(store, who, lambda: store.refuse(key_id, who, reason=body.reason))
    return {"key": resource(rec)}


@admin_router.post("/keys/{key_id}/renew")
async def renew_key(request: Request, key_id: str):
    store, who = _caller(request)
    body = await _body(request, _Renew)
    rec = await _do(
        store, who, lambda: store.renew(key_id, who, expires_in_days=body.expires_in_days)
    )
    return {"key": resource(rec)}


@admin_router.post("/keys/{key_id}/revoke")
async def revoke_key(request: Request, key_id: str):
    store, who = _caller(request)
    await _body(request, _Empty)
    rec = await _do(store, who, lambda: store.revoke(key_id, who))
    return {"key": resource(rec)}
