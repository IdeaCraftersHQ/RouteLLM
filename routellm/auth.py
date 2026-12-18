"""Caller identity: a bearer key mapped to a principal.

Off unless the config has an `auth:` section, which keeps the server as
it has always been: unauthenticated. With `auth.keys_file` set, every
route except `/health` needs `Authorization: Bearer <key>`; a missing or
unknown key is a 401 and the matched caller is exposed as a `Principal`
on `request.state.principal`.

The keys file holds hashes, never keys:

    keys:
      - key_sha256: "<64 hex chars: sha256 of the key>"
        principal: team-a
        profile: default            # optional
        allowed_classes: [public]   # optional

A key held by a trusted proxy may carry several clients, named per
request by a header. Opt in per entry; entries without it are
untouched and the header is ignored for them:

        client_header: X-Route-Client
        clients:
          web: {profile: web, allowed_classes: [public]}   # both optional
          batch: {}

With the header present and listed, the principal is `<principal>/<client>`
(profile and classes from the client, else the entry's); present but not
listed is a 403 (`ClientNotListed`); absent is the entry's own principal.
Only a key that is already valid reaches this step, so use it only for a
proxy that sets the header itself and strips any the caller sent.

A key never sits in the config or on a command line; the operator
hashes it (`printf %s "$KEY" | shasum -a 256`) and keeps the key
wherever the caller does. An entry carrying a clear-text key
(`key:`, `api_key:`, ...) is refused at startup.

`PrincipalResolver` is the seam: anything with `resolve(bearer)` can
replace the static map.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from routellm.config import ConfigError, require_shape

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_HEADER_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_CLIENT_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_GROUP_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_CLEARTEXT_FIELDS = ("key", "api_key", "secret", "token", "bearer", "password")


def validate_group_names(groups: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Validate group names and deduplicate preserving order."""
    out: list[str] = []
    seen: set[str] = set()
    for name in groups:
        if not isinstance(name, str) or not _GROUP_NAME.match(name):
            raise ValueError(
                "group names must be 1-64 chars starting with a letter or digit "
                "followed by letters, digits, `.`, `_`, or `-`"
            )
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


@dataclass(frozen=True)
class Principal:
    """Who is calling.

    Parameters
    ----------
    principal : str
        Stable caller name; what audit and cache isolation key on.
    profile : str, optional
        Caller profile name, if the key map carries one.
    allowed_classes : tuple of str
        Data classes this caller may send. Empty means none.
    kind : {"user", "service"}, optional
        Caller kind, when known.
    groups : tuple of str
        Group memberships carried by this principal, deduplicated in order.
    oid : str, optional
        Object identifier from an OIDC ID token, when authenticated via OIDC.
    allowed_models : tuple of str, optional
        Tier or endpoint names this caller may address, when its key carries
        a list of its own; None means the key limits nothing here.
    """

    principal: str
    profile: str | None = None
    allowed_classes: tuple[str, ...] = ()
    kind: Literal["user", "service"] | None = None
    groups: tuple[str, ...] = ()
    oid: str | None = None
    allowed_models: tuple[str, ...] | None = None

    def allows(self, data_class: str) -> bool:
        return data_class in self.allowed_classes


#: The caller of the request being served, for code that has no
#: `Request` in hand. Set by the auth dependency; None when auth is off.
current_principal: ContextVar[Principal | None] = ContextVar("current_principal", default=None)


class ClientNotListed(Exception):
    """A valid key whose `client_header` names a client the entry does not list.

    The value sent is deliberately not kept: it is caller-controlled and
    unbounded, and nothing downstream needs it.
    """

    def __init__(self, header: str):
        super().__init__(f"client named by header {header} is not listed for this key")
        self.header = header


class PrincipalResolver(Protocol):
    """Maps a presented bearer token to a principal, or None if unknown.

    `headers` are the request headers, for a resolver that lets a key
    name a client; one that does not may ignore them. It may raise
    `ClientNotListed` for a valid key naming an unlisted client.
    """

    def resolve(
        self, bearer: str, headers: Mapping[str, str] | None = None
    ) -> Principal | None: ...


@dataclass(frozen=True)
class TrustedProxy:
    """An entry's opt-in: the header naming a client, and the clients it may name."""

    header: str
    clients: dict[str, Principal]


class _Client(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str | None = None
    allowed_classes: list[str] | None = None
    groups: list[str] | None = None

    @field_validator("groups")
    @classmethod
    def _valid_groups(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return list(validate_group_names(value))


class _Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key_sha256: str
    principal: str
    profile: str | None = None
    allowed_classes: list[str] = Field(default_factory=list)
    kind: Literal["user", "service"]
    groups: list[str] = Field(default_factory=list)
    client_header: str | None = None
    clients: dict[str, _Client] | None = None

    @field_validator("groups")
    @classmethod
    def _valid_groups(cls, value: list[str]) -> list[str]:
        return list(validate_group_names(value))

    @model_validator(mode="after")
    def _trusted_proxy(self) -> _Entry:
        if (self.client_header is None) != (self.clients is None):
            raise ValueError("`client_header` and `clients` go together")
        if self.client_header is None:
            return self
        if not _HEADER_TOKEN.match(self.client_header):
            raise ValueError("`client_header` is not a valid header name")
        if not self.clients:
            raise ValueError("`clients` must name at least one client")
        for name in self.clients:
            if not _CLIENT_NAME.match(name):
                raise ValueError("client names are 1-64 chars of letters, digits, `.`, `_`, `-`")
        return self


class _KeysFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: list[_Entry] = []


class StaticKeyResolver:
    """Resolve against a fixed list of (sha256, principal[, proxy]) entries.

    The presented key is hashed and compared with every entry using a
    constant-time comparison, with no early exit, so response time does
    not say which entry (if any) was close. Only after a key matches is
    the client header read, and only for an entry that opted in.
    """

    def __init__(self, entries: list[tuple]):
        self._entries = [(e[0], e[1], e[2] if len(e) > 2 else None) for e in entries]

    def __len__(self) -> int:
        return len(self._entries)

    def same_keys(self, other: object) -> bool:
        """Whether `other` resolves exactly the same keys to the same principals."""
        return isinstance(other, StaticKeyResolver) and self._entries == other._entries

    def principals(self) -> list[Principal]:
        """Every principal the map can yield, client ones included, for startup checks."""
        out: list[Principal] = []
        for _, principal, proxy in self._entries:
            out.append(principal)
            if proxy is not None:
                out.extend(proxy.clients.values())
        return out

    def group_references(self) -> list[tuple[str, str]]:
        """`(where, group)` for every group a key or client names, for startup checks."""
        refs: list[tuple[str, str]] = []
        for _, principal, proxy in self._entries:
            who = [principal, *(proxy.clients.values() if proxy else ())]
            refs.extend((f"key principal `{p.principal}`", g) for p in who for g in p.groups)
        return refs

    def resolve(self, bearer: str, headers: Mapping[str, str] | None = None) -> Principal | None:
        digest = hashlib.sha256(bearer.encode("utf-8")).digest()
        found: tuple[Principal, TrustedProxy | None] | None = None
        for known, principal, proxy in self._entries:
            if hmac.compare_digest(digest, known):
                found = (principal, proxy)
        if found is None:
            return None
        principal, proxy = found
        if proxy is None or headers is None:
            return principal
        client = headers.get(proxy.header)
        if client is None:
            return principal
        resolved = proxy.clients.get(client)
        if resolved is None:
            raise ClientNotListed(proxy.header)
        return resolved


def load_keys_file(path: Path) -> StaticKeyResolver:
    """Read a keys file into a resolver, refusing anything that holds a key.

    Raises
    ------
    ConfigError
        If the file is unreadable or malformed, an entry carries a
        clear-text key, an entry has no `kind` (`user` or `service`), a hash
        is not 64 hex chars, or two entries share a hash. Messages name the
        entry's position and, for a missing `kind`, its principal; never
        its content.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"auth.keys_file {path}: cannot read: {type(exc).__name__}") from None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"auth.keys_file {path}: top level must be a mapping with `keys:`")

    items = raw.get("keys") or []
    if not isinstance(items, list):
        raise ConfigError(f"auth.keys_file {path}: `keys:` must be a list")
    for i, item in enumerate(items):
        if isinstance(item, dict):
            bad = [f for f in _CLEARTEXT_FIELDS if f in item]
            if bad:
                raise ConfigError(
                    f"auth.keys_file {path}: entry {i} has a clear-text "
                    f"`{bad[0]}`; store only `key_sha256` (sha256 of the key)"
                )
            if item.get("kind") is None:
                who = item.get("principal")
                named = f" (principal `{who}`)" if isinstance(who, str) and who else ""
                raise ConfigError(
                    f"auth.keys_file {path}: entry {i}{named} has no `kind`; "
                    "set `kind: user` or `kind: service`"
                )
    try:
        parsed = _KeysFile(**raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        # Pydantic echoes input values only in `input`, which is not used.
        raise ConfigError(f"auth.keys_file {path}: {problems}") from None

    entries: list[tuple[bytes, Principal, TrustedProxy | None]] = []
    seen: set[bytes] = set()
    names: set[str] = set()
    for i, e in enumerate(parsed.keys):
        if not _HEX64.match(e.key_sha256):
            raise ConfigError(
                f"auth.keys_file {path}: entry {i} `key_sha256` is not a "
                "64-character hex sha256; a clear-text key does not belong here"
            )
        digest = bytes.fromhex(e.key_sha256)
        if digest in seen:
            raise ConfigError(f"auth.keys_file {path}: entry {i} repeats an earlier key_sha256")
        seen.add(digest)
        entry_groups = tuple(e.groups)
        principal = Principal(
            e.principal,
            e.profile,
            tuple(e.allowed_classes),
            kind=e.kind,
            groups=entry_groups,
        )
        proxy = None
        if e.client_header is not None and e.clients is not None:
            proxy = TrustedProxy(
                e.client_header,
                {
                    name: Principal(
                        f"{e.principal}/{name}",
                        c.profile if c.profile is not None else e.profile,
                        tuple(
                            c.allowed_classes
                            if c.allowed_classes is not None
                            else e.allowed_classes
                        ),
                        kind=e.kind,
                        groups=tuple(c.groups) if c.groups is not None else entry_groups,
                    )
                    for name, c in e.clients.items()
                },
            )
        for who in [principal, *(proxy.clients.values() if proxy else ())]:
            if who.principal in names:
                raise ConfigError(
                    f"auth.keys_file {path}: entry {i} yields principal "
                    f"`{who.principal}`, already taken by another entry or client"
                )
            names.add(who.principal)
        entries.append((digest, principal, proxy))
    if not entries:
        raise ConfigError(f"auth.keys_file {path}: no keys; auth on with no keys admits nobody")
    return StaticKeyResolver(entries)


def _same_part(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    same = getattr(left, "same_keys", None)
    if same is not None:
        return bool(same(right))
    return left == right


class CompositeResolver:
    """Resolve callers across OIDC ID tokens, static keys, and SQLite service keys."""

    def __init__(
        self,
        *,
        static: StaticKeyResolver | None = None,
        service_keys: Any | None = None,
        oidc: Any | None = None,
        app_keys: Any | None = None,
    ) -> None:
        self.static = static
        self.service_keys = service_keys
        self.oidc = oidc
        self.app_keys = app_keys

    def resolve(self, bearer: str, headers: Mapping[str, str] | None = None) -> Principal | None:
        if self.app_keys is not None and self.app_keys.owns(bearer):
            return self.app_keys.resolve(bearer, headers)
        if self.oidc is not None and bearer.startswith("eyJ") and bearer.count(".") == 2:
            return self.oidc.resolve(bearer, headers)
        if self.static is not None:
            found = self.static.resolve(bearer, headers)
            if found is not None:
                return found
        if self.service_keys is not None:
            return self.service_keys.resolve(bearer, headers)
        return None

    def group_references(self) -> list[tuple[str, str]]:
        """`(where, group)` for every group the static keys and the OIDC mapping name."""
        refs: list[tuple[str, str]] = []
        for part in (self.static, self.oidc):
            if part is not None:
                refs.extend(part.group_references())
        return refs

    def principals(self) -> list[Principal] | None:
        """Combined static and active service principals, or None when OIDC is active."""
        if self.oidc is not None:
            return None
        out: list[Principal] = []
        if self.static is not None:
            out.extend(self.static.principals())
        if self.service_keys is not None:
            out.extend(self.service_keys.principals())
        return out

    def same_keys(self, other: object) -> bool:
        """Whether `other` represents the exact same auth sources for reload diffing."""
        if not isinstance(other, CompositeResolver):
            return False
        return (
            _same_part(self.static, other.static)
            and _same_part(self.service_keys, other.service_keys)
            and _same_part(self.oidc, other.oidc)
            and _same_part(self.app_keys, other.app_keys)
        )

    def close(self) -> None:
        """Close any stateful backing store owned by this resolver."""
        for part in (self.service_keys, self.app_keys):
            if part is not None and hasattr(part, "close"):
                part.close()


_AUTH_KEYS = frozenset({"keys_file", "service_keys_db", "oidc"})


def build_auth(file_config: dict[str, Any] | None, config_path: str | None, resolve_path=None):
    """Return the resolver the `auth:` section asks for, else None (auth off)."""
    raw = (file_config or {}).get("auth")
    authority = (file_config or {}).get("key_authority")
    if raw is None:
        if authority is not None:
            raise ConfigError("`key_authority:` needs `auth.oidc`: key requests are made with OIDC tokens")
        return None
    require_shape(raw, "auth:")
    unknown = set(raw) - _AUTH_KEYS
    if unknown:
        raise ConfigError(f"invalid `auth:` section: unknown key(s) {sorted(unknown)}")

    has_keys_file = "keys_file" in raw and raw["keys_file"] is not None
    has_service_db = "service_keys_db" in raw and raw["service_keys_db"] is not None
    has_oidc = "oidc" in raw and raw["oidc"] is not None
    if not (has_keys_file or has_service_db or has_oidc):
        raise ConfigError(
            "invalid `auth:` section: at least one of `keys_file`, `service_keys_db`, "
            "or `oidc` is required"
        )

    from routellm.config import path_resolver

    resolve = path_resolver(config_path, resolve_path)
    static: StaticKeyResolver | None = None
    service_keys = None
    oidc = None

    if has_keys_file:
        keys_file = raw["keys_file"]
        if not isinstance(keys_file, str) or not keys_file:
            raise ConfigError("invalid `auth:` section: `keys_file` must be a non-empty string")
        static = load_keys_file(resolve("auth.keys_file", keys_file))

    if has_service_db:
        db_val = raw["service_keys_db"]
        if not isinstance(db_val, str) or not db_val:
            raise ConfigError(
                "invalid `auth:` section: `service_keys_db` must be a non-empty string"
            )
        from routellm.service_keys import ServiceKeyStore

        service_keys = ServiceKeyStore(resolve("auth.service_keys_db", db_val))

    if has_oidc:
        raw_oidc = require_shape(raw["oidc"], "auth.oidc")
        from routellm.auth_oidc import build_oidc_resolver

        oidc = build_oidc_resolver(raw_oidc, resolve)

    app_keys = None
    if authority is not None:
        if oidc is None:
            raise ConfigError("`key_authority:` needs `auth.oidc`: key requests are made with OIDC tokens")
        from routellm.app_keys import AppKeyStore, parse_key_authority

        cfg = parse_key_authority(require_shape(authority, "key_authority:"), resolve)
        app_keys = AppKeyStore(cfg.store, cfg)

    if static is not None and service_keys is None and oidc is None and app_keys is None:
        return static
    return CompositeResolver(
        static=static, service_keys=service_keys, oidc=oidc, app_keys=app_keys
    )


def bearer_token(authorization: str | None) -> str | None:
    """The token of an `Authorization: Bearer` header, or None."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token
