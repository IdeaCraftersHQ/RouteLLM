"""Local OIDC ID-token verification via JWKS file or cached JWKS URL.

PyJWT and cryptography are imported lazily inside verification and key-loading
functions so deployments that do not configure `auth.oidc` never load them.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from routellm.config import ConfigError

if TYPE_CHECKING:
    from routellm.auth import Principal

logger = logging.getLogger(__name__)

ALLOWED_ALGORITHMS = frozenset({"RS256", "RS384", "RS512", "ES256", "ES384", "ES512", "PS256"})
_RSA_ALGS = frozenset({"RS256", "RS384", "RS512", "PS256"})
_EC_ALGS = frozenset({"ES256", "ES384", "ES512"})
_JWKS_HTTP_TIMEOUT_S = 5.0


class GroupsOverflowError(Exception):
    """Raised when an OIDC token signals group claim overage with no local mapping."""

    def __init__(self, oid: str | None = None, message: str | None = None) -> None:
        self.oid = oid
        super().__init__(
            message
            or "OIDC token indicates group claim overflow and caller is not mapped in user_groups"
        )


def _require_jwt():
    """Lazily import PyJWT and cryptography, raising ConfigError if unavailable."""
    try:
        import cryptography  # noqa: F401
        import jwt
    except ImportError as exc:
        raise ConfigError(
            f"auth.oidc requires `PyJWT` and `cryptography` ({exc.name} is not installed)"
        ) from None
    return jwt


def _validate_group_list(groups: list[str]) -> list[str]:
    from routellm.auth import validate_group_names

    return list(validate_group_names(groups))


class OIDCConfig(BaseModel):
    """Configuration for local OIDC ID-token verification."""

    model_config = ConfigDict(extra="forbid")

    issuer: str
    audience: str | list[str]
    jwks_file: str | None = None
    jwks_url: str | None = None
    jwks_ttl_s: int = Field(default=3600, gt=0)
    algorithms: list[str] = Field(default_factory=lambda: ["RS256", "ES256"])
    oid_claim: str = "oid"
    fallback_sub: bool = False
    groups_claim: str = "groups"
    group_ids: dict[str, str] = Field(default_factory=dict)
    unmapped_groups: Literal["drop", "keep"] | None = None
    user_groups: dict[str, list[str]] = Field(default_factory=dict)
    on_groups_overflow: Literal["deny", "fallback"] = "deny"
    allowed_classes: list[str] = Field(default_factory=list)

    @field_validator("issuer", "oid_claim", "groups_claim")
    @classmethod
    def _non_empty_str(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("audience")
    @classmethod
    def _valid_audience(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("audience must be a non-empty string")
            return value
        if not value or any(not isinstance(a, str) or not a.strip() for a in value):
            raise ValueError("audience list must contain non-empty strings")
        return value

    @field_validator("algorithms")
    @classmethod
    def _valid_algorithms(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("algorithms must list at least one asymmetric algorithm")
        for alg in value:
            upper = alg.upper()
            if upper == "NONE" or upper.startswith("HS"):
                raise ValueError(f"algorithm {alg!r} is forbidden; use asymmetric RS*/ES*/PS256")
            if alg not in ALLOWED_ALGORITHMS:
                allowed = ", ".join(sorted(ALLOWED_ALGORITHMS))
                raise ValueError(f"unsupported algorithm {alg!r}; allowed: {allowed}")
        return list(dict.fromkeys(value))

    @field_validator("group_ids")
    @classmethod
    def _valid_group_ids(cls, value: dict[str, str]) -> dict[str, str]:
        if value:
            _validate_group_list(list(value.values()))
        return value

    @field_validator("user_groups")
    @classmethod
    def _valid_user_groups(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        return {uid: _validate_group_list(groups) for uid, groups in value.items()}

    @model_validator(mode="after")
    def _valid_jwks_source(self) -> OIDCConfig:
        if not self.jwks_file and not self.jwks_url:
            raise ValueError("at least one of `jwks_file` or `jwks_url` is required")
        if self.jwks_file is not None and not self.jwks_file.strip():
            raise ValueError("`jwks_file` must be a non-empty path")
        if self.jwks_url is not None:
            parsed = urlsplit(self.jwks_url)
            if parsed.scheme not in {"https", "http"} or not parsed.hostname:
                raise ValueError("`jwks_url` must be an https:// URL or a non-public http:// URL")
            if parsed.scheme == "http":
                from routellm.endpoints import NON_PUBLIC_HOSTS, is_non_public_base

                if not is_non_public_base(self.jwks_url):
                    raise ValueError(
                        f"`jwks_url` over plain http:// must target {NON_PUBLIC_HOSTS}; use https://"
                    )
        return self


@dataclass(frozen=True)
class _ParsedKey:
    kid: str | None
    kty: str
    alg: str | None
    key: Any


def _parse_jwks_bytes(raw: bytes, source: str) -> list[_ParsedKey]:
    jwt = _require_jwt()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{source}: invalid JWKS JSON: {type(exc).__name__}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("keys"), list):
        raise ConfigError(f"{source}: JWKS must be a JSON object with a `keys` list")

    parsed: list[_ParsedKey] = []
    for item in doc["keys"]:
        if not isinstance(item, dict):
            continue
        kty = item.get("kty")
        if kty not in {"RSA", "EC"}:
            continue
        use = item.get("use")
        if use is not None and use != "sig":
            continue
        try:
            jwk_obj = jwt.PyJWK.from_dict(item)
        except Exception:
            continue
        parsed.append(
            _ParsedKey(
                kid=item.get("kid") if isinstance(item.get("kid"), str) else None,
                kty=kty,
                alg=item.get("alg") if isinstance(item.get("alg"), str) else None,
                key=jwk_obj.key,
            )
        )
    return parsed


def _fetch_jwks_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=_JWKS_HTTP_TIMEOUT_S) as resp:
        return resp.read()


def _key_matches_alg(entry: _ParsedKey, alg: str) -> bool:
    if entry.alg is not None and entry.alg != alg:
        return False
    if alg in _RSA_ALGS:
        return entry.kty == "RSA"
    if alg in _EC_ALGS:
        return entry.kty == "EC"
    return False


def _is_groups_overflow(claims: Mapping[str, Any], groups_claim: str) -> bool:
    if claims.get("hasgroups") is True:
        return True
    claim_names = claims.get("_claim_names")
    return isinstance(claim_names, Mapping) and groups_claim in claim_names


class OIDCResolver:
    """Verify OIDC ID tokens locally against a JWKS file and/or cached JWKS URL."""

    def __init__(
        self,
        config: OIDCConfig,
        *,
        clock: Callable[[], float] | None = None,
        jwks_fetcher: Callable[[str], bytes] | None = None,
    ) -> None:
        self.config = config
        self._clock = clock or time.monotonic
        self._fetcher = jwks_fetcher or _fetch_jwks_url
        self._lock = threading.Lock()
        self._file_jwks_raw: bytes | None = None
        self._file_keys: list[_ParsedKey] = []
        self._url_keys: list[_ParsedKey] = []
        self._url_fetched_at: float | None = None

        if config.jwks_file is not None:
            path = Path(config.jwks_file)
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise ConfigError(
                    f"auth.oidc.jwks_file {path}: cannot read: {type(exc).__name__}"
                ) from None
            keys = _parse_jwks_bytes(raw, f"auth.oidc.jwks_file {path}")
            if not keys:
                raise ConfigError(f"auth.oidc.jwks_file {path}: no usable RSA/EC signing keys")
            self._file_jwks_raw = raw
            self._file_keys = keys

    def principals(self) -> None:
        """OIDC callers are dynamic and cannot be statically enumerated."""
        return None

    def group_references(self) -> list[tuple[str, str]]:
        """`(where, group)` for every group `group_ids` and `user_groups` map onto."""
        refs = [(f"auth.oidc.group_ids[{raw!r}]", g) for raw, g in self.config.group_ids.items()]
        for oid, groups in self.config.user_groups.items():
            refs.extend((f"auth.oidc.user_groups[{oid!r}]", g) for g in groups)
        return refs

    def same_keys(self, other: object) -> bool:
        """Whether `other` has the exact same OIDC config and local JWKS content."""
        return (
            isinstance(other, OIDCResolver)
            and self.config == other.config
            and self._file_jwks_raw == other._file_jwks_raw
        )

    def _get_url_keys(self, *, force_refresh: bool = False) -> tuple[list[_ParsedKey], bool]:
        """Return `(keys, refreshed_now)` from the cached JWKS URL."""
        if self.config.jwks_url is None:
            return [], False
        now = self._clock()
        with self._lock:
            stale = (
                self._url_fetched_at is None
                or (now - self._url_fetched_at) >= self.config.jwks_ttl_s
            )
            if not force_refresh and not stale:
                return list(self._url_keys), False
            try:
                raw = self._fetcher(self.config.jwks_url)
                keys = _parse_jwks_bytes(raw, f"auth.oidc.jwks_url {self.config.jwks_url}")
            except (urllib.error.URLError, OSError, ConfigError) as exc:
                logger.warning("OIDC JWKS fetch failed: %s", type(exc).__name__)
                return [], True
            self._url_keys = keys
            self._url_fetched_at = now
            return list(keys), True

    def _candidate_keys(
        self, kid: str | None, alg: str, *, force_refresh: bool = False
    ) -> tuple[list[_ParsedKey], bool]:
        url_keys, refreshed = self._get_url_keys(force_refresh=force_refresh)
        all_keys = [*self._file_keys, *url_keys]
        if kid is not None:
            return [k for k in all_keys if k.kid == kid and _key_matches_alg(k, alg)], refreshed
        return [k for k in all_keys if _key_matches_alg(k, alg)], refreshed

    def _decode_token(self, bearer: str) -> dict[str, Any] | None:
        jwt = _require_jwt()
        try:
            header = jwt.get_unverified_header(bearer)
        except jwt.PyJWTError:
            return None

        alg = header.get("alg")
        if (
            not isinstance(alg, str)
            or alg not in ALLOWED_ALGORITHMS
            or alg not in self.config.algorithms
        ):
            return None

        kid = header.get("kid") if isinstance(header.get("kid"), str) else None
        candidates, refreshed = self._candidate_keys(kid, alg, force_refresh=False)
        if not candidates and kid is not None and self.config.jwks_url and not refreshed:
            candidates, _ = self._candidate_keys(kid, alg, force_refresh=True)

        for entry in candidates:
            try:
                return jwt.decode(
                    bearer,
                    entry.key,
                    algorithms=[alg],
                    issuer=self.config.issuer,
                    audience=self.config.audience,
                    options={"require": ["exp", "iss", "aud"]},
                )
            except jwt.PyJWTError:
                continue
        return None

    def _extract_oid(self, claims: Mapping[str, Any]) -> str | None:
        oid = claims.get(self.config.oid_claim)
        if isinstance(oid, str) and oid.strip():
            return oid
        if self.config.fallback_sub:
            sub = claims.get("sub")
            if isinstance(sub, str) and sub.strip():
                return sub
        return None

    def _resolve_groups(self, claims: Mapping[str, Any], oid: str) -> tuple[str, ...]:
        cfg = self.config
        if _is_groups_overflow(claims, cfg.groups_claim):
            if oid in cfg.user_groups:
                return tuple(dict.fromkeys(cfg.user_groups[oid]))
            if cfg.on_groups_overflow == "fallback":
                return ()
            raise GroupsOverflowError(oid)

        raw = claims.get(cfg.groups_claim)
        raw_list = [g for g in raw if isinstance(g, str)] if isinstance(raw, list) else []
        unmapped_mode = (
            cfg.unmapped_groups
            if cfg.unmapped_groups is not None
            else ("drop" if cfg.group_ids else "keep")
        )
        resolved: list[str] = []
        for g in raw_list:
            if g in cfg.group_ids:
                resolved.append(cfg.group_ids[g])
            elif unmapped_mode == "keep":
                resolved.append(g)
        resolved.extend(cfg.user_groups.get(oid, ()))
        return tuple(dict.fromkeys(resolved))

    def resolve(self, bearer: str, headers: Mapping[str, str] | None = None) -> Principal | None:
        """Verify an OIDC ID token and return a user `Principal`, or None if invalid."""
        del headers
        from routellm.auth import Principal

        if not bearer:
            return None
        claims = self._decode_token(bearer)
        if claims is None:
            return None
        oid = self._extract_oid(claims)
        if oid is None:
            return None
        groups = self._resolve_groups(claims, oid)
        return Principal(
            principal=oid,
            allowed_classes=tuple(self.config.allowed_classes),
            kind="user",
            groups=groups,
            oid=oid,
        )


def build_oidc_resolver(raw: Mapping[str, Any], resolve_path) -> OIDCResolver:
    """Validate an `auth.oidc:` mapping and return an `OIDCResolver`."""
    data = dict(raw)
    if "jwks_file" in data and data["jwks_file"] is not None:
        if not isinstance(data["jwks_file"], str) or not data["jwks_file"].strip():
            raise ConfigError("invalid `auth.oidc` section: `jwks_file` must be a non-empty string")
        data["jwks_file"] = str(resolve_path("auth.oidc.jwks_file", data["jwks_file"]))
    try:
        cfg = OIDCConfig(**data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"invalid `auth.oidc` section: {problems}") from None
    return OIDCResolver(cfg)
