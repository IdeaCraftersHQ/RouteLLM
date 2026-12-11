"""Selectable provider credentials: declarations, endpoint resolution, and canonical facts.

Top-level `credentials:` declares reusable credential units that reference an
environment variable (`api_key_env`), never a clear-text secret::

    credentials:
      openai/marketing:
        provider: openai
        api_key_env: CRED_OPENAI_MARKETING
        api_base: null
        tags: [team:sales]
        weight: 1

Endpoints may reference one credential (`credential:`) or several
(`credentials:` shorthand or `keys: [{credential: ...}]`).
`endpoint_credential_facts` computes the canonical `(provider, credential,
aliases, tags)` view used by policy checks and walk labels.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, model_validator

from routellm.governance import parse_jur, split_tag

if TYPE_CHECKING:
    from routellm.targets import EndpointKey

CREDENTIAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$")
PROVIDER_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_SANITIZE_NAME = re.compile(r"[/.-]+")

#: Clear-text secret field names refused with a pointer to `api_key_env`.
SECRET_FIELDS: frozenset[str] = frozenset({"api_key", "key", "secret", "token"})

#: A positive, finite weight; a bool is refused rather than read as 1.
_Weight = Annotated[StrictInt | StrictFloat, Field(gt=0, allow_inf_nan=False)]


def refuse_secret_fields(kind: str, data: Any) -> None:
    """Refuse clear-text secret fields before generic unknown-key checks."""
    if not isinstance(data, dict):
        return
    for field in data:
        if field in SECRET_FIELDS:
            raise ValueError(
                f"{kind}: clear-text secret field {field!r} is not allowed; "
                "set `api_key_env` to name an environment variable instead."
            )


def _refuse_unknown(kind: str, data: Any, fields: Iterable[str]) -> None:
    if not isinstance(data, dict):
        return
    known = sorted(fields)
    for key in data:
        if key in known:
            continue
        hint = difflib.get_close_matches(str(key), known, n=1)
        raise ValueError(
            f"{kind}: unknown key {key!r}"
            + (f" (did you mean {hint[0]!r}?)" if hint else "")
            + f"; allowed keys: {', '.join(known)}"
        )


def sanitize_credential_name(credential_id: str) -> str:
    """Turn a credential ID into a valid `[A-Za-z0-9_]+` key/slot name."""
    return _SANITIZE_NAME.sub("_", credential_id)


def _merge_tags(*groups: Iterable[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for tag in group:
            if tag not in seen:
                seen.add(tag)
                merged.append(tag)
    return merged


class CredentialSpec(BaseModel):
    """One declared credential unit under the top-level `credentials:` section.

    Attributes
    ----------
    id : str
        Credential identifier matching `^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$`.
    provider : str, optional
        Provider name. Derived from the prefix when `id` is `<provider>/<name>`;
        must agree when both are given.
    api_key_env : str
        Environment variable holding the credential secret, read at call time.
    api_base : str, optional
        Default base URL for calls made with this credential.
    tags : tuple[str, ...]
        Tags attached to endpoints/keys using this credential.
    weight : int or float
        Default positive weight when used in multi-credential endpoints.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    id: str
    provider: str | None = None
    api_key_env: str
    api_base: str | None = None
    tags: tuple[str, ...] = ()
    weight: _Weight = 1

    @model_validator(mode="before")
    @classmethod
    def _refuse_bad_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            kind = f"credential {data.get('id')!r}"
            refuse_secret_fields(kind, data)
            _refuse_unknown(kind, data, cls.model_fields)
        return data

    @model_validator(mode="after")
    def _validate_fields(self) -> CredentialSpec:
        if not CREDENTIAL_ID_PATTERN.match(self.id):
            raise ValueError(
                f"credential {self.id!r}: id must match ^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$"
            )
        if not self.api_key_env.strip():
            raise ValueError(
                f"credential {self.id!r}: `api_key_env` must name an environment variable"
            )
        if self.provider is not None and not PROVIDER_PATTERN.match(self.provider):
            raise ValueError(
                f"credential {self.id!r}: provider {self.provider!r} must match ^[A-Za-z0-9_.-]+$"
            )
        if "/" in self.id:
            prefix = self.id.split("/", 1)[0]
            if self.provider is None:
                self.provider = prefix
            elif self.provider != prefix:
                raise ValueError(
                    f"credential {self.id!r}: provider {self.provider!r} "
                    f"does not match id prefix {prefix!r}"
                )
        return self


@dataclass(frozen=True)
class CredentialFacts:
    """Canonical provider, credential ID, matchable aliases, and effective tags."""

    provider: str | None
    credential: str | None
    aliases: frozenset[str]
    tags: frozenset[str]


def _first_tag_value(ordered_tags: Iterable[str], namespace: str) -> str | None:
    for tag in ordered_tags:
        parts = split_tag(tag)
        if parts is not None and parts[0] == namespace and parts[1]:
            return parts[1]
    return None


def _all_tag_values(ordered_tags: Iterable[str], namespace: str) -> list[str]:
    values: list[str] = []
    for tag in ordered_tags:
        parts = split_tag(tag)
        if parts is not None and parts[0] == namespace and parts[1]:
            values.append(parts[1])
    return values


def _endpoint_provider(
    endpoint: Any,
    key: EndpointKey | None,
    ordered_tags: tuple[str, ...],
) -> str | None:
    if key is not None and key.provider:
        return key.provider
    if key is None:
        cred_provider = getattr(endpoint, "_credential_provider", None)
        if cred_provider:
            return cred_provider
        ep_cred = getattr(endpoint, "credential", None)
        if isinstance(ep_cred, str) and "/" in ep_cred:
            return ep_cred.split("/", 1)[0]
    tag_provider = _first_tag_value(ordered_tags, "provider")
    if tag_provider is not None:
        return tag_provider
    custom = (getattr(endpoint, "extra", None) or {}).get("custom_llm_provider")
    if isinstance(custom, str) and custom.strip():
        return custom.strip()
    model = getattr(endpoint, "model", "") or ""
    if "/" in model:
        prefix = model.split("/", 1)[0].strip()
        if prefix:
            return prefix
    return None


def endpoint_credential_facts(
    endpoint: Any,
    key: EndpointKey | None = None,
) -> CredentialFacts:
    """Return canonical `(provider, credential, aliases, tags)` for an endpoint/key."""
    key_tags = tuple(key.tags) if key is not None else ()
    ep_tags = tuple(getattr(endpoint, "tags", None) or ())
    ordered_tags = key_tags + ep_tags
    effective_tags = frozenset(ordered_tags)

    provider = _endpoint_provider(endpoint, key, ordered_tags)

    cred_tags = _all_tag_values(ordered_tags, "cred")
    explicit_cred = (key.credential if key is not None else None) or getattr(
        endpoint, "credential", None
    )

    credential: str | None
    if explicit_cred:
        credential = explicit_cred
    elif cred_tags:
        raw_cred = cred_tags[0]
        credential = f"{provider}/{raw_cred}" if provider and "/" not in raw_cred else raw_cred
    elif key is not None:
        credential = f"{provider}/{key.name}" if provider else key.name
    else:
        credential = None

    aliases: set[str] = set()
    if credential:
        aliases.add(credential)
    for bare in cred_tags:
        aliases.add(bare)
    if key is not None:
        aliases.add(key.name)
        if provider:
            aliases.add(f"{provider}/{key.name}")

    return CredentialFacts(
        provider=provider,
        credential=credential,
        aliases=frozenset(aliases),
        tags=effective_tags,
    )


def has_explicit_credential(endpoint: Any, key: EndpointKey | None = None) -> bool:
    """Whether an endpoint/key has an explicit credential declaration or `cred:` tag."""
    if key is not None and key.credential is not None:
        return True
    if getattr(endpoint, "credential", None) is not None:
        return True
    ordered_tags = (tuple(key.tags) if key is not None else ()) + tuple(
        getattr(endpoint, "tags", None) or ()
    )
    return _first_tag_value(ordered_tags, "cred") is not None


def parse_credentials(raw: dict[str, dict[str, Any]]) -> dict[str, CredentialSpec]:
    """Build and validate `CredentialSpec` entries from normalized `credentials:` specs."""
    parsed: dict[str, CredentialSpec] = {}
    for cred_id, spec in raw.items():
        if not isinstance(cred_id, str):
            raise ValueError(f"credential key {cred_id!r} must be a string")
        if "id" in spec:
            raise ValueError(
                f"credential {cred_id!r}: unknown key 'id'; "
                "the mapping key already names the credential"
            )
        parsed[cred_id] = CredentialSpec(id=cred_id, **spec)
    return parsed


def _lookup_credential(
    endpoint_name: str, cred_id: Any, credentials: dict[str, CredentialSpec]
) -> CredentialSpec:
    if not isinstance(cred_id, str) or not CREDENTIAL_ID_PATTERN.match(cred_id):
        raise ValueError(
            f"endpoint {endpoint_name!r}: invalid credential id {cred_id!r}; "
            "must match ^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$"
        )
    spec = credentials.get(cred_id)
    if spec is None:
        known = ", ".join(sorted(credentials)) or "<none>"
        raise ValueError(
            f"endpoint {endpoint_name!r} references unknown credential {cred_id!r}; "
            f"known credentials: {known}"
        )
    return spec


def _resolve_key_entry(
    endpoint_name: str,
    entry: Any,
    credentials: dict[str, CredentialSpec],
) -> Any:
    if not isinstance(entry, dict) or entry.get("credential") is None:
        return entry
    if entry.get("api_key_env") is not None:
        raise ValueError(
            f"endpoint {endpoint_name!r}: key entry cannot set both `credential` and `api_key_env`"
        )
    cspec = _lookup_credential(endpoint_name, entry["credential"], credentials)
    merged = dict(entry)
    if merged.get("provider") is not None and cspec.provider is not None:
        if merged["provider"] != cspec.provider:
            raise ValueError(
                f"endpoint {endpoint_name!r}: key provider {merged['provider']!r} "
                f"disagrees with credential {cspec.id!r} provider {cspec.provider!r}"
            )
    merged["credential"] = cspec.id
    merged["api_key_env"] = cspec.api_key_env
    if merged.get("provider") is None and cspec.provider is not None:
        merged["provider"] = cspec.provider
    if merged.get("api_base") is None and cspec.api_base is not None:
        merged["api_base"] = cspec.api_base
    if "weight" not in merged:
        merged["weight"] = cspec.weight
    entry_tags = merged.get("tags")
    if entry_tags is None:
        merged["tags"] = list(cspec.tags)
    elif isinstance(entry_tags, (list, tuple)):
        merged["tags"] = _merge_tags(entry_tags, cspec.tags)
    return merged


def resolve_endpoint_spec(
    name: str,
    spec: dict[str, Any],
    credentials: dict[str, CredentialSpec],
) -> tuple[dict[str, Any], str | None]:
    """Validate and expand credential references in a raw endpoint config dict.

    Returns `(resolved_spec, single_credential_provider)`.
    """
    out = dict(spec)
    has_cred = out.get("credential") is not None
    has_creds = "credentials" in out and out.get("credentials") is not None
    has_keys = out.get("keys") is not None
    has_env = out.get("api_key_env") is not None

    if has_cred:
        for other_flag, other_name in (
            (has_env, "api_key_env"),
            (has_keys, "keys"),
            (has_creds, "credentials"),
        ):
            if other_flag:
                raise ValueError(
                    f"endpoint {name!r} sets both `credential` and `{other_name}`; use one."
                )
    if has_creds:
        for other_flag, other_name in ((has_env, "api_key_env"), (has_keys, "keys")):
            if other_flag:
                raise ValueError(
                    f"endpoint {name!r} sets both `credentials` and `{other_name}`; use one."
                )

    if "credentials" in out:
        raw_creds = out.pop("credentials")
        if raw_creds is not None:
            if not isinstance(raw_creds, list) or not raw_creds:
                raise ValueError(
                    f"endpoint {name!r}: `credentials` must be a non-empty list of credential IDs"
                )
            out["keys"] = [{"credential": cid} for cid in raw_creds]

    if has_cred:
        cspec = _lookup_credential(name, out["credential"], credentials)
        out["credential"] = cspec.id
        out["api_key_env"] = cspec.api_key_env
        if out.get("api_base") is None and cspec.api_base is not None:
            out["api_base"] = cspec.api_base
        ep_tags = out.get("tags")
        if ep_tags is None:
            out["tags"] = list(cspec.tags)
        elif isinstance(ep_tags, list):
            out["tags"] = _merge_tags(ep_tags, cspec.tags)
        return out, cspec.provider

    if isinstance(out.get("keys"), list):
        out["keys"] = [_resolve_key_entry(name, entry, credentials) for entry in out["keys"]]

    return out, None


def resolve_endpoint_instance(endpoint: Any, credentials: dict[str, CredentialSpec]) -> Any:
    """Resolve unresolved `credential` references on a pre-constructed `Endpoint`."""
    needs_single = endpoint.credential is not None and endpoint.api_key_env is None
    needs_keys = bool(
        endpoint.keys
        and any(k.credential is not None and k.api_key_env is None for k in endpoint.keys)
    )
    if not needs_single and not needs_keys:
        return endpoint

    data = endpoint.model_dump()
    if endpoint.keys:
        data["keys"] = [
            (
                {
                    k: v
                    for k, v in key.model_dump().items()
                    if k in key.model_fields_set or k == "credential"
                }
                if key.credential is not None and key.api_key_env is None
                else key.model_dump()
            )
            for key in endpoint.keys
        ]
    resolved_spec, cred_provider = resolve_endpoint_spec(endpoint.name, data, credentials)
    rebuilt = type(endpoint).model_validate(resolved_spec, context={"resolved_credentials": True})
    if cred_provider is not None:
        rebuilt._credential_provider = cred_provider
    return rebuilt


def _check_tags_namespaces(where: str, tags: Iterable[str], known: frozenset[str]) -> None:
    for tag in tags:
        parts = split_tag(tag)
        if parts is None:
            continue
        if parts[0] not in known or not parts[1]:
            raise ValueError(
                f"{where} tag {tag!r}: unknown tag namespace {parts[0]!r} "
                f"(known: {', '.join(sorted(known))}). Declare it under `tag_namespaces:` "
                "if it is intended."
            )


def check_credential_namespaces(
    credentials: dict[str, CredentialSpec],
    endpoints: dict[str, Any],
    known: frozenset[str],
) -> None:
    """Validate governance tag namespaces (and `jur:`) on credentials and key tags."""
    for cred in credentials.values():
        parse_jur(f"credential:{cred.id}", list(cred.tags))
        _check_tags_namespaces(f"credential {cred.id!r}", cred.tags, known)
    for ep in endpoints.values():
        for key in ep.keys or ():
            if key.tags:
                parse_jur(f"{ep.name}#{key.name}", list(key.tags))
                _check_tags_namespaces(f"endpoint {ep.name!r} key {key.name!r}", key.tags, known)
