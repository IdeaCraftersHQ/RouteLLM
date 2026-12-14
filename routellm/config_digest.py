"""A short one-way digest of the config a server runs, safe to expose.

`/health` and `/metrics` show it so an operator can tell that a reload
took, or that workers and replicas run the same config. It covers the
merged config, the files the config names that a reload reads again,
and the command-line settings that shape routing; it never covers a
secret. Secrets are masked before anything is hashed (`scrubbed`):

- the value of a key that names one, at any depth. A key is normalised
  first (`X-Api-Key`, `apiKey` → `x_api_key`, `api_key`); it names a
  secret when it ends in `api_key(s)`, `access_key`, `auth_key`,
  `private_key` or `secret_key`; when one of its words is `secret(s)`,
  `password(s)`, `passwd`, `pwd`, `pass`, `passphrase`, `token`,
  `apikey(s)`, `credential(s)`, `authorization`, `bearer`, `cookie` or
  `dsn`; or when it is, as a whole, `auth`, `keys` or `tokens` (as a
  word they are too common: `author`, `max_tokens`). A key ending
  `_env`, `_file` or `_path` names where a secret is, not the secret,
  and is kept;
- every value under a key ending `headers`, whatever its shape (a map,
  a list of `{name, value}`, a list of `Name: value` strings);
- inside any string: the whole userinfo of a URL, wherever the URL
  stands (`https://TOKEN@host`, `redis://:pw@host`); in a string that is
  a URL, the value of a query or fragment parameter that names a secret
  (`key`, `sig`, `signature`, `code` and the names above); a
  `NAME=value` pair whose name names a secret (`password=` in a DSN,
  `OPENAI_API_KEY=` in an environment line); the value of a
  `--password`-like flag, after `=` or a space; a `Bearer`/`Basic`
  credential;
- in a list: the item after a `--password`-like flag or `-p`, or after
  its `=`;
- any string in which the credential finder (`routellm.secret_scan`),
  with the operator's own `redact.secrets` matchers, sees a secret.

The hash is SHA-256 over canonical JSON, cut to `DIGEST_LENGTH` hex
characters. It is unkeyed, so every process serving the same config
agrees; a key would itself be a secret every process must share.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

#: Hex characters of the digest: 64 bits, plenty to tell configs apart.
DIGEST_LENGTH = 16

#: What a secret is replaced with before hashing.
MASK = "<secret>"

_SUFFIXES = ("api_key", "api_keys", "access_key", "auth_key", "private_key", "secret_key")
_WORDS = frozenset(
    {
        "secret",
        "secrets",
        "password",
        "passwords",
        "passwd",
        "pwd",
        "pass",
        "passphrase",
        "token",
        "apikey",
        "apikeys",
        "credential",
        "credentials",
        "authorization",
        "bearer",
        "cookie",
        "dsn",
    }
)
#: Names that are a secret only on their own: as a word they are common.
_WHOLE_NAMES = frozenset({"auth", "keys", "tokens"})
_REFERENCES = ("_env", "_file", "_path")
#: Query parameters that carry a secret under a short name.
_QUERY_WORDS = frozenset({"key", "sig", "signature", "code"})
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_VALUE = r"(\"[^\"]*\"|'[^']*'|[^\s;&,'\"]+)"
#: `NAME=value`, a name of letters, digits, `_` and `.`, not part of a flag.
_ASSIGNMENT = re.compile(rf"(?<![\w-])([A-Za-z_][\w.]*)(\s*=\s*){_VALUE}")
#: `--name value` or `--name=value` inside a string.
_STRING_FLAG = re.compile(rf"(?<!\S)(--[A-Za-z][\w-]*)(=|\s+){_VALUE}")
_CREDENTIAL = re.compile(r"(?i)\b(bearer|basic)(\s+)([A-Za-z0-9._~+/=-]+)")
#: A URL's userinfo, wherever the URL stands in a string.
_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@?#]*)@")
_SHORT_SECRET_FLAGS = frozenset({"-p"})

#: Files a reload reads again, by the key that names them: parsed and
#: masked like the config...
STRUCTURED_FILES = ("policy", "quality_from", "auth.oidc.jwks_file")
#: ...or counted by a hash of their bytes only.
RAW_FILES = ("auth.keys_file", "usage_estimator.tokenizer", "prompt_file")
#: Settings that say where or how many, not what is served.
_UNHASHED_FLAGS = frozenset({"host", "port", "workers", "verbose", "config", "no_user_config"})


def _normal(key: Any) -> str:
    return _CAMEL.sub("_", str(key)).replace("-", "_").lower()


def is_secret_name(key: Any) -> bool:
    """Whether a key, a query parameter or a flag name names a secret value."""
    name = _normal(key).strip("_")
    if not name or name.endswith(_REFERENCES):
        return False
    if name in _WHOLE_NAMES:
        return True
    if any(name == s or name.endswith("_" + s) for s in _SUFFIXES):
        return True
    return any(word in _WORDS for word in name.split("_"))


def _masked_params(text: str) -> str:
    pairs = parse_qsl(text, keep_blank_values=True)
    masked = [(k, MASK if is_secret_name(k) or _normal(k) in _QUERY_WORDS else v) for k, v in pairs]
    return urlencode(masked, safe="<>")


def _masked_url(text: str) -> str:
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    if not parts.scheme or not parts.netloc:
        return text
    query = _masked_params(parts.query) if parts.query else parts.query
    fragment = parts.fragment
    if "=" in fragment:
        fragment = _masked_params(fragment)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, fragment))


def _named(match: re.Match) -> str:
    name = match[1].lstrip("-")
    return f"{match[1]}{match[2]}{MASK}" if is_secret_name(name) else match[0]


def _masked_string(text: str, scanner: Any) -> str:
    if "://" in text:
        text = _USERINFO.sub(lambda m: f"{m[1]}{MASK}@", text)
        text = _masked_url(text)
    text = _STRING_FLAG.sub(_named, text)
    text = _ASSIGNMENT.sub(_named, text)
    text = _CREDENTIAL.sub(lambda m: f"{m[1]}{m[2]}{MASK}", text)
    if scanner.first(text) is not None:
        return MASK
    return text


def _masked_list(items: list, scanner: Any) -> list:
    out: list = []
    hide_next = False
    for item in items:
        if hide_next:
            out.append(MASK)
            hide_next = False
            continue
        if isinstance(item, str) and item.startswith("-"):
            name, eq, _value = item.lstrip("-").partition("=")
            if is_secret_name(name) or item in _SHORT_SECRET_FLAGS:
                if eq:
                    out.append(item[: len(item) - len(_value)] + MASK)
                else:
                    out.append(item)
                    hide_next = True
                continue
        out.append(scrubbed(item, scanner))
    return out


def _all_masked(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _all_masked(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_all_masked(v) for v in value]
    return MASK


def scrubbed(value: Any, scanner: Any) -> Any:
    """`value` with every secret replaced by `MASK` (see the module docstring); keys as strings."""
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            name = _normal(k)
            if is_secret_name(k):
                out[str(k)] = MASK
            elif name.endswith("headers"):
                out[str(k)] = _all_masked(v)
            else:
                out[str(k)] = scrubbed(v, scanner)
        return out
    if isinstance(value, list | tuple):
        return _masked_list(list(value), scanner)
    if isinstance(value, str):
        return _masked_string(value, scanner)
    return value


def scanner_for(config: Mapping[str, Any]) -> Any:
    """The credential finder with the config's `redact.secrets`; built-ins if that is invalid."""
    from routellm.secret_scan import build_scanner

    redact = config.get("redact") if isinstance(config, Mapping) else None
    raw = redact.get("secrets") if isinstance(redact, Mapping) else None
    try:
        return build_scanner(raw, "redact.secrets")
    except ValueError:
        return build_scanner(None)


def _kind(key: str) -> str | None:
    for kind, keys in (("structured", STRUCTURED_FILES), ("raw", RAW_FILES)):
        if any(key == k or key.endswith("." + k) for k in keys):
            return kind
    return None


def file_entries(files: Iterable[tuple[str, Path]], scanner: Any) -> list:
    """What each counted file adds to the digest, sorted; files of other keys are left out.

    A structured file is parsed (YAML, so JSON too) and masked; one
    that does not parse, and every raw file, adds the SHA-256 of its
    bytes. A file that cannot be read, or is not a regular file (never
    read), adds a marker.
    """
    import yaml

    entries = []
    for key, path in files:
        kind = _kind(key)
        if kind is None:
            continue
        try:
            # Only a regular file is read: a FIFO or a device would give
            # up, or wait for, what the server itself reads.
            if not stat.S_ISREG(os.stat(path).st_mode):
                entries.append([key, "<not a regular file>"])
                continue
            data = Path(path).read_bytes()
        except OSError:
            entries.append([key, "<unreadable>"])
            continue
        entry: Any = "sha256:" + hashlib.sha256(data).hexdigest()
        if kind == "structured":
            try:
                entry = scrubbed(yaml.safe_load(data), scanner)
            except yaml.YAMLError:
                pass
        entries.append([key, entry])
    return sorted(entries, key=lambda e: (e[0], json.dumps(e[1], sort_keys=True, default=str)))


def config_digest(
    config: Mapping[str, Any],
    files: Iterable[tuple[str, Path]] = (),
    flags: Mapping[str, Any] | None = None,
) -> str:
    """The digest of `config`, the counted `files` it names and the routing `flags`."""
    scanner = scanner_for(config)
    shown_flags = None
    if flags is not None:
        kept = {k: v for k, v in flags.items() if k not in _UNHASHED_FLAGS}
        shown_flags = scrubbed(kept, scanner)
    payload = {
        "config": scrubbed(config, scanner),
        "files": file_entries(files, scanner),
        "flags": shown_flags,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:DIGEST_LENGTH]
