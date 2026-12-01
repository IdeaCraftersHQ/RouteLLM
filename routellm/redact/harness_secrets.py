"""Credential fixtures built at load time, never stored.

A corpus line may carry `template` instead of `text` and `spans`:
`{"id": "secret-01", "lang": "en", "template": "key {{secret:github_token}}"}`.
Each `{{secret:<kind>}}` becomes a value of that format whose body is
drawn from a generator seeded by the line's id, and is labelled as a
`secret` span. So the corpus holds no string a secret scanner would take
for a live credential, and every run measures the same values.
"""

import base64
import json
import random
import re
import string
from collections.abc import Callable

from routellm.secret_scan import CATEGORY

__all__ = ["KINDS", "expand"]

_ALNUM = string.ascii_letters + string.digits
_UPPER = string.ascii_uppercase + string.digits
_B64 = _ALNUM + "+/"
_URLSAFE = _ALNUM + "-_"
_HEX = "0123456789abcdef"
_SLOT = re.compile(r"\{\{secret:([a-z_]+)\}\}")
_WORDS = (
    "amber anchor bamboo canyon cedar comet coral delta ember falcon garnet harbor island "
    "jasper kettle lantern maple meadow nectar orbit pebble quartz raven saffron timber "
    "tundra velvet walnut willow zephyr"
).split()


def _draw(rng: random.Random, alphabet: str, n: int) -> str:
    # At least one digit and one letter, as real keys of these formats have.
    while True:
        value = "".join(rng.choice(alphabet) for _ in range(n))
        if any(c.isdigit() for c in value) and any(c.isalpha() for c in value):
            return value


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _jwt(rng: random.Random) -> str:
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    claims = {
        "sub": str(rng.randrange(10**6, 10**7)),
        "iat": rng.randrange(1_600_000_000, 1_800_000_000),
    }
    payload = _b64url(json.dumps(claims).encode())
    return f"{header}.{payload}.{_draw(rng, _URLSAFE, 43)}"


def _pem(rng: random.Random, label: str, headers: tuple[str, ...] = ()) -> str:
    body = "\n".join(_draw(rng, _B64, 64) for _ in range(6))
    head = "".join(f"{h}\n" for h in headers) + ("\n" if headers else "")
    return f"-----BEGIN {label}-----\n{head}{body}\n-----END {label}-----"


def _encrypted_pem(rng: random.Random) -> str:
    iv = "".join(rng.choice("0123456789ABCDEF") for _ in range(32))
    headers = ("Proc-Type: 4,ENCRYPTED", f"DEK-Info: AES-128-CBC,{iv}")
    return _pem(rng, "RSA PRIVATE KEY", headers)


#: Format name -> generator. The names follow the built-in matchers.
KINDS: dict[str, Callable[[random.Random], str]] = {
    "private_key": lambda r: _pem(r, "RSA PRIVATE KEY"),
    "openssh_private_key": lambda r: _pem(r, "OPENSSH PRIVATE KEY"),
    "encrypted_private_key": _encrypted_pem,
    # Cut off before its END line, as a pasted block often is.
    "truncated_encrypted_private_key": lambda r: _encrypted_pem(r).split("\n-----END")[0],
    "aws_access_key_id": lambda r: "AKIA" + _draw(r, _UPPER, 16),
    "aws_secret_access_key": lambda r: _draw(r, _B64, 40),
    "github_token": lambda r: "ghp_" + _draw(r, _ALNUM, 36),
    "github_fine_grained_token": lambda r: (
        "github_pat_" + _draw(r, _ALNUM, 22) + "_" + _draw(r, _ALNUM, 59)
    ),
    "gitlab_token": lambda r: "glpat-" + _draw(r, _URLSAFE, 20),
    "slack_token": lambda r: (
        f"xoxb-{r.randrange(10**11, 10**12)}-{r.randrange(10**12, 10**13)}-" + _draw(r, _ALNUM, 24)
    ),
    "slack_webhook": lambda r: (
        "https://hooks.slack.com/services/T"
        + _draw(r, _UPPER, 10)
        + "/B"
        + _draw(r, _UPPER, 10)
        + "/"
        + _draw(r, _ALNUM, 24)
    ),
    "stripe_key": lambda r: "sk_" + "live_" + _draw(r, _ALNUM, 32),
    "anthropic_key": lambda r: "sk-ant-api03-" + _draw(r, _URLSAFE, 93) + "AA",
    "openai_key": lambda r: "sk-proj-" + _draw(r, _URLSAFE, 120),
    "openai_legacy_key": lambda r: (
        "sk-" + _draw(r, _ALNUM, 20) + "T3Blbk" + "FJ" + _draw(r, _ALNUM, 20)
    ),
    "google_api_key": lambda r: "AIza" + _draw(r, _URLSAFE, 35),
    "sendgrid_key": lambda r: "SG." + _draw(r, _URLSAFE, 22) + "." + _draw(r, _URLSAFE, 43),
    "npm_token": lambda r: "npm_" + _draw(r, _ALNUM, 36),
    "pypi_token": lambda r: "pypi-AgEIcHlwaS5vcmc" + _draw(r, _URLSAFE, 70),
    "jwt": _jwt,
    "bearer_token": lambda r: _draw(r, _URLSAFE + ".~", 48),
    "connection_string_password": lambda r: _draw(r, _ALNUM, 18),
    "generic_assignment": lambda r: _draw(r, _ALNUM, 32),
    # The shortest value the rule takes, and a long URL-safe one.
    "generic_assignment_short": lambda r: _draw(r, _ALNUM, 20),
    "generic_assignment_long": lambda r: _draw(r, _URLSAFE, 64),
    "hex_assignment": lambda r: _draw(r, _HEX, 40),
    # Four dictionary words and a number: a passphrase, shaped like a name.
    "passphrase": lambda r: (
        "-".join(r.choice(_WORDS) for _ in range(4)) + f"-{r.randrange(10, 100)}"
    ),
    # A random UUID, as Vault issues an AppRole `secret_id`.
    "uuid_assignment": lambda r: "-".join(_draw(r, _HEX, n) for n in (8, 4, 4, 4, 12)),
}


def expand(raw: dict) -> dict:
    """A `template` line as a `text` + `spans` line; other lines unchanged.

    Raises
    ------
    ValueError
        On an unknown kind.
    """
    if "template" not in raw:
        return raw
    rng = random.Random(raw["id"])
    template, text, spans, at = raw["template"], [], [], 0
    for m in _SLOT.finditer(template):
        make = KINDS.get(m.group(1))
        if make is None:
            raise ValueError(f"{raw['id']}: unknown secret kind {m.group(1)!r}")
        text.append(template[at : m.start()])
        start = sum(len(t) for t in text)
        value = make(rng)
        text.append(value)
        spans.append(
            {"start": start, "end": start + len(value), "category": CATEGORY, "text": value}
        )
        at = m.end()
    text.append(template[at:])
    rest = {k: v for k, v in raw.items() if k != "template"}
    return {**rest, "text": "".join(text), "spans": spans + list(raw.get("spans", []))}
