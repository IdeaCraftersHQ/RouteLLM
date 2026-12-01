"""Credential finder: API keys, tokens, private-key blocks, passwords in URLs.

Pure Python, standard library only. Used by the decision step (the
`secrets` recognizer type raises a request's class) and by the redact
analyzer (category `secret`, replaced by `[[SECRET_n]]`). Both read the
same config shape:

    disable: [generic_assignment]        # built-in matchers to turn off, by name
    matchers:                            # your own, next to the built-ins
      - name: acme_token
        pattern: '(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])'
        group: 1                         # the capture that is the secret (default 0)
        min_entropy: 3.0                 # Shannon bits per character of that capture
        context: [acme]                  # one must occur within 80 characters before
        case_sensitive: true             # default true

A hit is reported as the matcher's name and the span's offsets; the
matched value is never put in a message, a log line or a result field.

Backtracking guard. Every pattern, built-in or configured, must pass
`check_pattern`: no unbounded quantifier (`*`, `+`, `{n,}`), no
quantifier bound above 8192, no quantified group that holds another
quantifier or an alternation, no backreference. That rules out the
nested and ambiguous repetition behind catastrophic backtracking, so a
scan costs at most a bounded amount of work per character.
"""

import bisect
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

try:  # Python 3.11+: the parser behind `re`, for the pattern check only.
    from re import _constants as _sre_c
    from re import _parser as _sre_p
except ImportError:  # pragma: no cover
    import sre_constants as _sre_c
    import sre_parse as _sre_p

__all__ = [
    "BUILTIN_NAMES",
    "CATEGORY",
    "Matcher",
    "SecretHit",
    "SecretScanner",
    "build_scanner",
    "check_pattern",
    "shannon_entropy",
]

#: Span category in the redact analyzer; placeholder `[[SECRET_n]]`.
CATEGORY = "secret"
MAX_REPEAT = 8192
CONTEXT_WINDOW = 80
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_MATCHER_KEYS = {"name", "pattern", "group", "min_entropy", "context", "case_sensitive"}
_SCANNER_KEYS = {"disable", "matchers"}
# A captured value that is a placeholder, a variable or a mask is not a secret.
_PLACEHOLDER = re.compile(
    r"^(?:<[^>]{0,64}>|\$\{?[A-Za-z_][A-Za-z0-9_]{0,64}\}?|\{\{[^}]{0,64}\}\}|%\([a-z_]{0,32}\)s"
    r"|[*xX.#]{3,}|(?i:password|passwd|secret|changeme|example|redacted|placeholder|none|null))$"
)


def shannon_entropy(value: str) -> float:
    """Shannon entropy of `value` in bits per character (0 for an empty string)."""
    if not value:
        return 0.0
    n = len(value)
    return -sum(c / n * math.log2(c / n) for c in Counter(value).values())


# -- the backtracking guard -------------------------------------------------

_REPEATS = {_sre_c.MAX_REPEAT, _sre_c.MIN_REPEAT, getattr(_sre_c, "POSSESSIVE_REPEAT", None)}


def _walk(items, inside_repeat: bool) -> str | None:
    for op, arg in items:
        if op in _REPEATS:
            _low, high, body = arg
            if high == _sre_c.MAXREPEAT:
                return "unbounded quantifier (*, + or {n,}); give a maximum such as {1,256}"
            if high > MAX_REPEAT:
                return f"quantifier bound {high} is above {MAX_REPEAT}"
            if inside_repeat and high > 1:
                return "nested quantifier: a repeated group holds another quantifier"
            why = _walk(body, inside_repeat or high > 1)
            if why:
                return why
        elif op is _sre_c.BRANCH:
            if inside_repeat:
                return "alternation inside a repeated group"
            for branch in arg[1]:
                why = _walk(branch, inside_repeat)
                if why:
                    return why
        elif op is _sre_c.SUBPATTERN:
            why = _walk(arg[-1], inside_repeat)
            if why:
                return why
        elif op in (_sre_c.ASSERT, _sre_c.ASSERT_NOT):
            why = _walk(arg[1], inside_repeat)
            if why:
                return why
        elif op is getattr(_sre_c, "ATOMIC_GROUP", None):
            why = _walk(arg, inside_repeat)
            if why:
                return why
        elif op in (_sre_c.GROUPREF, _sre_c.GROUPREF_EXISTS):
            return "backreference"
    return None


def check_pattern(pattern: str, flags: int = 0) -> str | None:
    """Why `pattern` fails the backtracking guard, or None when it passes."""
    return _walk(_sre_p.parse(pattern, flags), False)


# -- matchers ----------------------------------------------------------------


@dataclass(frozen=True)
class SecretHit:
    """One finding: the matcher's name and the secret's offsets (end exclusive)."""

    name: str
    start: int
    end: int


@dataclass(frozen=True)
class Matcher:
    """A named pattern plus the qualifiers that make it precise.

    Raises `ValueError` naming the matcher on a bad regex, a capture
    group the pattern lacks, a pattern that matches the empty string or
    fails the backtracking guard.
    """

    name: str
    pattern: str
    group: int = 0
    min_entropy: float = 0.0
    context: tuple[str, ...] = ()
    case_sensitive: bool = True
    #: Built-in PEM header: the span runs on to the matching END line.
    block: bool = False
    #: Built-in only: `skip(match, value)` true drops the hit.
    skip: Callable[[re.Match, str], bool] | None = None
    _rx: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        flags = 0 if self.case_sensitive else re.IGNORECASE
        try:
            rx = re.compile(self.pattern, flags)
        except re.error as exc:
            raise ValueError(
                f"secret matcher {self.name!r}: bad regular expression: {exc}"
            ) from None
        why = check_pattern(self.pattern, flags)
        if why:
            raise ValueError(f"secret matcher {self.name!r}: pattern rejected: {why}")
        if rx.fullmatch(""):
            raise ValueError(f"secret matcher {self.name!r}: pattern matches the empty string")
        if not 0 <= self.group <= rx.groups:
            raise ValueError(
                f"secret matcher {self.name!r}: group {self.group} but the pattern has "
                f"{rx.groups} capture group(s)"
            )
        object.__setattr__(self, "_rx", rx)
        object.__setattr__(self, "context", tuple(c.lower() for c in self.context))

    def signature(self) -> tuple:
        """What decides what this matcher finds; equal signatures find the same."""
        return (self.pattern, self.group, self.min_entropy, self.context, self.case_sensitive)

    def find(self, text: str, lowered: str) -> list[SecretHit]:
        out = []
        ends = None
        for m in self._rx.finditer(text):
            start, end = m.span(self.group)
            if start < 0 or end <= start:
                continue
            value = text[start:end]
            if _PLACEHOLDER.match(value):
                continue
            if self.min_entropy and shannon_entropy(value) < self.min_entropy:
                continue
            if self.skip is not None and self.skip(m, value):
                continue
            if self.context:
                before = lowered[max(0, m.start() - CONTEXT_WINDOW) : m.end()]
                if not any(c in before for c in self.context):
                    continue
            if self.block:
                if ends is None:
                    ends = [(e.start(), e.end(), e.group("label")) for e in _PEM_END.finditer(text)]
                end = _block_end(text, m, ends)
            out.append(SecretHit(self.name, start, end))
        return out


_BLOCK_LIMIT = 16384
_PEM_LABEL = r"(?P<label>(?:[A-Z0-9]{1,16} ){0,1}PRIVATE KEY(?: BLOCK){0,1})"
_PEM_END = re.compile(rf"-----END {_PEM_LABEL}-----")
# Up to four `Name: value` header lines after the BEGIN line: `Proc-Type`
# and `DEK-Info` of an encrypted key, `Version` or `Comment` of an OpenPGP
# one. Their values may hold `-`, `.` or `(`, which the body does not.
_PEM_HEADER = r"(?:[A-Za-z][A-Za-z0-9-]{0,63}:[^\r\n]{0,256}\s{0,8})?"
_BLOCK_HEADERS = re.compile(r"\s{0,8}" + _PEM_HEADER * 4)
# No `-` in the body: a truncated block stops at the next `-----` line.
_BODY_CHUNK = 8192
_BLOCK_BODY = re.compile(rf"[A-Za-z0-9+/=:,\s]{{0,{_BODY_CHUNK}}}")


def _block_end(text: str, header: re.Match, ends: list[tuple[int, int, str]]) -> int:
    """End of a PEM block: past its END line, else past its headers and base64 body."""
    label, limit = header.group("label"), header.end() + _BLOCK_LIMIT
    for start, end, end_label in ends[bisect.bisect_left(ends, (header.end(), 0, "")) :]:
        if start > limit:
            break
        if end_label == label:
            return end
    # The guard caps a quantifier at 8192, so a long body is read in chunks.
    at = _BLOCK_HEADERS.match(text, header.end()).end()
    while at < limit:
        end = _BLOCK_BODY.match(text, at, limit).end()
        if end - at < _BODY_CHUNK:
            return end
        at = end
    return at


# Token-shaped values start and end at a boundary: a scan then tries a
# position only where a token can begin, which keeps it linear.
_L = r"(?<![A-Za-z0-9_-])"
_R = r"(?![A-Za-z0-9_-])"
# `token` as the start of a longer word (`tokenizer`, `tokens_per_minute`)
# names something else: the next letter must not continue it in its case.
_TOKEN = r"token(?-i:(?<=n)(?![a-z])|(?<=N)(?![A-Z]))"
_SECRET_WORDS = (
    rf"(?:secret|passw(?:or)?d|passwd|pwd|{_TOKEN}|api_?key|apikey|api-key|access_?key"
    r"|auth_?key|private_?key|credentials?)"
)
_VALUE = r"[A-Za-z0-9+/_.~=-]"
# A file path (a `/`, then a file extension at the end) names where a
# secret is kept, not the secret.
_NOT_PATH = (
    rf"(?![A-Za-z0-9+_.~=-]{{0,511}}/{_VALUE}{{0,510}}\.[A-Za-z][A-Za-z0-9]{{0,7}}(?!{_VALUE}))"
)
# So does a bare file name: an extension of letters only at the end (a
# trailing full stop is prose), so `<value>.v2` is still a secret.
_NOT_FILE = rf"(?!{_VALUE}{{0,510}}\.[A-Za-z]{{1,8}}\.{{0,1}}(?!{_VALUE}))"
# An identifier: words, each of one case and optionally ending in digits,
# joined by `-`, `_`, `.` or `/` (`tls-wildcard-example-com-2024`,
# `projects/123456789012/secrets/db-password/versions/7`).
_SEGMENT = re.compile(
    r"[a-z]{1,64}[0-9]{0,8}|[A-Z]{1,64}[0-9]{0,8}|[A-Z][a-z]{1,63}[0-9]{0,8}|[0-9]{1,16}"
)
_SEPARATOR = re.compile(r"[-_./]")
_ENDS_IN_SECRET_WORD = re.compile(rf"{_SECRET_WORDS}$", re.IGNORECASE)


def _is_identifier(value: str) -> bool:
    parts = _SEPARATOR.split(value.rstrip("."))
    return len(parts) > 1 and all(_SEGMENT.fullmatch(p) for p in parts)


def _names_a_secret(match: re.Match, value: str) -> bool:
    """An identifier under a name that goes on past its secret word.

    `secret_name`, `secretRef`, `api_key_env`, `password_policy` name,
    point to or describe a secret; an identifier assigned to them is a
    reference. Under `password` or `DB_PASSWORD` the same shape is a
    passphrase (`maple-orbit-cedar-delta-42`) and stays a secret.
    """
    tail = match.group("tail")
    return bool(tail) and not _ENDS_IN_SECRET_WORD.search(tail) and _is_identifier(value)


#: The built-in matchers, in the order they run.
BUILTINS: tuple[Matcher, ...] = (
    Matcher(
        "private_key",
        rf"-----BEGIN {_PEM_LABEL}-----",
        block=True,
    ),
    Matcher("aws_access_key_id", r"(?<![A-Z0-9])(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?![A-Z0-9])"),
    Matcher(
        "aws_secret_access_key",
        r"(?<![A-Za-z0-9/+=])([A-Za-z0-9/+]{40})(?![A-Za-z0-9/+=])",
        group=1,
        min_entropy=4.0,
        context=("aws_secret", "secret_access_key", "secretaccesskey", "aws secret"),
    ),
    Matcher("github_token", rf"{_L}gh[pousr]_[A-Za-z0-9]{{36,251}}{_R}"),
    Matcher("github_fine_grained_token", rf"{_L}github_pat_[A-Za-z0-9_]{{60,251}}{_R}"),
    Matcher("gitlab_token", rf"{_L}gl(?:pat|dt|ptt|rt|oas)-[A-Za-z0-9_-]{{20,64}}{_R}"),
    Matcher("slack_token", rf"{_L}xox[abposr]-[A-Za-z0-9-]{{10,250}}{_R}"),
    Matcher(
        "slack_webhook",
        r"https://hooks\.slack\.com/services/T[A-Z0-9]{8,12}/B[A-Z0-9]{8,12}/[A-Za-z0-9]{24}",
    ),
    Matcher("stripe_key", rf"{_L}(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{{24,247}}{_R}"),
    Matcher("anthropic_key", rf"{_L}sk-ant-[a-z]{{3,8}}[0-9]{{2}}-[A-Za-z0-9_-]{{80,200}}{_R}"),
    Matcher("openai_key", rf"{_L}sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{{40,250}}{_R}"),
    Matcher("openai_legacy_key", rf"{_L}sk-[A-Za-z0-9]{{20}}T3BlbkFJ[A-Za-z0-9]{{20}}{_R}"),
    Matcher("google_api_key", rf"{_L}AIza[0-9A-Za-z_-]{{35}}{_R}"),
    Matcher("sendgrid_key", rf"{_L}SG\.[A-Za-z0-9_-]{{22}}\.[A-Za-z0-9_-]{{43}}{_R}"),
    Matcher("npm_token", rf"{_L}npm_[A-Za-z0-9]{{36}}{_R}"),
    Matcher("pypi_token", rf"{_L}pypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{{50,250}}{_R}"),
    Matcher(
        "jwt",
        rf"{_L}eyJ[A-Za-z0-9_-]{{8,2048}}\.eyJ[A-Za-z0-9_-]{{8,8192}}\.[A-Za-z0-9_-]{{16,1024}}{_R}",
    ),
    Matcher(
        "bearer_token",
        r"(?<![A-Za-z])[Bb]earer[ \t]{1,4}([A-Za-z0-9._~+/-]{20,2048}={0,2})(?![A-Za-z0-9._~+/=-])",
        group=1,
        min_entropy=3.0,
    ),
    Matcher(
        "connection_string_password",
        r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]{1,30}://[^\s:/@]{1,128}:([^\s:/@]{1,128})@[^\s/@]",
        group=1,
    ),
    Matcher(
        "generic_assignment",
        # `(?<!:)`: the secret word as a field of an ARN or URN
        # (`...:secret:prod/db-AbCd12`) is not a name being assigned.
        rf"(?<!:){_SECRET_WORDS}(?P<tail>[A-Za-z0-9_.-]{{0,40}})[\"']{{0,1}}[ \t]{{0,4}}"
        rf"(?::=|=>|=|:)[ \t]{{0,4}}[\"'`]{{0,1}}(?={_VALUE}{{0,511}}[0-9]){_NOT_PATH}{_NOT_FILE}"
        rf"({_VALUE}{{20,512}})(?!{_VALUE})",
        group=2,
        min_entropy=3.5,
        case_sensitive=False,
        skip=_names_a_secret,
    ),
)
BUILTIN_NAMES: tuple[str, ...] = tuple(m.name for m in BUILTINS)


class SecretScanner:
    """The enabled matchers; `scan(text)` returns non-overlapping hits in text order."""

    def __init__(self, matchers: Iterable[Matcher]):
        self.matchers = tuple(matchers)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.matchers)

    def scan(self, text: str) -> list[SecretHit]:
        if not text:
            return []
        lowered = text.lower()
        hits = [h for m in self.matchers for h in m.find(text, lowered)]
        # Overlapping hits merge into one span, so no part of either is left
        # out; it keeps the name of the longest (a PEM block over a token in it).
        hits.sort(key=lambda h: (h.start, -(h.end - h.start)))
        merged: list[SecretHit] = []
        for h in hits:
            last = merged[-1] if merged else None
            if last is None or h.start >= last.end:
                merged.append(h)
            elif h.end > last.end:
                name = h.name if h.end - h.start > last.end - last.start else last.name
                merged[-1] = SecretHit(name, last.start, h.end)
        return merged

    def first(self, text: str) -> SecretHit | None:
        hits = self.scan(text)
        return hits[0] if hits else None


def _custom(raw: Any, where: str) -> Matcher:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: each matcher is a mapping with name and pattern")
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"{where}: matcher name {name!r} must match {_NAME.pattern}")
    unknown = sorted(set(raw) - _MATCHER_KEYS)
    if unknown:
        raise ValueError(f"{where}: matcher {name!r}: unknown key(s) {', '.join(unknown)}")
    pattern = raw.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"{where}: matcher {name!r}: `pattern` must be a non-empty string")
    group = raw.get("group", 0)
    if isinstance(group, bool) or not isinstance(group, int) or group < 0:
        raise ValueError(f"{where}: matcher {name!r}: `group` must be a non-negative integer")
    entropy = raw.get("min_entropy", 0.0)
    if isinstance(entropy, bool) or not isinstance(entropy, int | float) or not 0 <= entropy <= 8:
        raise ValueError(f"{where}: matcher {name!r}: `min_entropy` must be a number in 0..8")
    context = raw.get("context", [])
    if not isinstance(context, list) or any(not isinstance(c, str) or not c for c in context):
        raise ValueError(
            f"{where}: matcher {name!r}: `context` must be a list of non-empty strings"
        )
    case = raw.get("case_sensitive", True)
    if not isinstance(case, bool):
        raise ValueError(f"{where}: matcher {name!r}: `case_sensitive` must be true or false")
    try:
        return Matcher(name, pattern, group, float(entropy), tuple(context), case)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def build_scanner(raw: Mapping[str, Any] | None, where: str = "secrets") -> SecretScanner:
    """The scanner a config mapping (`disable`, `matchers`) describes.

    Every built-in is on unless named in `disable`. Raises `ValueError`
    on an unknown key, an unknown built-in name, a custom matcher name
    that repeats a built-in or another custom one, or a bad matcher.
    """
    raw = {} if raw is None else raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: must be a mapping with `disable` and `matchers`")
    unknown = sorted(set(raw) - _SCANNER_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(unknown)}")
    disable = raw.get("disable") or []
    if not isinstance(disable, list) or any(not isinstance(n, str) for n in disable):
        raise ValueError(f"{where}.disable: must be a list of built-in matcher names")
    for name in disable:
        if name not in BUILTIN_NAMES:
            raise ValueError(
                f"{where}.disable: {name!r} is not a built-in matcher "
                f"(built in: {', '.join(BUILTIN_NAMES)})"
            )
    customs = raw.get("matchers") or []
    if not isinstance(customs, list):
        raise ValueError(f"{where}.matchers: must be a list")
    matchers = [m for m in BUILTINS if m.name not in disable]
    seen = set(BUILTIN_NAMES)
    for entry in customs:
        matcher = _custom(entry, f"{where}.matchers")
        if matcher.name in seen:
            kind = "built-in" if matcher.name in BUILTIN_NAMES else "matcher"
            raise ValueError(
                f"{where}.matchers: {matcher.name!r} repeats a {kind} name; "
                "pick another name (disable a built-in by listing it under `disable`)"
            )
        seen.add(matcher.name)
        matchers.append(matcher)
    return SecretScanner(matchers)
