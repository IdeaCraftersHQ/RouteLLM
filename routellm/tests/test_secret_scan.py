"""The credential finder: built-in formats, custom matchers, config checks, scan cost.

Positive values are generated here from a prefix and a random body
(`harness_secrets.KINDS`); no credential-shaped string is stored.
"""

import random
import sys
import time

import pytest

from routellm.redact.harness_secrets import KINDS
from routellm.secret_scan import (
    _BLOCK_BODY,
    _BLOCK_HEADERS,
    _ENDS_IN_SECRET_WORD,
    _SEGMENT,
    _SEPARATOR,
    BUILTIN_NAMES,
    BUILTINS,
    Matcher,
    build_scanner,
    check_pattern,
    shannon_entropy,
)

#: Generator kind -> (text around it, matcher that must report it).
CASES = {
    "private_key": ("key:\n{}\nend", "private_key"),
    "openssh_private_key": ("{}", "private_key"),
    "aws_access_key_id": ("id {} here", "aws_access_key_id"),
    "aws_secret_access_key": ("AWS_SECRET_ACCESS_KEY {}", "aws_secret_access_key"),
    "github_token": ("token {}.", "github_token"),
    "github_fine_grained_token": ("{}", "github_fine_grained_token"),
    "gitlab_token": ("{}", "gitlab_token"),
    "slack_token": ("({})", "slack_token"),
    "slack_webhook": ("post to {} now", "slack_webhook"),
    "stripe_key": ("'{}'", "stripe_key"),
    "anthropic_key": ('"{}"', "anthropic_key"),
    "openai_key": ("{}", "openai_key"),
    "openai_legacy_key": ("OPENAI_API_KEY={}", "openai_legacy_key"),
    "google_api_key": ("key={}&q=1", "google_api_key"),
    "sendgrid_key": ("{}", "sendgrid_key"),
    "npm_token": ("{}", "npm_token"),
    "pypi_token": ("{}", "pypi_token"),
    "jwt": ("session {}", "jwt"),
    "bearer_token": ("Authorization: Bearer {}", "bearer_token"),
    "connection_string_password": ("redis://default:{}@cache:6379", "connection_string_password"),
    "generic_assignment": ("client_secret = '{}'", "generic_assignment"),
}


def value(kind, seed=0):
    return KINDS[kind](random.Random(f"{kind}-{seed}"))


@pytest.mark.parametrize("kind", sorted(CASES))
def test_each_builtin_finds_its_format_and_reports_the_secret_s_offsets(kind):
    around, name = CASES[kind]
    secret = value(kind)
    text = around.format(secret)
    hits = build_scanner(None).scan(text)
    assert [(h.name, text[h.start : h.end]) for h in hits] == [(name, secret)]


def test_every_builtin_has_a_case():
    assert {name for _, name in CASES.values()} == set(BUILTIN_NAMES)


@pytest.mark.parametrize(
    "text",
    [
        "request 3f2b8c4e-9a1d-4e5f-b6c7-8d9e0f1a2b3c",
        "commit 9fceb02d0ae598e95dc970b74767f19372d61af8",
        "sha256 2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae",
        "data:image/png;base64," + "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ" * 20,
        'api_key = os.environ["API_KEY"]',
        'headers = {"Authorization": f"Bearer {token}"}',
        "Authorization: Bearer <your-access-token-goes-here>",
        "postgres://app:${DB_PASSWORD}@db:5432/app",
        "postgres://app:<password>@db:5432/app",
        "mysql://root@localhost:3306/shop",
        "password: ********************",
        "-----BEGIN PUBLIC KEY-----\nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE\n-----END PUBLIC KEY-----",
        "AbstractSingletonProxyFactoryBeanConfigurationManager2024",
        "max_tokens = 4096",
        "token = self.tokenizer.encode(text)",
    ],
)
def test_realistic_negatives_are_not_secrets(text):
    assert build_scanner(None).scan(text) == []


def test_a_pem_block_is_one_span_from_begin_to_end_and_a_truncated_one_covers_its_body():
    block = value("private_key")
    hits = build_scanner(None).scan(f"a {block} b")
    assert len(hits) == 1 and hits[0].end - hits[0].start == len(block)
    truncated = block.split("-----END")[0]
    hit = build_scanner(None).scan(truncated)[0]
    assert truncated[hit.end :].strip() == ""


def _armored_pgp_key(seed=0):
    rng = random.Random(seed)
    body = "\n".join(KINDS["aws_secret_access_key"](rng) for _ in range(5))
    label = "PGP PRIVATE KEY BLOCK"
    head = "Version: GnuPG v2.0.22 (GNU/Linux)\nComment: exported 2024-05-01, do-not-share"
    return f"-----BEGIN {label}-----\n{head}\n\n{body}\n-----END {label}-----"


@pytest.mark.parametrize("make", [lambda: value("encrypted_private_key"), _armored_pgp_key])
def test_a_pem_block_with_header_lines_is_covered_whole_and_when_truncated(make):
    block = make()
    text = f"a {block} b"
    hits = build_scanner(None).scan(text)
    assert [(h.name, text[h.start : h.end]) for h in hits] == [("private_key", block)]
    # Cut before the END line: the span still runs over the header lines
    # (which hold `-`, `.`, `(`) and the whole base64 body.
    truncated = block.split("\n-----END")[0]
    hits = build_scanner(None).scan(f"{truncated}\n")
    assert [(h.start, h.name) for h in hits] == [(0, "private_key")]
    assert hits[0].end >= len(truncated)


def test_the_truncated_block_patterns_pass_the_backtracking_guard():
    for rx in (_BLOCK_HEADERS, _BLOCK_BODY):
        assert check_pattern(rx.pattern, rx.flags) is None, rx.pattern


def test_a_truncated_body_longer_than_one_chunk_is_covered_to_the_block_limit():
    head = "-----BEGIN RSA PRIVATE KEY-----\n"
    body = "\n".join(value("aws_secret_access_key", i) for i in range(400))  # about 16 KB
    assert len(body) > 16384
    hit = build_scanner(None).scan(head + body + "\n")[0]
    assert hit.end == len(head.rstrip()) + 16384  # the block limit, past the BEGIN line


@pytest.mark.parametrize(
    "text",
    [
        'tokenizer_path = "models/tokenizer-v3/tokenizer.model"',
        'tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"',
        "TOKENIZER_PATH=/opt/models/tok-v2/tokenizer.json",
        'tokens_per_minute: "90000/min-burst-12000"',
        "credentials_file: config/gcp/service-account-prod2.json",
        'secret_file = "/run/secrets/db_password_v2.txt"',
        "password_file: ~/.config/app/pass-2024.gpg",
        'api_key_path: "keys/prod-2024/openai.key"',
    ],
)
def test_generic_assignment_skips_file_paths_and_tokenizer_names(text):
    assert build_scanner(None).scan(text) == []


@pytest.mark.parametrize(
    "around, tail",
    [
        ("access_token = '{}'", ""),
        ("tokenValue: {}", ""),
        ("GITHUB_TOKEN={}", ""),
        ("auth_token_v2 = {}", ""),
        ("client_secret: {}/x9", "/x9"),  # a slash, but no file extension
        ("secret_key = {}.v2", ".v2"),  # an extension-like end, but no slash
    ],
)
def test_generic_assignment_still_finds_token_names_and_slashed_values(around, tail):
    secret = value("generic_assignment", 7)
    text = around.format(secret)
    found = [(h.name, text[h.start : h.end]) for h in build_scanner(None).scan(text)]
    assert found == [("generic_assignment", secret + tail)]


@pytest.mark.parametrize(
    "text",
    [
        "GOOGLE_APPLICATION_CREDENTIALS=acme-prod-2024-5f3a9c1b2d4e.json",
        "tls_private_key_file: server-01.example.com.key",
        "Then DB_PASSWORD_FILE=db_password_2024.txt.",  # a file name, then a full stop
        "  secret_id = aws_secretsmanager_secret.db_credentials_2024.id",
        "    - secretName: tls-wildcard-example-com-2024",
        'secret_name = "projects/123456789012/secrets/db-password/versions/7"',
        "API_KEY_ENV_NAME=AZURE_OPENAI_API_KEY_EASTUS2",
        "password_policy: min-length-12-mixed-case-2-digits",
        '"SecretId": "arn:aws:secretsmanager:us-east-1:123456789012:secret:prod/db-Ab12Cd34Ef56"',
    ],
)
def test_generic_assignment_skips_file_names_references_and_arn_fields(text):
    assert build_scanner(None).scan(text) == []


@pytest.mark.parametrize(
    "around, kind",
    [
        ("password: {}", "passphrase"),  # an identifier, under a name ending in its secret word
        ("export DB_PASSWORD={}", "passphrase"),
        ("secret_name: {}", "generic_assignment"),  # a metadata name, a random value
        ('secret_id = "{}"', "uuid_assignment"),
        ("api_key = {}", "generic_assignment_short"),
        ('"token": "{}"', "generic_assignment_long"),
    ],
)
def test_generic_assignment_keeps_passphrases_and_random_values_under_metadata_names(around, kind):
    secret = value(kind, 3)
    text = around.format(secret)
    found = [(h.name, text[h.start : h.end]) for h in build_scanner(None).scan(text)]
    assert found == [("generic_assignment", secret)]


def test_the_identifier_skip_is_the_built_in_s_alone():
    ref = {"name": "secret_ref", "pattern": r"secretName: ([a-z0-9-]{10,64})", "group": 1}
    text = "secretName: tls-wildcard-example-com-2024"
    assert [h.name for h in build_scanner({"matchers": [ref]}).scan(text)] == ["secret_ref"]
    for rx in (_SEGMENT, _SEPARATOR, _ENDS_IN_SECRET_WORD):
        assert check_pattern(rx.pattern, rx.flags) is None, rx.pattern


def test_the_aws_secret_needs_its_context_word():
    secret = value("aws_secret_access_key")
    assert build_scanner(None).scan(f"aws_secret_access_key: {secret}")
    assert build_scanner({"disable": ["generic_assignment"]}).scan(f"checksum {secret}") == []


# -- config -------------------------------------------------------------------------


def test_a_disabled_builtin_no_longer_matches():
    text = f"token {value('github_token')}"
    assert build_scanner(None).scan(text)
    assert build_scanner({"disable": ["github_token"]}).scan(text) == []


ACME = {
    "name": "acme_token",
    "pattern": r"(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])",
    "group": 1,
    "min_entropy": 3.0,
    "context": ["acme"],
}


def acme(seed=1):
    rng = random.Random(seed)
    return "".join(rng.choice("abcdefghijkmnpqrstuvwxyzABCDEFGH23456789") for _ in range(32))


def test_a_custom_matcher_runs_beside_the_builtins_with_its_qualifiers():
    body = acme()
    scanner = build_scanner({"matchers": [ACME]})
    text = f"the acme_tok_{body} key and token {value('github_token')}"
    hits = scanner.scan(text)
    assert [h.name for h in hits] == ["acme_token", "github_token"]
    assert text[hits[0].start : hits[0].end] == body  # the group, not the prefix


def test_custom_qualifiers_filter_low_entropy_and_missing_context():
    scanner = build_scanner({"disable": list(BUILTIN_NAMES), "matchers": [ACME]})
    assert scanner.scan("acme_tok_" + "a" * 32) == []  # entropy 0
    no_context = {**ACME, "context": ["billing"]}
    assert build_scanner({"matchers": [no_context]}).scan(f"x acme_tok_{acme()}") == []
    assert build_scanner({"matchers": [no_context]}).scan(f"billing acme_tok_{acme()}")


def test_case_sensitive_is_the_custom_default():
    upper = {**ACME, "pattern": ACME["pattern"].replace("acme_tok_", "ACME_TOK_")}
    text = f"acme_tok_{acme()}"
    assert build_scanner({"matchers": [upper]}).scan(text) == []
    assert build_scanner({"matchers": [{**upper, "case_sensitive": False}]}).scan(text)


@pytest.mark.parametrize(
    "raw, needle",
    [
        ({"surprise": 1}, "unknown key(s) surprise"),
        ({"disable": ["nope"]}, "'nope' is not a built-in"),
        ({"matchers": [{**ACME, "colour": "red"}]}, "'acme_token': unknown key(s) colour"),
        ({"matchers": [{**ACME, "pattern": "acme_(["}]}, "'acme_token': bad regular expression"),
        (
            {"matchers": [{**ACME, "pattern": "acme_[a-z]+"}]},
            "'acme_token': pattern rejected: unbounded",
        ),
        ({"matchers": [{**ACME, "pattern": "acme_[a-z]*"}]}, "unbounded quantifier"),
        ({"matchers": [{**ACME, "pattern": "acme_[a-z]{2,}"}]}, "unbounded quantifier"),
        ({"matchers": [{**ACME, "pattern": "(?:a{1,9}){1,9}", "group": 0}]}, "nested quantifier"),
        ({"matchers": [{**ACME, "pattern": "(?:ab|a){1,30}x", "group": 0}]}, "alternation inside"),
        ({"matchers": [{**ACME, "pattern": r"(a{1,4})\1", "group": 0}]}, "backreference"),
        ({"matchers": [{**ACME, "pattern": "a{1,9000}", "group": 0}]}, "above 8192"),
        ({"matchers": [{**ACME, "pattern": "a{0,4}", "group": 0}]}, "matches the empty string"),
        ({"matchers": [{**ACME, "group": 3}]}, "group 3 but the pattern has 1"),
        ({"matchers": [{**ACME, "name": "github_token"}]}, "'github_token' repeats a built-in"),
        ({"matchers": [ACME, ACME]}, "'acme_token' repeats a matcher"),
        ({"matchers": [{**ACME, "name": "Bad Name"}]}, "must match"),
        ({"matchers": [{**ACME, "min_entropy": "high"}]}, "min_entropy"),
        ({"matchers": [{**ACME, "context": "acme"}]}, "context"),
        ({"matchers": [{**ACME, "case_sensitive": "yes"}]}, "case_sensitive"),
        ({"matchers": [{"name": "x"}]}, "`pattern` must be"),
    ],
)
def test_bad_config_fails_naming_the_matcher(raw, needle):
    with pytest.raises(ValueError) as info:
        build_scanner(raw, "decision.recognizers")
    assert needle in str(info.value)


def test_every_builtin_passes_the_backtracking_guard():
    for m in BUILTINS:
        assert check_pattern(m.pattern, 0) is None, m.name


# -- the guard and the standard library's regex parser ------------------------------
#
# `check_pattern` walks the tree `re._parser.parse` returns, a private module
# that may change in any Python release. These tests pin what the walk relies
# on, so a change shows up here, by name, and never as patterns that quietly
# pass the guard.

#: Every opcode the parser has on Python 3.11 to 3.14. `_walk` descends into
#: CONTAINERS; the rest hold no sub-pattern (or never appear in parser output).
CONTAINERS = {
    "MAX_REPEAT",
    "MIN_REPEAT",
    "POSSESSIVE_REPEAT",
    "BRANCH",
    "SUBPATTERN",
    "ASSERT",
    "ASSERT_NOT",
    "ATOMIC_GROUP",
}
LEAVES = {
    "ANY", "ANY_ALL", "AT", "BIGCHARSET", "CATEGORY", "CHARSET", "FAILURE", "GROUPREF",
    "GROUPREF_EXISTS", "GROUPREF_IGNORE", "GROUPREF_LOC_IGNORE", "GROUPREF_UNI_IGNORE", "IN",
    "INFO", "IN_IGNORE", "IN_LOC_IGNORE", "IN_UNI_IGNORE", "JUMP", "LITERAL", "LITERAL_IGNORE",
    "LITERAL_LOC_IGNORE", "LITERAL_UNI_IGNORE", "MARK", "MAX_UNTIL", "MIN_REPEAT_ONE",
    "MIN_UNTIL", "NEGATE", "NOT_LITERAL", "NOT_LITERAL_IGNORE", "NOT_LITERAL_LOC_IGNORE",
    "NOT_LITERAL_UNI_IGNORE", "POSSESSIVE_REPEAT_ONE", "RANGE", "RANGE_UNI_IGNORE", "REPEAT",
    "REPEAT_ONE", "SUCCESS",
}  # fmt: skip


def _parser_modules():
    try:
        from re import _constants, _parser
    except ImportError as exc:  # pragma: no cover - only on a Python that dropped them
        pytest.fail(
            f"re._parser / re._constants are gone on Python {sys.version.split()[0]} ({exc}); "
            "routellm.secret_scan.check_pattern needs a new way to read a pattern's structure"
        )
    return _constants, _parser


def test_the_parser_opcodes_are_the_ones_the_guard_was_written_against():
    c, _ = _parser_modules()
    # MIN_REPEAT and MAX_REPEAT are parser-only, kept out of OPCODES.
    have = {str(op) for op in c.OPCODES} | {str(c.MIN_REPEAT), str(c.MAX_REPEAT)}
    known = CONTAINERS | LEAVES
    assert have == known, (
        f"re._constants opcodes changed on Python {sys.version.split()[0]}: "
        f"new {sorted(have - known)}, gone {sorted(known - have)}. Check whether a new "
        "opcode holds a sub-pattern; if so, routellm.secret_scan._walk must descend into "
        "it, or patterns nested in it pass the backtracking guard unchecked."
    )


def _only(pattern):
    _, p = _parser_modules()
    items = list(p.parse(pattern))
    assert len(items) == 1, f"{pattern!r} parsed as {items}"
    return items[0]


@pytest.mark.parametrize(
    "pattern, op, sub",
    [
        ("a{2,5}", "MAX_REPEAT", lambda a: (a[0], a[1], list(a[2]))),
        ("a{2,5}?", "MIN_REPEAT", lambda a: (a[0], a[1], list(a[2]))),
        ("a{2,5}+", "POSSESSIVE_REPEAT", lambda a: (a[0], a[1], list(a[2]))),
        ("(?:ab|cd)", "BRANCH", lambda a: len(a[1])),
        ("(a)", "SUBPATTERN", lambda a: list(a[-1])),
        ("(?=a)", "ASSERT", lambda a: list(a[1])),
        ("(?!a)", "ASSERT_NOT", lambda a: list(a[1])),
        ("(?>a)", "ATOMIC_GROUP", list),
    ],
)
def test_the_parser_output_has_the_shape_the_guard_reads(pattern, op, sub):
    got_op, arg = _only(pattern)
    where = f"re._parser.parse({pattern!r}) on Python {sys.version.split()[0]}"
    assert str(got_op) == op, f"{where}: opcode {got_op}, guard expects {op}"
    try:
        shape = sub(arg)
    except (TypeError, IndexError) as exc:
        pytest.fail(f"{where}: argument {arg!r} no longer has the shape _walk reads ({exc})")
    if op.endswith("REPEAT"):
        assert shape[:2] == (2, 5) and shape[2], f"{where}: (min, max, body) expected, got {arg}"
    elif op == "BRANCH":
        assert shape == 2, f"{where}: (None, [branches]) expected, got {arg}"
    else:
        assert shape, f"{where}: the sub-pattern is not where _walk reads it: {arg}"


def test_an_unbounded_repeat_carries_the_maxrepeat_sentinel():
    c, _ = _parser_modules()
    for pattern in ("a*", "a+", "a{3,}"):
        high = _only(pattern)[1][1]
        assert high == c.MAXREPEAT, (
            f"re._parser.parse({pattern!r}) gives the bound {high} on Python "
            f"{sys.version.split()[0]}, not re._constants.MAXREPEAT: the guard reads "
            "an unbounded quantifier through that sentinel"
        )


@pytest.mark.parametrize(
    "pattern",
    [
        "a*",
        "a{1,}",
        "a*?",
        "a*+",
        "(?:a{1,3}){1,3}",
        "(?:ab|a){1,9}",
        r"(a)\1",
        "(a)?(?(1)b|c)",
        "a{1,9000}",
        # The same faults nested in every construct the walk has to enter.
        "(?=(?:a{1,3}){1,3})",
        "(?!x(?:a{1,3}){1,3})",
        "(?<=b)(?:c|(?:a{1,3}){1,3})",
        "((?:a{1,3}){1,3})",
        "(?>(?:a{1,3}){1,3})",
        "(?:x(?:a{1,3}){1,3}){0,1}",
        "(?i:(?:a{1,3}){1,3})",
    ],
)
def test_the_guard_still_rejects_known_bad_patterns(pattern):
    assert check_pattern(pattern) is not None, (
        f"{pattern!r} passed the backtracking guard on Python {sys.version.split()[0]}: "
        "the parser's output has changed under routellm.secret_scan._walk"
    )


@pytest.mark.parametrize(
    "pattern",
    [
        r"(?<![A-Za-z0-9_])acme_tok_([A-Za-z0-9]{32})(?![A-Za-z0-9_])",
        "(?:ab){1,4}c{0,8}",
        "(?:a|b)x{1,8}",
        "(?>a{1,8})b",
        "(?:x{1,8}){0,1}",
    ],
)
def test_the_guard_still_accepts_known_good_patterns(pattern):
    assert check_pattern(pattern) is None, (
        f"{pattern!r} rejected by the backtracking guard on Python {sys.version.split()[0]}: "
        f"{check_pattern(pattern)}"
    )


def test_entropy():
    assert shannon_entropy("") == 0 and shannon_entropy("aaaa") == 0
    assert shannon_entropy("abcd") == 2.0


# -- reporting and cost -----------------------------------------------------------


def test_a_hit_carries_the_name_and_offsets_only():
    hit = build_scanner(None).scan(f"x {value('github_token')}")[0]
    assert set(vars(hit)) == {"name", "start", "end"}


ADVERSARIAL = {
    "letters": "a" * 200_000,
    "jwt_heads": "eyJ" * 70_000,
    "jwt_parts": ("eyJ" + "a" * 20 + ".") * 8_000,
    "pem_headers": "-----BEGIN RSA PRIVATE KEY-----\n" * 6_000,
    "assignments": "secret=" * 30_000,
    "long_values": ("password = " + "a1" * 300 + "!") * 300,
    "file_names": ("secret_file = " + "a1" * 250 + ".json ") * 300,
    "identifiers": ("secret_ref = " + "ab1-" * 125 + " ") * 300,
    "schemes": "postgres://" * 18_000,
    "users": ("x://" + "u" * 120 + ":") * 1_500,
    "bearers": "Bearer " * 30_000,
    "prefixes": ("ghp_" + "Z" * 30 + " AKIA" + "Q" * 15 + " ") * 3_600,
}


@pytest.mark.parametrize("name", sorted(ADVERSARIAL))
def test_a_long_adversarial_prompt_is_scanned_in_bounded_time(name):
    text = ADVERSARIAL[name]
    scanner = build_scanner({"matchers": [ACME]})
    started = time.perf_counter()
    scanner.scan(text)
    # About 0.04 s on a laptop; the bound leaves room for a loaded CI host.
    assert time.perf_counter() - started < 2.0, name


def test_a_matcher_is_a_value():
    assert Matcher("a", "ab{1,3}").signature() == Matcher("b", "ab{1,3}").signature()
