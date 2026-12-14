"""The config digest: follows the config, never a secret.

Each secret shape is checked two ways: the scrubbed form the hash is
taken over does not hold the secret, and two configs that differ only
in it have the same digest. Controls check that what is not a secret
still moves the digest.
"""

import json
import os
import threading
import time

import pytest

from routellm import config_digest as cd

SECRET, OTHER = "Hu7sQ2wPzLk4", "Zk9vR4mTnQe8"

BASE = {
    "endpoints": {"a": {"model": "openai/a", "api_base": "http://127.0.0.1:1/v1"}},
    "tiers": {"default": {"strong": "a", "weak": "a", "threshold": 0.5}},
}


def with_endpoint(**fields) -> dict:
    return {**BASE, "endpoints": {"a": {**BASE["endpoints"]["a"], **fields}}}


def swap(value):
    """`value` with SECRET replaced by OTHER everywhere."""
    return json.loads(json.dumps(value).replace(SECRET, OTHER))


def assert_hidden(config: dict, scanner_config=None):
    text = json.dumps(cd.scrubbed(config, cd.scanner_for(scanner_config or config)))
    assert SECRET not in text
    assert cd.config_digest(config) == cd.config_digest(swap(config))


def test_the_digest_is_short_hex_and_ignores_key_order():
    digest = cd.config_digest(BASE)
    assert len(digest) == cd.DIGEST_LENGTH
    int(digest, 16)
    reordered = {"tiers": BASE["tiers"], "endpoints": BASE["endpoints"]}
    assert cd.config_digest(reordered) == digest


def test_the_digest_accepts_non_string_keys_and_values():
    cd.config_digest({1: {"when": time.gmtime(0)}, "path": {2.5: None}})


# --- secrets under a name that says so ------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"extra": {"api_key": SECRET}},
        {"extra": {"client_secret": SECRET}},
        {"extra": {"X-Api-Key": SECRET}},
        {"extra": {"apiKey": SECRET}},
        {"extra": {"apikey": SECRET}},
        {"extra": {"aws_access_key": SECRET}},
        {"extra": {"private_key": SECRET}},
        {"extra": {"auth_key": SECRET}},
        {"extra": {"credentials": {"user": "svc", "pass": SECRET}}},
        {"extra": {"db_passwd": SECRET}},
        {"extra": {"pwd": SECRET}},
        {"extra": {"dsn": f"postgres://db/x?sslmode=require&{SECRET}"}},
        {"extra": {"Cookie": f"session={SECRET}"}},
        {"extra": {"refresh_token": SECRET}},
        {"extra": {"Authorization": f"Basic {SECRET}"}},
        {"keys": [{"name": "k1", "api_key": SECRET}]},
        {"extra": {"secrets": [SECRET]}},
        {"extra": {"passwords": [SECRET]}},
        {"extra": {"api_keys": [SECRET]}},
        {"extra": {"apiKeys": [SECRET]}},
        {"extra": {"apikeys": [SECRET]}},
        {"extra": {"keys": [SECRET]}},
        {"extra": {"tokens": [SECRET]}},
        {"extra": {"passphrase": SECRET}},
        {"extra": {"pass": SECRET}},
        {"extra": {"bearer": SECRET}},
        {"extra": {"auth": SECRET}},
    ],
    ids=lambda f: json.dumps(f)[:40],
)
def test_a_secret_named_key_is_masked(fields):
    assert_hidden(with_endpoint(**fields))


# --- secrets in headers ---------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {"extra_headers": {"X-Custom-Auth": SECRET}},
        {"default_headers": {"x-tenant-sig": SECRET}},
        {"headers": [{"name": "X-Custom-Auth", "value": SECRET}]},
        {"headers": [f"X-Custom-Auth: {SECRET}"]},
    ],
    ids=["map", "default-headers", "name-value-list", "string-list"],
)
def test_every_header_value_is_masked(headers):
    assert_hidden(with_endpoint(extra=headers))


# --- secrets inside a plain value -----------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"api_base": f"https://ops:{SECRET}@proxy.internal/v1"},
        {"api_base": f"redis://:{SECRET}@cache.internal:6379/0"},
        {"api_base": f"https://proxy.internal/v1?key={SECRET}"},
        {"api_base": f"https://proxy.internal/v1?api-version=1&access_token={SECRET}"},
        {"extra": {"conn": f"host=db port=5432 password={SECRET} dbname=x"}},
        {"extra": {"conn": f"Server=db;Uid=svc;Pwd={SECRET};"}},
        {"extra": {"args": ["--model", "m", "--password", SECRET]}},
        {"extra": {"args": ["--model", "m", f"--api-key={SECRET}"]}},
        {"extra": {"args": ["-m", "1", "--token", SECRET]}},
        {"api_base": f"https://{SECRET}@git.internal/x"},
        {"api_base": f"https://proxy.internal/v1?auth={SECRET}"},
        {"api_base": f"https://proxy.internal/v1#access_token={SECRET}&state=1"},
        {"api_base": f"https://proxy.internal/v1#state=1&sig={SECRET}"},
        {"extra": {"args": ["-p", SECRET]}},
        {"extra": {"cmd": f"tool --model m --password {SECRET} --verbose"}},
        {"extra": {"cmd": f"tool --password={SECRET}"}},
        {"extra": {"cmd": f"curl -H 'Authorization: Bearer {SECRET}' https://x.internal"}},
        {"extra": {"env": [f"OPENAI_API_KEY={SECRET}"]}},
        {"extra": {"note": f"clone https://{SECRET}@git.internal/x first"}},
    ],
    ids=[
        "url-userinfo",
        "url-empty-user",
        "query-key",
        "query-token",
        "libpq-dsn",
        "odbc-dsn",
        "flag-pair",
        "flag-equals",
        "flag-pair-token",
        "url-user-only",
        "query-auth",
        "fragment-token",
        "fragment-sig",
        "short-p-pair",
        "string-flag-pair",
        "string-flag-equals",
        "string-bearer",
        "env-assignment",
        "url-in-prose",
    ],
)
def test_a_secret_inside_a_plain_value_is_masked(fields):
    assert_hidden(with_endpoint(**fields))


def test_the_operators_own_matchers_are_used():
    note = f"acme_tok_{(SECRET * 3)[:32]}"
    matcher = {"name": "acme_token", "pattern": "acme_tok_[A-Za-z0-9]{32}"}
    config = {**with_endpoint(extra={"note": note})}
    config["redact"] = {"secrets": {"matchers": [matcher]}}
    assert_hidden(config)
    # Without the matcher the note is plain text, and it is hashed.
    plain = with_endpoint(extra={"note": note})
    assert cd.config_digest(plain) != cd.config_digest(swap(plain))


def test_a_broken_scanner_config_falls_back_to_the_built_ins():
    config = {**with_endpoint(api_base=f"https://ops:{SECRET}@proxy.internal/v1")}
    config["redact"] = {"secrets": {"no_such_key": 1}}
    assert_hidden(config)


# --- what is not a secret still counts ------------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"api_key_env": "KEY_ONE"}, {"api_key_env": "KEY_TWO"}),
        ({"extra": {"max_tokens": 10}}, {"extra": {"max_tokens": 20}}),
        ({"api_base": "https://one.internal/v1"}, {"api_base": "https://two.internal/v1"}),
        (
            {"api_base": "https://p.internal/v1?api-version=1"},
            {"api_base": "https://p.internal/v1?api-version=2"},
        ),
        ({"api_base": "https://ops:x@one.internal/v1"}, {"api_base": "https://ops:x@two.internal"}),
        ({"extra": {"args": ["--model", "a"]}}, {"extra": {"args": ["--model", "b"]}}),
        ({"extra": {"headers_timeout": 1}}, {"extra": {"headers_timeout": 2}}),
        ({"extra": {"author": "ann"}}, {"extra": {"author": "bob"}}),
        ({"api_base": "https://p.internal/v1#one"}, {"api_base": "https://p.internal/v1#two"}),
    ],
    ids=[
        "env-name",
        "max-tokens",
        "host",
        "query-version",
        "userinfo-host",
        "flag",
        "not-headers",
        "author",
        "fragment-plain",
    ],
)
def test_a_change_that_is_not_a_secret_moves_the_digest(first, second):
    assert cd.config_digest(with_endpoint(**first)) != cd.config_digest(with_endpoint(**second))


# --- files the config names, and the flags --------------------------------


def test_a_structured_file_is_hashed_masked(tmp_path):
    policy = tmp_path / "policy.yaml"

    def digest(text):
        policy.write_text(text)
        return cd.config_digest(BASE, files=[("policy", policy)])

    base = digest(f"classes: {{open: {{reach: [local]}}}}\napi_key: {SECRET}\n")
    assert digest(f"classes: {{open: {{reach: [local]}}}}\napi_key: {OTHER}\n") == base
    assert digest(f"classes: {{open: {{reach: [cloud]}}}}\napi_key: {SECRET}\n") != base
    assert base != cd.config_digest(BASE)


def test_a_keys_file_counts_by_its_bytes_only(tmp_path):
    keys = tmp_path / "keys.yaml"
    keys.write_text("keys: [{key_sha256: aaa, principal: a}]\n")
    first = cd.config_digest(BASE, files=[("auth.keys_file", keys)])
    keys.write_text("keys: [{key_sha256: bbb, principal: a}]\n")
    assert cd.config_digest(BASE, files=[("auth.keys_file", keys)]) != first
    assert all("aaa" not in str(e) for e in cd.file_entries([("auth.keys_file", keys)], None))


def test_files_the_digest_ignores(tmp_path):
    db, secret = tmp_path / "quota.db", tmp_path / "hmac.key"
    db.write_text("one")
    secret.write_text(SECRET)
    first = cd.config_digest(BASE, files=[("quota.path", db), ("audit.hmac_key_file", secret)])
    db.write_text("two")
    secret.write_text(OTHER)
    second = cd.config_digest(BASE, files=[("quota.path", db), ("audit.hmac_key_file", secret)])
    assert first == second == cd.config_digest(BASE)


def test_a_missing_file_is_noted_not_raised(tmp_path):
    gone = tmp_path / "gone.yaml"
    assert cd.config_digest(BASE, files=[("policy", gone)]) != cd.config_digest(BASE)


def test_the_flags_count_except_where_and_how_many(tmp_path):
    flags = {"routers": ["random"], "default_threshold": 0.5, "api_key": SECRET}
    base = cd.config_digest(BASE, flags=flags)
    assert cd.config_digest(BASE, flags={**flags, "default_threshold": 0.6}) != base
    assert cd.config_digest(BASE, flags=swap(flags)) == base
    for fixed in ({"host": "0.0.0.0"}, {"workers": 4}, {"config": "/x.yaml"}, {"verbose": True}):
        assert cd.config_digest(BASE, flags={**flags, **fixed}) == base


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
def test_a_file_that_is_not_regular_is_noted_never_read(tmp_path):
    # A keys file may be a FIFO: reading it again would take, or wait for,
    # what the server reads.
    fifo = tmp_path / "keys.fifo"
    os.mkfifo(fifo)
    out = {}
    worker = threading.Thread(
        target=lambda: out.update(d=cd.config_digest(BASE, files=[("auth.keys_file", fifo)])),
        daemon=True,
    )
    worker.start()
    worker.join(5)
    blocked = worker.is_alive()
    if blocked:  # release the reader so the thread ends
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
    assert not blocked, "the digest read the FIFO"
    assert out["d"] != cd.config_digest(BASE)
