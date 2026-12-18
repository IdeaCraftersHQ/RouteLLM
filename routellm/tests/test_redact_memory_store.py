"""The memory token store: the same behaviour as the file store, nothing at rest."""

import os
import threading

import pytest

from routellm.config import ConfigError
from routellm.redact.config import build_redact_transform
from routellm.redact.placeholders import MappingError, MappingExpired, RedactContext, Redactor
from routellm.redact.tokens import TokenStore
from routellm.transform import TransformContext

CTX = TransformContext(endpoint="e", reach=frozenset({"cloud"}), treatment="redact", data_class="p")
MSG = [{"role": "user", "content": "client ACME-12345 wrote to a@example.com"}]
SECRET = "ACME-12345"


def analyze(text, language):
    i = text.find(SECRET)
    return [{"start": i, "end": i + len(SECRET), "category": "client_id", "score": 1.0}] if i >= 0 else []


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


def section(**store):
    return {
        "engine": "patterns",
        "client_id_patterns": [r"ACME-\d{5}"],
        "store": {"backend": "memory", **store},
    }


def tree(root):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)


def test_a_round_trip_writes_no_file_anywhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    transform = build_redact_transform(section(), None)
    out, state = transform.forward(MSG, CTX)
    assert SECRET not in out[0]["content"]
    assert transform.inverse(out[0]["content"], state) == MSG[0]["content"]
    assert tree(tmp_path) == []


def test_the_store_has_no_path_and_no_key_file():
    store = TokenStore(None)
    assert store.path is None and store.key_path is None


def test_a_new_store_knows_no_mapping_of_another():
    first, second = TokenStore(None), TokenStore(None)
    ctx = RedactContext(principal="p", request_id="r1")
    _, mid = Redactor(first, analyze=analyze).redact(f"a {SECRET}", ctx)
    # the process restarted: the mapping is gone, the reply is refused, not guessed
    with pytest.raises(MappingError):
        Redactor(second, analyze=analyze).restore("[[CLIENT_ID_1]]", mid, ctx)
    # and the two stores do not share a key either
    assert first.lookup_key("s", "v") != second.lookup_key("s", "v")


def test_a_mapping_expires_and_its_rows_are_purged():
    clock = Clock()
    store = TokenStore(None, ttl_s=60, clock=clock)
    r = Redactor(store, analyze=analyze)
    ctx = RedactContext(principal="p", request_id="r1")
    _, mid = r.redact(f"a {SECRET}", ctx)
    assert store.row_counts() == {"mappings": 1, "tokens": 1}
    clock.now += 61
    with pytest.raises(MappingExpired):
        r.restore("x", mid, ctx)
    assert store.purge_expired() == 2
    assert store.row_counts() == {"mappings": 0, "tokens": 0}


def test_a_mapping_is_not_another_principal_s():
    r = Redactor(TokenStore(None), analyze=analyze)
    _, mid = r.redact(f"a {SECRET}", RedactContext(principal="a", request_id="r1"))
    with pytest.raises(MappingError):
        r.restore("x", mid, RedactContext(principal="b", request_id="r1"))


def test_a_failed_write_leaves_no_open_transaction(monkeypatch):
    store = TokenStore(None)
    good = store.principal_id

    def boom(principal):
        raise RuntimeError("fails after BEGIN")

    monkeypatch.setattr(store, "principal_id", boom)
    with pytest.raises(RuntimeError):
        store.new_mapping("p", "scope")  # BEGIN IMMEDIATE is open when it raises
    monkeypatch.setattr(store, "principal_id", good)
    # a leftover transaction would make this BEGIN fail
    assert store.new_mapping("p", "scope")


def test_concurrent_requests_do_not_mix_or_fail():
    store = TokenStore(None)
    r = Redactor(store, analyze=analyze)
    errors = []

    def one(i):
        try:
            ctx = RedactContext(principal="p", request_id=f"r{i}")
            text, mid = r.redact(f"a {SECRET}", ctx)
            assert r.restore(text, mid, ctx) == f"a {SECRET}"
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(32)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []


def test_aes_gcm_still_applies_to_the_values_in_memory():
    pytest.importorskip("cryptography")
    from routellm.redact.cipher import AesGcmCipher

    store = TokenStore(None, cipher=AesGcmCipher(bytes(range(32))))
    r = Redactor(store, analyze=analyze)
    ctx = RedactContext(principal="p", request_id="r1")
    text, mid = r.redact(f"a {SECRET}", ctx)
    with store._conn() as c:
        stored = c.execute("SELECT value FROM tokens").fetchone()[0]
    assert SECRET not in stored and r.restore(text, mid, ctx) == f"a {SECRET}"


@pytest.mark.parametrize(
    "store,match",
    [
        ({"backend": "redis"}, "backend"),
        ({"path": "x.db"}, "path"),
    ],
)
def test_a_bad_backend_stops_startup(store, match):
    with pytest.raises(ConfigError, match=match):
        build_redact_transform(section(**store), None)
