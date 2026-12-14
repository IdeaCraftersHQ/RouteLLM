"""What a reload did, as `/health` and `/metrics` report it.

A counter by result (applied, rejected, restart required), the time of
the last reload that applied, and a digest of the config in force (its
masking is tested in `test_config_digest.py`).

The status record is unit-tested here; the reload itself runs in
process through `reload_config`, the same coroutine SIGHUP calls.
"""

import time

import pytest
from fastapi.testclient import TestClient

from routellm import config_digest as cd
from routellm import reload as rl
from routellm.tests import optional

# --- the status record ----------------------------------------------------


def test_status_counts_each_result_and_times_only_what_applied():
    clock = iter([200.0, 300.0])
    status = rl.ReloadStatus(digest="d0", clock=lambda: next(clock))
    assert status.counts == {"applied": 0, "rejected": 0, "restart_required": 0}
    assert status.last_success is None

    status.record("rejected")
    assert status.last_success is None
    assert status.digest == "d0"

    status.record("applied", digest="d1")
    assert status.last_success == 200.0
    assert status.digest == "d1"

    status.record("restart_required", digest="d2")
    assert status.last_success == 300.0
    assert status.counts == {"applied": 1, "rejected": 1, "restart_required": 1}


def test_status_refuses_an_unknown_result():
    with pytest.raises(ValueError):
        rl.ReloadStatus(digest="d").record("partly")


def test_status_reports_utc_iso_time():
    status = rl.ReloadStatus(digest="d", clock=lambda: 0.0)
    assert status.report()["last_reload"] is None
    status.record("applied", digest="d")
    assert status.report() == {
        "digest": "d",
        "reloads": {"applied": 1, "rejected": 0, "restart_required": 0},
        "last_reload": "1970-01-01T00:00:00Z",
    }


# --- through the server ---------------------------------------------------


@pytest.fixture
def server(monkeypatch, tmp_path):
    # Only the config a test hands over is read.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_SYSTEM_CONFIG", str(tmp_path / "no-system.yaml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("ROUTELLM_NO_USER_CONFIG", "1")
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    import routellm.openai_server as module

    return module


def config_text(threshold=0.5, metrics=True, router="random", api_key="first-value") -> str:
    return (
        "endpoints:\n"
        f"  big: {{model: m_big, extra: {{api_key: {api_key}}}}}\n"
        "  small: {model: m_small}\n"
        "tiers:\n"
        f"  default: {{router: {router}, strong: big, weak: small, threshold: {threshold}}}\n"
        f"metrics: {{enabled: {str(metrics).lower()}}}\n"
    )


class Gateway:
    def __init__(self, server, tmp_path, **cfg):
        self.server = server
        self.path = tmp_path / "gateway.yaml"
        self.path.write_text(config_text(**cfg))
        args = server.parse_args(["--config", str(self.path), "--routers", "random"])
        self.app = server.create_app(server.ServerSettings.from_args(args))

    def reload(self, client, **cfg) -> bool:
        self.path.write_text(config_text(**cfg))
        return client.portal.call(self.server.reload_config, self.app)


def health(client) -> dict:
    body = client.get("/health").json()
    assert body["status"] == "online"
    return body["config"]


def scrape(client) -> dict:
    parser = optional.importorskip("prometheus_client.parser", "metrics")
    text = client.get("/metrics").text
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in parser.text_string_to_metric_families(text)
        for s in family.samples
        if s.name.startswith("routellm_config_")
    }


def reloads(samples: dict, result: str) -> float:
    return samples[("routellm_config_reloads_total", (("result", result),))]


def digest_series(client) -> set[str]:
    """Every series on the scrape that carries a `digest` label."""
    parser = optional.importorskip("prometheus_client.parser", "metrics")
    text = client.get("/metrics").text
    return {
        s.name
        for family in parser.text_string_to_metric_families(text)
        for s in family.samples
        if "digest" in s.labels
    }


def info_digest(samples: dict) -> str:
    (labels,) = [labels for (name, labels) in samples if name == "routellm_config_info"]
    return dict(labels)["digest"]


def test_before_any_reload_health_has_the_digest_and_zero_counts(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        status = health(client)
        assert status["reloads"] == {"applied": 0, "rejected": 0, "restart_required": 0}
        assert status["last_reload"] is None
        assert len(status["digest"]) == cd.DIGEST_LENGTH


@pytest.mark.needs("metrics")
def test_an_applied_reload_counts_times_and_moves_the_digest(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        before = health(client)
        assert info_digest(scrape(client)) == before["digest"]
        started = time.time()

        assert gw.reload(client, threshold=0.25) is True

        after = health(client)
        assert after["reloads"] == {"applied": 1, "rejected": 0, "restart_required": 0}
        assert after["digest"] != before["digest"]
        assert after["last_reload"] is not None
        samples = scrape(client)
        assert reloads(samples, "applied") == 1
        assert reloads(samples, "rejected") == 0
        assert reloads(samples, "restart_required") == 0
        stamp = samples[("routellm_config_last_reload_success_timestamp_seconds", ())]
        assert started - 1 <= stamp <= time.time() + 1
        assert info_digest(samples) == after["digest"]
        assert digest_series(client) == {"routellm_config_info"}


@pytest.mark.needs("metrics")
def test_a_rejected_reload_counts_and_keeps_digest_and_time(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        before = health(client)

        assert gw.reload(client, threshold=0.25, router="no-such-router") is False

        after = health(client)
        assert after["reloads"] == {"applied": 0, "rejected": 1, "restart_required": 0}
        assert after["digest"] == before["digest"]
        assert after["last_reload"] is None
        samples = scrape(client)
        assert reloads(samples, "rejected") == 1
        assert ("routellm_config_last_reload_success_timestamp_seconds", ()) not in samples
        assert info_digest(samples) == before["digest"]


@pytest.mark.needs("metrics")
def test_a_reload_needing_a_restart_counts_as_such_and_digests_what_runs(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        before = health(client)

        # Only `metrics:` changed: nothing new is in force, so the digest stays.
        assert gw.reload(client, metrics=False) is True
        only_fixed = health(client)
        assert only_fixed["reloads"]["restart_required"] == 1
        assert only_fixed["digest"] == before["digest"]
        assert only_fixed["last_reload"] is not None

        # With a change that applies, the digest moves; metrics stay on.
        assert gw.reload(client, metrics=False, threshold=0.25) is True
        both = health(client)
        assert both["reloads"] == {"applied": 0, "rejected": 0, "restart_required": 2}
        assert both["digest"] != before["digest"]
        assert reloads(scrape(client), "restart_required") == 2


def test_a_secret_change_alone_leaves_the_digest_and_never_shows(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        before = health(client)
        assert gw.reload(client, api_key="second-value") is True
        after = health(client)
        assert after["reloads"]["applied"] == 1
        assert after["digest"] == before["digest"]
        body = client.get("/health").text
        assert "first-value" not in body and "second-value" not in body


def test_a_change_only_to_the_keys_file_moves_the_digest(server, tmp_path):
    import hashlib

    keys = tmp_path / "keys.yaml"

    def write_keys(principal):
        digest = hashlib.sha256(f"key-of-{principal}".encode()).hexdigest()
        keys.write_text(
            f'keys:\n  - key_sha256: "{digest}"\n    principal: {principal}\n    kind: user\n'
        )
        return digest

    first = write_keys("team-a")
    gw = Gateway(server, tmp_path)
    gw.path.write_text(config_text() + f"auth: {{keys_file: {keys}}}\n")
    with TestClient(gw.app) as client:
        client.headers["authorization"] = "Bearer key-of-team-a"
        before = health(client)
        second = write_keys("team-b")
        assert client.portal.call(server.reload_config, gw.app) is True
        client.headers["authorization"] = "Bearer key-of-team-b"
        after = health(client)
        assert after["reloads"]["applied"] == 1
        assert after["digest"] != before["digest"]
        body = client.get("/health").text
        assert first not in body and second not in body


def test_with_auth_only_an_authenticated_caller_sees_the_config_block(server, tmp_path):
    import hashlib

    key = "sk-health-" + "c0ffee"
    keys = tmp_path / "keys.yaml"
    keys.write_text(
        f'keys:\n  - key_sha256: "{hashlib.sha256(key.encode()).hexdigest()}"\n'
        "    principal: ops\n    kind: user\n"
    )
    gw = Gateway(server, tmp_path)
    gw.path.write_text(config_text() + f"auth: {{keys_file: {keys}}}\n")
    with TestClient(gw.app) as client:
        anonymous = client.get("/health")
        wrong = client.get("/health", headers={"authorization": "Bearer sk-not-a-key"})
        known = client.get("/health", headers={"authorization": f"Bearer {key}"})
    assert anonymous.status_code == wrong.status_code == known.status_code == 200
    assert anonymous.json() == wrong.json() == {"status": "online"}
    assert set(known.json()["config"]) == {"digest", "reloads", "last_reload"}


def test_without_auth_every_caller_sees_the_config_block(server, tmp_path):
    gw = Gateway(server, tmp_path)
    with TestClient(gw.app) as client:
        assert "config" in client.get("/health").json()


def _keyed_gateway(server, tmp_path, entry_extra=""):
    import hashlib

    key = "sk-health-" + "c0ffee"
    keys = tmp_path / "keys.yaml"
    keys.write_text(
        f'keys:\n  - key_sha256: "{hashlib.sha256(key.encode()).hexdigest()}"\n'
        "    principal: ops\n    kind: service\n" + entry_extra
    )
    gw = Gateway(server, tmp_path)
    gw.path.write_text(config_text() + f"auth: {{keys_file: {keys}}}\n")
    return gw, key


def test_a_known_key_naming_an_unlisted_client_gets_status_only(server, tmp_path):
    gw, key = _keyed_gateway(
        server, tmp_path, "    client_header: x-client\n    clients:\n      alice: {}\n"
    )
    with TestClient(gw.app) as client:
        listed = client.get("/health", headers={"authorization": f"Bearer {key}"})
        unlisted = client.get(
            "/health", headers={"authorization": f"Bearer {key}", "x-client": "mallory"}
        )
    assert "config" in listed.json()
    assert unlisted.status_code == 200
    assert unlisted.json() == {"status": "online"}


def test_any_failure_to_resolve_the_caller_gets_status_only(server, tmp_path, monkeypatch):
    from routellm.auth_oidc import GroupsOverflowError

    gw, key = _keyed_gateway(server, tmp_path)
    with TestClient(gw.app) as client:

        def overflow(*_a, **_k):
            raise GroupsOverflowError("too many groups")

        monkeypatch.setattr(server.AUTH, "resolve", overflow)
        answer = client.get("/health", headers={"authorization": f"Bearer {key}"})
    assert answer.status_code == 200
    assert answer.json() == {"status": "online"}
