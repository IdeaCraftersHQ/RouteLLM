"""colibri's request extensions and session-to-KV-slot pinning.

`cache_slot` and `x_colibri_ignore_leading_stop` reach an endpoint that
lists them (`kind: colibri`, or `extensions:`) and no other. A named
session is pinned to one slot of the endpoint's `kv_slots:` budget. The
upstream's `x-colibri-queue-wait-ms` comes back to the caller.

The integration cases drive the real app and the real litellm against a
fake OpenAI-shaped upstream standing in for colibri, each booting the
app in-process via `create_app` with isolated state.
"""

import contextlib
import io
import json
import logging
import os
import random
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from routellm.endpoints import Endpoint
from routellm.kv_slots import Extensions, SlotMap
from routellm.routers.base import Router
from routellm.routers.routers import ROUTER_CLS
from routellm.tests.fake_upstream import FakeUpstream

REPO_ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()

# ---- units ----------------------------------------------------------------


def test_slot_is_stable_per_session():
    slots = SlotMap(4)
    first = slots.slot_for("s1")
    assert [slots.slot_for("s1") for _ in range(5)] == [first] * 5


def test_live_sessions_get_distinct_slots_up_to_the_budget():
    slots = SlotMap(3)
    assert sorted(slots.slot_for(s) for s in ("a", "b", "c")) == [0, 1, 2]


def test_slots_stay_inside_the_budget_and_evict_least_recently_used():
    slots = SlotMap(2)
    a, b = slots.slot_for("a"), slots.slot_for("b")
    slots.slot_for("a")  # "b" is now the coldest
    assert slots.slot_for("c") == b
    assert slots.slot_for("a") == a
    assert {slots.slot_for(f"s{i}") for i in range(50)} <= {0, 1}


def test_a_slot_map_refuses_a_budget_colibri_cannot_serve():
    for bad in (0, 17):
        with pytest.raises(ValueError):
            SlotMap(bad)


def test_colibri_kind_forwards_both_hints():
    ep = Endpoint(name="c", model="openai/m", api_base="http://127.0.0.1:1/v1", kind="colibri")
    assert set(ep.forwarded_extensions) == {"cache_slot", "x_colibri_ignore_leading_stop"}


def test_a_plain_endpoint_forwards_no_hint():
    ep = Endpoint(name="p", model="openai/m", api_base="http://127.0.0.1:1/v1")
    assert ep.forwarded_extensions == ()


def test_extensions_list_overrides_the_kind_preset():
    ep = Endpoint(name="c", model="openai/m", kind="colibri", extensions=["cache_slot"])
    assert ep.forwarded_extensions == ("cache_slot",)


@pytest.mark.parametrize(
    "fields",
    [
        {"extensions": ["temperature"]},  # not a hint
        {"kind": "vllm"},  # unknown preset
        {"kv_slots": 4},  # nothing forwards cache_slot
        {"kind": "colibri", "kv_slots": 0},
        {"kind": "colibri", "kv_slots": 17},
        {"extensions": ["x_colibri_ignore_leading_stop"], "kv_slots": 4},
    ],
)
def test_a_malformed_extension_config_is_refused_at_load(fields):
    with pytest.raises(ValidationError):
        Endpoint(name="c", model="openai/m", **fields)


def _colibri():
    return Endpoint(name="c", model="openai/m", api_base="http://127.0.0.1:1/v1", kind="colibri")


def test_extensions_body_carries_well_typed_hints():
    body = Extensions().body(
        _colibri(), {"cache_slot": 0, "x_colibri_ignore_leading_stop": False}, None
    )
    assert body == {"cache_slot": 0, "x_colibri_ignore_leading_stop": False}


@pytest.mark.parametrize(
    "hints",
    [
        {"cache_slot": "SECRET-PROMPT"},  # text must never ride extra_body
        {"cache_slot": True},  # bool is not a slot
        {"cache_slot": 1.5},
        {"cache_slot": -1},
        {"cache_slot": 16},
        {"x_colibri_ignore_leading_stop": "yes"},
        {"x_colibri_ignore_leading_stop": 1},
    ],
)
def test_extensions_body_refuses_a_mistyped_hint(hints):
    with pytest.raises(TypeError) as caught:
        Extensions().body(_colibri(), hints, None)
    assert "SECRET-PROMPT" not in str(caught.value)  # names the hint, never the value


def test_a_mistyped_hint_for_an_endpoint_that_drops_it_is_not_inspected():
    plain = Endpoint(name="p", model="openai/m", api_base="http://127.0.0.1:1/v1")
    assert Extensions().body(plain, {"cache_slot": "x"}, None) == {}


# ---- integration ----------------------------------------------------------


class _InProcRandomRouter(Router):
    NO_PARALLEL = True

    def calculate_strong_win_rate(self, prompt):
        return random.random()


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _run(tmp_path, body):
    """Run `body` inside an in-process `TestClient` and return its last JSON line."""
    import routellm.openai_server as server

    config_path = tmp_path / "config.json"

    old_env = os.environ.copy()
    old_argv = sys.argv[:]
    old_cwd = os.getcwd()
    old_random = ROUTER_CLS.get("random", _MISSING)
    old_app = server.__dict__.get("app", _MISSING)
    rl_logger = logging.getLogger("routellm")
    old_log_level = rl_logger.level
    logs = _Capture()
    upstreams: list[FakeUpstream] = []

    try:
        os.chdir(REPO_ROOT)
        os.environ["HOME"] = str(tmp_path)
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["FAKE_KEY"] = "sk-fake"
        os.environ.pop("ROUTELLM_CONFIG", None)
        os.environ.pop("ROUTELLM_SYSTEM_CONFIG", None)

        c_up = FakeUpstream("C")  # stands in for colibri
        upstreams.append(c_up)
        a_up = FakeUpstream("A")  # a plain OpenAI-compatible leaf
        upstreams.append(a_up)
        c_up.headers = {"x-colibri-queue-wait-ms": "42"}

        config_path.write_text(
            json.dumps(
                {
                    "endpoints": {
                        "c": {
                            "model": "openai/model-c",
                            "api_base": c_up.base,
                            "api_key_env": "FAKE_KEY",
                            "kind": "colibri",
                            "kv_slots": 3,
                        },
                        "a": {
                            "model": "openai/model-a",
                            "api_base": a_up.base,
                            "api_key_env": "FAKE_KEY",
                        },
                    },
                    "tiers": {
                        "to_c": {"router": "random", "threshold": 0.0, "strong": "c", "weak": "a"},
                        "to_a": {"router": "random", "threshold": 0.0, "strong": "a", "weak": "c"},
                        "default": {"strong": "to_a", "weak": "to_c"},
                    },
                }
            ),
            encoding="utf-8",
        )

        ROUTER_CLS["random"] = _InProcRandomRouter
        sys.argv = ["x", "--config", str(config_path), "--routers", "random"]
        server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))

        rl_logger.addHandler(logs)
        rl_logger.setLevel(logging.DEBUG)

        buf = io.StringIO()
        with TestClient(server.app) as client:
            server.CONTROLLER.cache.config.enabled = False
            server.CONTROLLER.resilience.config.max_retries = 0
            server.CONTROLLER.resilience.config.timeout_ms = 600_000

            def post(model, headers=None, **req_body):
                return client.post(
                    "/v1/chat/completions",
                    headers=headers or {},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "SECRET-PROMPT"}],
                        **req_body,
                    },
                )

            ns = {
                "__builtins__": __builtins__,
                "json": json,
                "logging": logging,
                "sys": sys,
                "C": c_up,
                "A": a_up,
                "server": server,
                "TestClient": TestClient,
                "client": client,
                "logs": logs,
                "post": post,
            }
            with contextlib.redirect_stdout(buf):
                exec(compile(body.strip("\n"), "<colibri-case>", "exec"), ns)

        return json.loads(buf.getvalue().strip().splitlines()[-1])
    finally:
        rl_logger.removeHandler(logs)
        rl_logger.setLevel(old_log_level)
        for up in upstreams:
            up.server.shutdown()
            up.server.server_close()
        if old_app is _MISSING:
            server.__dict__.pop("app", None)
        else:
            server.app = old_app
        if old_random is _MISSING:
            ROUTER_CLS.pop("random", None)
        else:
            ROUTER_CLS["random"] = old_random
        sys.argv = old_argv
        os.chdir(old_cwd)
        os.environ.clear()
        os.environ.update(old_env)


@pytest.mark.parametrize("stream", ["False", "True"])
def test_hints_reach_colibri_only(tmp_path, stream):
    out = _run(
        tmp_path,
        f"""
r1 = post("to_c", cache_slot=2, x_colibri_ignore_leading_stop=True, stream={stream})
r2 = post("to_a", cache_slot=2, x_colibri_ignore_leading_stop=True, stream={stream})
print(json.dumps({{"s": [r1.status_code, r2.status_code],
                  "c": C.hits[-1][2], "a": A.hits[-1][2], "logs": logs.lines}}))
""",
    )

    assert out["s"] == [200, 200], out
    assert out["c"]["cache_slot"] == 2
    assert out["c"]["x_colibri_ignore_leading_stop"] is True
    assert "cache_slot" not in out["a"]
    assert "x_colibri_ignore_leading_stop" not in out["a"]


def test_hints_dropped_for_other_endpoints_are_logged_by_name_only(tmp_path):
    out = _run(
        tmp_path,
        """
post("to_a", cache_slot=2)
print(json.dumps({"logs": logs.lines}))
""",
    )

    dropped = [line for line in out["logs"] if "cache_slot" in line]
    assert dropped, out["logs"]
    assert not any("SECRET-PROMPT" in line for line in out["logs"])


def test_a_wrong_typed_hint_is_refused_not_forwarded(tmp_path):
    out = _run(
        tmp_path,
        """
r = post("to_c", cache_slot="two")
print(json.dumps({"status": r.status_code, "hits": len(C.hits)}))
""",
    )

    assert out["status"] == 422, out
    assert out["hits"] == 0


@pytest.mark.parametrize("stream", ["False", "True"])
def test_a_session_is_pinned_to_one_slot_within_the_budget(tmp_path, stream):
    out = _run(
        tmp_path,
        f"""
seen = {{}}
for turn in range(3):
    for sid in ["s1", "s2", "s3"]:
        post("to_c", headers={{"x-routellm-session": sid}}, stream={stream})
        seen.setdefault(sid, []).append(C.hits[-1][2].get("cache_slot"))
over = []
for sid in ["s4", "s5", "s6", "s7"]:  # more live sessions than slots
    post("to_c", headers={{"x-routellm-session": sid}}, stream={stream})
    over.append(C.hits[-1][2].get("cache_slot"))
print(json.dumps({{"seen": seen, "over": over}}))
""",
    )

    seen = out["seen"]
    for sid, slots in seen.items():
        assert len(set(slots)) == 1, (sid, out)
    # While the sessions fit the budget each owns a slot.
    assert sorted(v[0] for v in seen.values()) == [0, 1, 2], out
    # Past the budget a slot is reused, never a fourth one made.
    assert set(out["over"]) <= {0, 1, 2}, out


def test_metadata_session_id_pins_like_the_header(tmp_path):
    out = _run(
        tmp_path,
        """
post("to_c", headers={"x-routellm-session": "h"})
post("to_c", metadata={"session_id": "m"})
post("to_c", headers={"x-routellm-session": "h"})
slots = [h[2].get("cache_slot") for h in C.hits]
print(json.dumps(slots))
""",
    )

    assert out[0] == out[2] and out[1] != out[0], out


def test_an_explicit_slot_wins_over_the_session(tmp_path):
    out = _run(
        tmp_path,
        """
post("to_c", headers={"x-routellm-session": "s1"}, cache_slot=9)
post("to_c", headers={"x-routellm-session": "s1"})
print(json.dumps([h[2].get("cache_slot") for h in C.hits]))
""",
    )

    assert out[0] == 9
    assert out[1] in (0, 1, 2)


def test_no_session_and_no_slot_sends_no_slot(tmp_path):
    out = _run(
        tmp_path,
        """
post("to_c")
print(json.dumps(C.hits[-1][2]))
""",
    )

    assert "cache_slot" not in out


def test_the_session_header_is_not_forwarded_upstream(tmp_path):
    out = _run(
        tmp_path,
        """
post("to_c", headers={"x-routellm-session": "s1"})
print(json.dumps({k.lower(): v for k, v in C.hits[-1][1].items()}))
""",
    )

    assert "x-routellm-session" not in out


@pytest.mark.parametrize("stream", ["False", "True"])
def test_queue_wait_header_is_surfaced(tmp_path, stream):
    out = _run(
        tmp_path,
        f"""
r = post("to_c", stream={stream})
r2 = post("to_a", stream={stream})
print(json.dumps({{"c": r.headers.get("x-colibri-queue-wait-ms"),
                  "a": r2.headers.get("x-colibri-queue-wait-ms")}}))
""",
    )

    assert out["c"] == "42", out
    assert out["a"] is None


def test_a_malformed_queue_wait_is_not_forwarded(tmp_path):
    out = _run(
        tmp_path,
        """
C.headers = {"x-colibri-queue-wait-ms": "soon"}
r = post("to_c")
print(json.dumps({"status": r.status_code, "h": r.headers.get("x-colibri-queue-wait-ms")}))
""",
    )

    assert out["status"] == 200 and out["h"] is None, out


def test_queue_wait_is_recorded_on_the_audit_event():
    from routellm.audit import Auditor, AuditRecord

    class Mem:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(dict(event))

        def close(self):
            pass

    sink = Mem()
    record = AuditRecord(request_id="r1", route="chat")
    record.queue_wait_ms = 42
    Auditor(sink, b"k" * 32, enforce=True).emit(record, "served", status=200)

    assert sink.events[0]["routing"]["queue_wait_ms"] == 42


def test_queue_wait_reads_only_a_plain_integer():
    from routellm.kv_slots import queue_wait_ms

    class Res:
        def __init__(self, value):
            self._hidden_params = {
                "additional_headers": {"llm_provider-x-colibri-queue-wait-ms": value}
            }

    assert queue_wait_ms(Res("42")) == 42
    for bad in ("-1", "4.2", "soon", "", "9" * 40, "4\r\nSet-Cookie: x"):
        assert queue_wait_ms(Res(bad)) is None
