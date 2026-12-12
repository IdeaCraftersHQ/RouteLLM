"""Shared setup for the `provider_api` estimator tests: hosts, ledgers, the latency stub.

The stub (`SlowAnthropic`) only injects what a recording cannot: a slow
answer, a 5xx, the request's headers. Exact counts and the request's
structure are tested against recorded cassettes
(test_usage_estimate_cassette.py).
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

from routellm import cost
from routellm.endpoints import EndpointRegistry
from routellm.quota import Quota
from routellm.quota_store import QuotaStore, period_key
from routellm.tests.http_server import FakeHTTPServer
from routellm.usage_estimate import UsageEstimation, UsageEstimatorSpec, request_text

PRICE = {"input": 1.0, "output": 2.0}  # USD per 1M tokens
ANSWER = "hello world"  # 2 tokens
ASK = [{"role": "user", "content": "Say hi to the world"}]  # 5 tokens locally


class SlowAnthropic:
    """A loopback `count_tokens` that answers `reply`/`status` after `delay` seconds."""

    def __init__(self, reply=77, status=200, delay=0.0):
        self.calls, outer = [], self
        self.reply, self.status, self.delay = reply, status, delay

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.calls.append((self.path, dict(self.headers), body))
                time.sleep(outer.delay)
                data = json.dumps({"input_tokens": outer.reply}).encode()
                self.send_response(outer.status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = FakeHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def anthropic_host(base, key_env, *, extra=None, model="claude-test", **spec):
    endpoint = {
        "model": f"anthropic/{model}",
        "api_base": base,
        "api_key_env": key_env,
        "price": PRICE,
    }
    if extra:
        endpoint["extra"] = extra
    endpoints = EndpointRegistry.from_config(
        {
            "endpoints": {"a": endpoint},
            "tiers": {"default": {"router": "random", "strong": "a", "weak": "a"}},
        }
    )
    host = SimpleNamespace(endpoints=endpoints, _catalog_records={}, default_model_pair=None)
    host.usage_estimation = UsageEstimation.build(
        "estimate", UsageEstimatorSpec(type="provider_api", **spec), endpoints
    )
    return host


def response(text=ANSWER):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        _hidden_params={
            "routellm_endpoint": "a",
            "routellm_path": [{"tier": "default"}],
            "routellm_cached": False,
        },
    )


class World:
    """A host whose charges go to a ledger and a quota store (user `p`, group `g`)."""

    def __init__(self, host, tmp_path):
        self.host = host
        self.ledger = cost.Ledger()
        self.quota = Quota(QuotaStore(tmp_path / "quota.db"), {}, track_spend=True)
        who = SimpleNamespace(principal="p", groups=("g",), kind="user")
        self.charging = self.quota.charging(
            self.ledger, principal_obj=who, endpoints=host.endpoints
        )

    def charge(self, messages=ASK, tools=None, text=ANSWER):
        return cost.charge_response(
            self.host,
            response(text),
            "p",
            ledger=self.charging,
            input_text=request_text(messages),
            input_body={"messages": messages, "tools": tools},
        )

    def drain(self, timeout=30):
        assert self.host.usage_estimation.drain(timeout), "background counts did not finish"

    def entry(self):
        return self.ledger.snapshot()[("p", "a")]

    def user(self):
        return self.quota.store.usage("p", period_key("month", self.quota.clock()))

    def group(self):
        return self.quota.store.group_usage("g", period_key("month", self.quota.clock()))


def usd(tokens_in, tokens_out):
    return (tokens_in * PRICE["input"] + tokens_out * PRICE["output"]) / 1e6
