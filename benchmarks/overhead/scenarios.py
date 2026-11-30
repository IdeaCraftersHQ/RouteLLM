"""The benchmark scenarios: one minimal generated config each.

Every scenario routes to two endpoints, `a` and `b`, that both point at
the same fake upstream, so whichever side a router picks the upstream
work is identical. Feature scenarios add one section on top of the
`random` baseline, so the difference from `random` is that feature's
cost.
"""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

#: The constant-score router `gateway.py` registers.
CONSTANT_ROUTER = "bench_constant"
#: Variable the generated endpoints read their (fake) key from.
UPSTREAM_KEY_ENV = "BENCH_UPSTREAM_KEY"
#: The caller key the auth scenarios send; only its hash is written to disk.
CALLER_KEY = "-".join(["bench", "caller", "0001"])
SESSION_HEADER = "X-RouteLLM-Session"

MF_CHECKPOINT = "routellm/mf_gpt4_augmented"
BERT_CHECKPOINT = "routellm/bert_gpt4_augmented"


@dataclass(frozen=True)
class Built:
    """A scenario made concrete: the config to serve and what each request carries."""

    config: dict
    headers: dict
    session_per_worker: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    summary: str
    routers: tuple[str, ...]
    build: Callable[[Path, str], Built]
    stream: bool = True
    needs_ml: bool = False


def _endpoint(model: str, base: str) -> dict:
    return {
        "model": f"openai/{model}",
        "api_base": base,
        "api_key_env": UPSTREAM_KEY_ENV,
        "tags": ["local", "jur:ca"],
        "extra": {"max_retries": 0},
    }


def _base(base: str, router: str = "random", threshold: float = 0.5, **sections) -> dict:
    config = {
        "endpoints": {"a": _endpoint("bench-a", base), "b": _endpoint("bench-b", base)},
        "tiers": {
            "default": {"router": router, "threshold": threshold, "strong": "a", "weak": "b"}
        },
    }
    config.update(sections)
    return config


def _private(path: Path, text: str) -> str:
    path.write_text(text)
    os.chmod(path, 0o600)
    return str(path)


def _auth_audit(workdir: Path) -> tuple[dict, dict]:
    digest = hashlib.sha256(CALLER_KEY.encode()).hexdigest()
    keys = _private(
        workdir / "keys.yaml", f'keys:\n  - key_sha256: "{digest}"\n    principal: bench\n'
    )
    hmac_key = _private(workdir / "audit.key", "bench-audit-hmac-key-0123456789")
    sections = {
        "auth": {"keys_file": keys},
        "audit": {
            "sink": "file",
            "path": str(workdir / "audit" / "audit.jsonl"),
            "hmac_key_file": hmac_key,
        },
    }
    return sections, {"Authorization": f"Bearer {CALLER_KEY}"}


def _random(_workdir: Path, base: str) -> Built:
    return Built(_base(base), {})


def _constant(_workdir: Path, base: str) -> Built:
    return Built(_base(base, router=CONSTANT_ROUTER), {})


def _nested(_workdir: Path, base: str) -> Built:
    config = _base(base, router=CONSTANT_ROUTER)
    config["tiers"] = {
        "default": {"router": CONSTANT_ROUTER, "threshold": 0.5, "strong": "inner", "weak": "b"},
        "inner": {"router": CONSTANT_ROUTER, "threshold": 0.5, "strong": "a", "weak": "b"},
    }
    return Built(config, {})


def _cache(workdir: Path, base: str) -> Built:
    cache = {"enabled": True, "db_path": str(workdir / "cache.db")}
    return Built(_base(base, cache=cache), {})


def _auth(workdir: Path, base: str) -> Built:
    sections, headers = _auth_audit(workdir)
    return Built(_base(base, **sections), headers)


def _policy(workdir: Path, base: str) -> Built:
    sections, headers = _auth_audit(workdir)
    policy = {
        "default_class": "bench",
        "classes": {
            "bench": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]},
        },
        "principals": {"bench": {"classes": ["bench"]}},
    }
    sections["policy"] = _private(workdir / "policy.json", json.dumps(policy))
    return Built(_base(base, **sections), headers)


def _metrics(_workdir: Path, base: str) -> Built:
    return Built(_base(base, metrics={"enabled": True}), {})


def _telemetry(_workdir: Path, base: str) -> Built:
    telemetry = {"enabled": True, "endpoint": f"{base}/traces", "sample_ratio": 1.0}
    return Built(_base(base, telemetry=telemetry), {})


def _affinity(_workdir: Path, base: str) -> Built:
    return Built(_base(base, session_affinity={"enabled": True}), {}, session_per_worker=True)


def _mf(_workdir: Path, base: str) -> Built:
    config = _base(base, router="mf", mf={"checkpoint_path": MF_CHECKPOINT})
    config["endpoints"]["embedding"] = _endpoint("bench-embed", base)
    return Built(config, {})


def _bert(_workdir: Path, base: str) -> Built:
    return Built(_base(base, router="bert", bert={"checkpoint_path": BERT_CHECKPOINT}), {})


SCENARIOS = {
    s.name: s
    for s in (
        Scenario("random", "baseline pipeline, `random` router", ("random",), _random),
        Scenario(
            "constant",
            "constant-score router registered with `register_router`",
            (CONSTANT_ROUTER,),
            _constant,
        ),
        Scenario("nested", "two-level nested tier, constant router", (CONSTANT_ROUTER,), _nested),
        Scenario("cache_hit", "response cache, every request a hit", ("random",), _cache, False),
        Scenario("auth_audit", "`auth:` and `audit:` (file sink) on", ("random",), _auth),
        Scenario("policy", "`auth:`, `audit:` and a one-class policy file", ("random",), _policy),
        Scenario("metrics", "`metrics.enabled`", ("random",), _metrics),
        Scenario(
            "telemetry", "`telemetry.enabled`, OTLP to a no-op collector", ("random",), _telemetry
        ),
        Scenario("session_affinity", "`session_affinity.enabled`", ("random",), _affinity),
        Scenario("mf", "trained `mf` router, fake embedding endpoint", ("mf",), _mf, needs_ml=True),
        Scenario("bert", "trained `bert` router", ("bert",), _bert, needs_ml=True),
    )
}
DEFAULT_SCENARIOS = tuple(SCENARIOS)
