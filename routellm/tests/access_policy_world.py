"""Shared world for the access-policy scenario tests.

Each case boots the real app in-process via `create_app` against one
counting fake upstream per endpoint, with a keys file, a class policy
file and the config the case passes in. The case body runs requests
through the in-process test client and emits one JSON object.

Names are generic on purpose: groups `sales`, `hr`, `interns`,
`engineering`, `finance`; service `svc-receipts`.
"""

import hashlib
import json
import logging
import os
import random
import sys
import textwrap
from types import SimpleNamespace

from routellm.routers.base import Router
from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream

_MISSING = object()


class _LogLines(logging.Handler):
    """Collect formatted log records at WARNING and above."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(self.format(record))


class _InProcRandomRouter(Router):
    NO_PARALLEL = True

    def calculate_strong_win_rate(self, prompt):
        return random.random()


def _close_fake(fake: FakeUpstream) -> None:
    close = getattr(fake, "close", None)
    if close is not None:
        close()
    else:
        fake.server.shutdown()
        fake.server.server_close()


def sha(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


#: Bearer keys by principal. A principal stands for a group or a user:
#: the key file maps a key to exactly one principal today.
KEYS = {
    "sales": "sk-sales-0001",
    "hr": "sk-hr-0002",
    "interns": "sk-interns-0003",
    "engineering": "sk-eng-0004",
    "finance": "sk-finance-0005",
    "svc-receipts": "sk-svc-0006",
    "walkin": "sk-walkin-0007",
}
#: A trusted proxy key: clients `alice` and `bob` become principals `proxy/alice`, `proxy/bob`.
PROXY_KEY = "sk-proxy-0008"

#: Credential values the fake upstreams see in `Authorization`.
CRED_ENV = {
    "CRED_OPENAI_MARKETING": "sk-openai-marketing",
    "CRED_OPENAI_MAIN": "sk-openai-main",
    "CRED_OPENROUTER_MAIN": "sk-or-main",
    "CRED_OPENROUTER_EVALS": "sk-or-evals",
    "CRED_LOCAL": "sk-local",
}


def classes(a, c, b=None):
    """Data classes, least to most restrictive. A: local only. C: public.

    `a`, `b`, `c` list the entry tiers of each class.
    """
    return {
        "c": {"treatment": "raw", "reach": ["local", "vpn", "cloud"], "cache": "none", "tiers": c},
        "b": {"treatment": "raw", "reach": ["local", "vpn"], "cache": "none", "tiers": b or a},
        "a": {"treatment": "block", "reach": ["local"], "cache": "none", "tiers": a},
    }


def endpoint(tags, model="openai/model", cred="CRED_LOCAL", **extra):
    """One fake-backed endpoint spec; `cred` names the env var holding its key."""
    spec = {"model": model, "tags": list(tags), "api_key_env": cred}
    spec.update(extra)
    return spec


def tier(strong, weak=None, **extra):
    """A tier with a pinned router; a single leaf serves both sides."""
    return {
        "router": "random",
        "threshold": 0.0,
        "strong": strong,
        "weak": weak or strong,
        **extra,
    }


def routing(policies, rules=(), else_="general", **extra):
    """A `policy_routing:` section keyed on the `project` header.

    `rules` maps a project name to the tier its requests take.
    """
    return {
        "attributes": {"project": {"header": "X-Route-Project"}},
        "key": "project",
        "entry": ["auto"],
        "rules": [{"when": {"project": p}, "tier": t} for p, t in rules],
        "else": else_,
        "policies": policies,
        **extra,
    }


def run(
    tmp_path,
    body,
    *,
    endpoints,
    tiers,
    policy,
    config=None,
    expect_ok=True,
    keys_extra=None,
    groups=None,
    kinds=None,
):
    """Boot the app with this world and run `body`; return its emitted JSON.

    `policy` is a policy-file dict; `config` holds more top-level keys
    (`policy_routing`, `egress_gates`, ...). With `expect_ok=False` a
    result namespace (`returncode`, `stdout`, `stderr`) is returned for
    startup refusals.
    """
    from fastapi.testclient import TestClient

    import routellm.openai_server as server
    from routellm.routers.routers import ROUTER_CLS

    keys = tmp_path / "keys.yaml"
    keys.write_text(
        "keys:\n"
        + "".join(
            f'  - key_sha256: "{sha(k)}"\n    principal: {p}\n'
            + (f"    groups: {json.dumps(groups[p])}\n" if p in (groups or {}) else "")
            + f"    kind: {(kinds or {}).get(p, 'user')}\n"
            for p, k in KEYS.items()
        )
        + f"""  - key_sha256: "{sha(PROXY_KEY)}"
    principal: proxy
    kind: user
    client_header: X-Route-Client
    clients:
      alice: {{}}
      bob: {{}}
"""
        + (keys_extra or "")
    )
    pfile = tmp_path / "policy.json"
    pfile.write_text(json.dumps(policy))
    world = {
        "endpoints": endpoints,
        "tiers": tiers,
        "config": {
            "auth": {"keys_file": str(keys)},
            "policy": str(pfile),
            "audit": audit_section(tmp_path),
            **(config or {}),
        },
    }
    config_path = tmp_path / "config.json"
    keys_map = {**KEYS, "alice": PROXY_KEY, "bob": PROXY_KEY}

    old_env = os.environ.copy()
    old_argv = sys.argv.copy()
    old_cwd = os.getcwd()
    old_app = getattr(server, "app", _MISSING)
    old_policy = server.POLICY
    old_random_router = ROUTER_CLS.get("random", _MISSING)
    fakes: dict[str, FakeUpstream] = {}
    try:
        for name in world["endpoints"]:
            fakes[name] = FakeUpstream(name)
        eps = {
            name: {
                "api_base": fakes[name].base,
                **spec,
                "extra": {"max_retries": 0, **spec.get("extra", {})},
            }
            for name, spec in world["endpoints"].items()
        }
        cfg = {"endpoints": eps, "tiers": world["tiers"], "tag_namespaces": ["provider", "cred"]}
        cfg.update(world["config"])
        config_path.write_text(json.dumps(cfg), encoding="utf-8")

        os.environ["HOME"] = str(tmp_path)
        os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["ROUTELLM_SYSTEM_CONFIG"] = str(config_path)
        os.environ.update(CRED_ENV)
        os.environ.pop("ROUTELLM_CONFIG", None)
        sys.argv = ["x", "--routers", "random"]
        os.chdir(tmp_path)
        ROUTER_CLS["random"] = _InProcRandomRouter

        messages = [{"role": "user", "content": "please read this"}]
        emitted: list = []

        def header(key, **h):
            return {"Authorization": "Bearer " + key, **h}

        def hits():
            return {n: len(f.hits) for n, f in fakes.items() if f.hits}

        def sent(name):
            return [b for _, _, b in fakes[name].hits]

        def auth(name):
            return [
                h.get("Authorization") or h.get("authorization") for _, h, _ in fakes[name].hits
            ]

        def reset():
            for f in fakes.values():
                f.hits.clear()

        def emit(obj):
            emitted.append(json.loads(json.dumps(obj)))

        def run_case():
            server.app = server.create_app(server.ServerSettings.from_args(server.parse_args()))
            with TestClient(server.app, raise_server_exceptions=False) as client:
                server.CONTROLLER.resilience.config.max_retries = 0
                server.CONTROLLER.resilience.config.timeout_ms = 600_000

                def post(who, model, cls="c", project=None, body=None, **hdr):
                    h = header(keys_map[who], **{"X-Data-Class": cls}, **hdr)
                    if who in ("alice", "bob"):
                        h["X-Route-Client"] = who
                    if project:
                        h["X-Route-Project"] = project
                    return client.post(
                        "/v1/chat/completions",
                        headers=h,
                        json={"model": model, "messages": messages, **(body or {})},
                    )

                ns = {
                    "json": json,
                    "os": os,
                    "sys": sys,
                    "FakeUpstream": FakeUpstream,
                    "W": world,
                    "K": keys_map,
                    "fakes": fakes,
                    "server": server,
                    "TestClient": TestClient,
                    "client": client,
                    "MESSAGES": messages,
                    "H": header,
                    "post": post,
                    "hits": hits,
                    "sent": sent,
                    "auth": auth,
                    "reset": reset,
                    "emit": emit,
                }
                exec(compile(textwrap.dedent(body), "<access_policy_world>", "exec"), ns)

        if not expect_ok:
            # The server reports startup warnings through `logging`; a
            # subprocess run saw them on stderr, so collect them the same way.
            logged = _LogLines()
            root = logging.getLogger()
            root.addHandler(logged)
            try:
                run_case()
            except BaseException as exc:
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="\n".join([*logged.lines, f"{type(exc).__name__}: {exc}"]),
                )
            finally:
                root.removeHandler(logged)
            return SimpleNamespace(returncode=0, stdout="", stderr="\n".join(logged.lines))

        run_case()
        assert emitted, "access_policy_world body did not call emit()"
        return emitted[-1]
    finally:
        if old_random_router is _MISSING:
            ROUTER_CLS.pop("random", None)
        else:
            ROUTER_CLS["random"] = old_random_router
        if old_app is _MISSING:
            if hasattr(server, "app"):
                delattr(server, "app")
        else:
            server.app = old_app
        server.POLICY = old_policy
        os.chdir(old_cwd)
        sys.argv = old_argv
        os.environ.clear()
        os.environ.update(old_env)
        for fake in fakes.values():
            _close_fake(fake)


def _local(**extra):
    return endpoint(["local", "jur:ca", "provider:local", "cred:local"], **extra)


def _cloud(provider, cred, env, **extra):
    tags = ["cloud", "jur:us", f"provider:{provider}", f"cred:{cred}"]
    return endpoint(tags, model=f"openai/{provider}-model", cred=env, **extra)


#: One fake upstream behind each name. Provider and credential are tags,
#: the credential's secret is the env var the endpoint reads.
ENDPOINTS = {
    "gen_local": _local(model="openai/gen-local"),
    "ocr_local": _local(model="mistral/ocr-local"),
    "ocr_cloud": _cloud("openai", "main", "CRED_OPENAI_MAIN"),
    "img_mkt": _cloud("openai", "marketing", "CRED_OPENAI_MARKETING"),
    "img_main": _cloud("openai", "main", "CRED_OPENAI_MAIN"),
    "img_hi": _cloud(
        "openai",
        "marketing",
        "CRED_OPENAI_MARKETING",
        extra={"extra_body": {"quality": "high"}},
    ),
    "img_med": _cloud(
        "openai", "main", "CRED_OPENAI_MAIN", extra={"extra_body": {"quality": "medium"}}
    ),
    "or_main": _cloud("openrouter", "or_main", "CRED_OPENROUTER_MAIN"),
    "or_evals": _cloud("openrouter", "evals", "CRED_OPENROUTER_EVALS"),
    "fin_group": _local(extra={"temperature": 0.4}),
    "fin_user": _local(extra={"temperature": 0.2, "max_tokens": 16000}),
}

TIERS = {
    "default": tier("gen_local"),
    "auto": tier("gen_local"),
    "general": tier("gen_local"),
    "ocr": tier("ocr_local"),
    "ocr_ext": tier("ocr_cloud"),
    "img_sales": tier("img_hi"),
    "img_hr": tier("img_med"),
    "img_pair": tier("img_mkt", "img_main"),
    "or_pair": tier("or_evals", "or_main"),
    "or_main_t": tier("or_main"),
    "fin_grp": tier("fin_group"),
    "fin_usr": tier("fin_user"),
}
LOCAL_TIERS = ["default", "auto", "general", "ocr", "fin_grp", "fin_usr"]
CLOUD_TIERS = ["ocr_ext", "img_sales", "img_hr", "img_pair", "or_pair", "or_main_t"]


# --- the `access:` world: real credentials, unit prices, media capabilities ---------------------

#: Declared credentials (top-level `credentials:`); the env var holds each secret.
CREDENTIALS = {
    "openai/marketing": {"api_key_env": "CRED_OPENAI_MARKETING"},
    "openai/main": {"api_key_env": "CRED_OPENAI_MAIN"},
    "openrouter/main": {"api_key_env": "CRED_OPENROUTER_MAIN"},
    "openrouter/evals": {"api_key_env": "CRED_OPENROUTER_EVALS"},
}


def _loc(model, **extra):
    return endpoint(["local", "jur:ca", "provider:local"], model=model, **extra)


def _cld(model, **extra):
    return {"model": model, "tags": ["cloud", "jur:us"], **extra}


#: One fake upstream behind each name. Credentials come from `CREDENTIALS`;
#: media endpoints carry the capability flag and a unit price.
NEXT_ENDPOINTS = {
    "gen_local": _loc("openai/gen-local"),
    "gen_cloud": _cld("openai/gen-cloud", credential="openai/main"),
    "ocr_local": _loc("mistral/ocr-local", capabilities={"ocr": True}, price={"per_page": 0.001}),
    "ocr_cloud": _cld(
        "mistral/ocr-cloud",
        credential="openai/main",
        capabilities={"ocr": True},
        price={"per_page": 0.005},
    ),
    "img_hi": _cld(
        "openai/img-hi",
        credential="openai/marketing",
        capabilities={"image_generation": True},
        price={"per_image": 0.08},
    ),
    "img_med": _cld(
        "openai/img-med",
        credential="openai/main",
        capabilities={"image_generation": True},
        price={"per_image": 0.04},
    ),
    "img_two": _cld(
        "openai/img-two",
        credentials=["openai/marketing", "openai/main"],
        capabilities={"image_generation": True},
        price={"per_image": 0.04},
    ),
    "or_main": _cld("openai/or-main", credential="openrouter/main"),
    "or_evals": _cld("openai/or-evals", credential="openrouter/evals"),
    "chat_cheap": _cld(
        "openai/chat-cheap", credential="openai/main", price={"input": 0.5, "output": 1.0}
    ),
    "chat_dear": _cld(
        "openai/chat-dear", credential="openai/main", price={"input": 5.0, "output": 15.0}
    ),
}

NEXT_TIERS = {
    "default": tier("gen_local"),
    "general": tier("gen_local"),
    "ocr_local_t": tier("ocr_local"),
    "ocr_cloud_t": tier("ocr_cloud"),
    "chat_cloud": tier("gen_cloud"),
    "cheap_dear": tier("chat_cheap", "chat_dear"),
    "or_pair": tier("or_evals", "or_main"),
}

#: Tiers each class may enter. Class A: local only. Class C: everything.
NEXT_LOCAL = ["default", "general", "ocr_local_t"]
NEXT_ALL = [*NEXT_LOCAL, "ocr_cloud_t", "chat_cloud", "cheap_dear", "or_pair"]

#: Principals the class policy knows; each may reach classes A and C.
NEXT_PRINCIPALS = (*KEYS, "proxy/alice", "proxy/bob")

#: Case-body helpers for the gated media routes (`/v1/images/generations`, `/v1/ocr`).
MEDIA = """
IMG = {"created": 1, "data": [{"b64_json": "AAAA"}]}
OCR = {"model": "m", "pages": [{"index": 0, "markdown": "p"}], "usage_info": {"pages_processed": 1}}
for n in ("img_hi", "img_med", "img_two"):
    fakes[n].native = IMG
for n in ("ocr_local", "ocr_cloud"):
    fakes[n].native = OCR
def img(who, model, cls="c", token=None, **b):
    h = H(token or K[who], **{"X-Data-Class": cls})
    return client.post("/v1/images/generations", headers=h,
                       json={"model": model, "prompt": "a cat", **b})
def ocr(who, model, cls="c", token=None, **b):
    h = H(token or K[who], **{"X-Data-Class": cls})
    return client.post("/v1/ocr", headers=h, json={"model": model, "document":
        {"type": "document_url", "document_url": "http://x.invalid/r.pdf"}, **b})
def chat_as(token, model, cls="c", body=None):
    return client.post("/v1/chat/completions", headers=H(token, **{"X-Data-Class": cls}),
                       json={"model": model, "messages": MESSAGES, **(body or {})})
"""


def access_run(
    tmp_path,
    body,
    access,
    *,
    groups=None,
    kinds=None,
    keys_extra=None,
    config=None,
    endpoints=None,
    principals=None,
    keep_groups=False,
    expect_ok=True,
):
    """Run `body` against the `next` world with this `access:` section.

    The class policy gives classes A and C to every key principal; `access`
    narrows from there. `config` adds top-level keys (`auth`, `quota`, ...).
    A key is given only the `groups` the section defines, so a test is not
    muddied by an undefined name; `keep_groups=True` hands them all to the keys.
    """
    if groups and not keep_groups:
        defined = set((access or {}).get("groups") or ())
        groups = {p: [g for g in gs if g in defined] for p, gs in groups.items()}
        groups = {p: gs for p, gs in groups.items() if gs}
    return run(
        tmp_path,
        MEDIA + body,
        endpoints=endpoints or NEXT_ENDPOINTS,
        tiers=NEXT_TIERS,
        policy={
            "classes": classes(a=NEXT_LOCAL, c=NEXT_ALL),
            "principals": {
                p: {"classes": ["a", "c"]} for p in (*NEXT_PRINCIPALS, *(principals or ()))
            },
        },
        config={"credentials": CREDENTIALS, "access": access, **(config or {})},
        groups=groups,
        kinds=kinds,
        keys_extra=keys_extra,
        expect_ok=expect_ok,
    )
