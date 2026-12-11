"""Selectable provider credentials: declarations, endpoint wiring, facts, walk filtering."""

import asyncio

import pytest
from pydantic import ValidationError

from routellm.config import ConfigError
from routellm.controller import Controller
from routellm.credentials import CredentialFacts, CredentialSpec, endpoint_credential_facts
from routellm.endpoints import Endpoint, EndpointRegistry
from routellm.resilience import ResilienceConfig
from routellm.target_walk import (
    attempt_labels,
    attempts,
    credential_labels,
    endpoint_blocked,
    endpoint_cooling,
    has_allowed_key,
    key_order,
)
from routellm.targets import EndpointKey
from routellm.targets import endpoint_credential_facts as targets_endpoint_credential_facts
from routellm.tests.fake_upstream import FakeUpstream

NOW = 1_800_000_000.0
MESSAGES = [{"role": "user", "content": "hi"}]
SECRET_MKT = "-".join(["val", "mkt", "41f8e2"])
SECRET_ENG = "-".join(["val", "eng", "98c3a1"])
SECRET_SPARE = "-".join(["val", "spare", "10d7b5"])
MKT, ENG = "openai/marketing", "openai/eng"
TWO_CREDS = {MKT: {"api_key_env": "CRED_OPENAI_MKT"}, ENG: {"api_key_env": "CRED_OPENAI_ENG"}}


class _FakeResilience:
    def __init__(self, cooling: dict[str, float] | None = None):
        self._cooling = dict(cooling or {})
        self.cb_map: dict[str, object] = {}

    def cooling(self, name: str) -> float | None:
        return self._cooling.get(name)


class _FakeHost:
    def __init__(self, registry: EndpointRegistry, resilience: _FakeResilience, draw: float = 0.0):
        self.endpoints = registry
        self.resilience = resilience
        self.pick_random = lambda: draw

    def _cooling_skip(self, name: str, walk: list[dict]) -> bool:
        if (until := self.resilience.cooling(name)) is None:
            return False
        walk.append({"endpoint": name, "outcome": "cooling", "until": until})
        return True


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("CRED_OPENAI_MKT", SECRET_MKT)
    monkeypatch.setenv("CRED_OPENAI_ENG", SECRET_ENG)
    monkeypatch.setenv("CRED_SPARE", SECRET_SPARE)


def _reg(**config) -> EndpointRegistry:
    return EndpointRegistry.from_config(config)


def _cspec(cid: str = MKT, **kw) -> CredentialSpec:
    kw.setdefault("api_key_env", "CRED_OPENAI_MKT")
    return CredentialSpec(id=cid, **kw)


# --- top-level credentials: section -----------------------------------------------------------


def test_credential_spec_derives_provider_and_accepts_bare_ids():
    spec = _cspec(tags=["team:sales"], weight=3)
    assert (spec.provider, spec.api_key_env, spec.tags, spec.weight) == (
        "openai",
        "CRED_OPENAI_MKT",
        ("team:sales",),
        3,
    )
    assert _cspec(provider="openai").provider == "openai"
    assert _cspec("marketing", provider="openai").provider == "openai"
    assert _cspec("marketing-1.prod").provider is None
    with pytest.raises(ValidationError, match="provider"):
        _cspec(provider="anthropic")


@pytest.mark.parametrize(
    "bad_id",
    ["", " ", "/marketing", "openai/", "a/b/c", "openai/bad key", "openai/a:b", "openai/a#b"],
)
def test_credential_spec_refuses_invalid_ids(bad_id):
    with pytest.raises(ValidationError):
        _cspec(bad_id)


@pytest.mark.parametrize("secret_field", ["api_key", "key", "secret", "token"])
def test_credential_spec_refuses_clear_text_secret_fields(secret_field):
    with pytest.raises(ValidationError) as exc:
        _cspec(**{secret_field: SECRET_MKT})
    assert "api_key_env" in str(exc.value) and SECRET_MKT not in str(exc.value)


def test_credential_spec_refuses_unknown_keys_and_bad_values():
    with pytest.raises(ValidationError, match=r"unknown key 'wieght' \(did you mean 'weight'\?\)"):
        _cspec(wieght=2)
    bad_cases = (
        {"api_key_env": " "},
        {"weight": 0},
        {"weight": -1},
        {"weight": True},
        {"weight": float("inf")},
        {"provider": " "},
    )
    for bad in bad_cases:
        with pytest.raises(ValidationError):
            _cspec(**bad)


def test_registry_from_config_stores_credentials_and_validates_shape():
    reg = _reg(
        tag_namespaces=["team"],
        credentials={MKT: {"api_key_env": "CRED_OPENAI_MKT", "tags": ["team:sales"], "weight": 2}},
        endpoints={"chat": {"model": "openai/gpt-4o", "credential": MKT}},
    )
    assert set(reg.credentials) == {MKT}
    cred = reg.get_credential(MKT)
    assert cred.provider == "openai" and cred.weight == 2
    with pytest.raises(KeyError, match=MKT):
        reg.get_credential("openai/missing")
    with pytest.raises(ConfigError, match=r"`credentials:`"):
        _reg(credentials=[MKT])
    with pytest.raises(ConfigError, match=r"`credentials.openai/marketing`"):
        _reg(credentials={MKT: "CRED_OPENAI_MKT"})


def test_credential_tags_are_checked_against_governance_namespaces():
    creds = {MKT: {"api_key_env": "CRED_OPENAI_MKT", "tags": ["team:sales"]}}
    with pytest.raises(ValueError, match=r"team:sales.*tag_namespaces"):
        _reg(credentials=creds, endpoints={})
    reg = _reg(credentials=creds, endpoints={}, tag_namespaces=["team"])
    assert reg.get_credential(MKT).tags == ("team:sales",)


# --- Endpoint & EndpointKey credential references ---------------------------------------------


def test_endpoint_key_accepts_credential_provider_tags_and_sanitizes_name():
    key = EndpointKey(credential="openai/mkt-1.prod", tags=["team:sales"])
    assert (key.name, key.provider, key.credential, key.tags, key.api_key_env) == (
        "openai_mkt_1_prod",
        "openai",
        "openai/mkt-1.prod",
        ("team:sales",),
        None,
    )
    assert EndpointKey(name="mkt", credential=MKT).name == "mkt"


def test_endpoint_key_refuses_both_credential_and_api_key_env_and_secrets():
    with pytest.raises(ValidationError, match="credential"):
        EndpointKey(credential=MKT, api_key_env="CRED_OPENAI_MKT")
    for field in ("api_key", "key", "secret", "token"):
        with pytest.raises(ValidationError) as exc:
            EndpointKey(api_key_env="CRED_OPENAI_MKT", **{field: SECRET_MKT})
        assert "api_key_env" in str(exc.value) and SECRET_MKT not in str(exc.value)


def test_single_credential_endpoint_resolves_env_base_and_tags():
    reg = _reg(
        tag_namespaces=["team"],
        credentials={
            MKT: {
                "api_key_env": "CRED_OPENAI_MKT",
                "api_base": "http://127.0.0.1:9001/v1",
                "tags": ["local", "team:sales"],
            }
        },
        endpoints={
            "chat": {"model": "openai/gpt-4o", "credential": MKT, "tags": ["fast", "team:sales"]},
            "override": {
                "model": "openai/gpt-4o",
                "credential": MKT,
                "api_base": "http://127.0.0.1:9002/v1",
            },
        },
    )
    chat = reg.get("chat")
    assert (chat.credential, chat.api_key_env, chat.api_base) == (
        MKT,
        "CRED_OPENAI_MKT",
        "http://127.0.0.1:9001/v1",
    )
    assert chat.tags == ["fast", "team:sales", "local"]
    assert chat.credentials(None, None) == ("http://127.0.0.1:9001/v1", SECRET_MKT)
    assert reg.get("override").credentials(None, None) == ("http://127.0.0.1:9002/v1", SECRET_MKT)


def test_credentials_shorthand_and_keys_credential_resolution():
    reg = _reg(
        tag_namespaces=["team", "env"],
        credentials={
            MKT: {
                "api_key_env": "CRED_OPENAI_MKT",
                "api_base": "http://127.0.0.1:9101/v1",
                "tags": ["team:sales"],
                "weight": 3,
            },
            ENG: {
                "api_key_env": "CRED_OPENAI_ENG",
                "api_base": "http://127.0.0.1:9102/v1",
                "tags": ["team:eng"],
                "weight": 2,
            },
        },
        endpoints={
            "pool": {"model": "openai/gpt-4o", "credentials": [MKT, ENG]},
            "custom": {
                "model": "openai/gpt-4o",
                "keys": [
                    {"name": "mkt", "credential": MKT, "weight": 5, "tags": ["env:prod"]},
                    {"name": "spare", "api_key_env": "CRED_SPARE"},
                ],
            },
        },
    )
    pool = reg.get("pool")
    assert [(k.name, k.credential, k.weight, k.tags) for k in pool.keys] == [
        ("openai_marketing", MKT, 3, ("team:sales",)),
        ("openai_eng", ENG, 2, ("team:eng",)),
    ]
    assert pool.credentials(None, None, "openai_marketing") == (
        "http://127.0.0.1:9101/v1",
        SECRET_MKT,
    )
    assert pool.credentials(None, None, "openai_eng") == ("http://127.0.0.1:9102/v1", SECRET_ENG)

    custom = reg.get("custom")
    assert custom.keys[0].weight == 5 and custom.keys[0].tags == ("env:prod", "team:sales")
    assert custom.credentials(None, None, "mkt") == ("http://127.0.0.1:9101/v1", SECRET_MKT)
    assert custom.credentials("http://127.0.0.1:9199/v1", None, "spare") == (
        "http://127.0.0.1:9199/v1",
        SECRET_SPARE,
    )


@pytest.mark.parametrize(
    "bad_ep",
    [
        {"model": "openai/m", "credential": MKT, "api_key_env": "CRED_SPARE"},
        {"model": "openai/m", "credential": MKT, "keys": [{"api_key_env": "CRED_SPARE"}]},
        {"model": "openai/m", "credential": MKT, "credentials": [MKT]},
        {"model": "openai/m", "credentials": [MKT], "api_key_env": "CRED_SPARE"},
        {"model": "openai/m", "credentials": [MKT], "keys": [{"api_key_env": "CRED_SPARE"}]},
        {"model": "openai/m", "credentials": []},
    ],
)
def test_endpoint_credential_mutual_exclusivity_is_enforced(bad_ep):
    with pytest.raises(ValueError, match="chat"):
        _reg(credentials=TWO_CREDS, endpoints={"chat": bad_ep})


@pytest.mark.parametrize(
    "ep_spec",
    [
        {"model": "openai/m", "credential": "openai/ghost"},
        {"model": "openai/m", "credentials": ["openai/ghost"]},
        {"model": "openai/m", "keys": [{"credential": "openai/ghost"}]},
    ],
)
def test_unknown_credential_reference_fails_naming_endpoint_and_id(ep_spec):
    with pytest.raises(ValueError) as exc:
        _reg(credentials=TWO_CREDS, endpoints={"chat": ep_spec})
    assert "chat" in str(exc.value) and "openai/ghost" in str(exc.value)


def test_payable_endpoint_refuses_credential_with_per_key_base():
    creds = {MKT: {"api_key_env": "CRED_OPENAI_MKT", "api_base": "https://other.example/v1"}}
    ep = {
        "model": "openai/m",
        "pay": True,
        "api_base": "https://m.example/v1",
        "credentials": [MKT],
    }
    with pytest.raises(ValueError, match="pay: true"):
        _reg(credentials=creds, endpoints={"metered": ep})


# --- endpoint_credential_facts ----------------------------------------------------------------


def test_endpoint_credential_facts_provider_precedence_and_export():
    assert targets_endpoint_credential_facts is endpoint_credential_facts
    ep = Endpoint(
        name="chat",
        model="openai/gpt-4o",
        tags=["cloud", "provider:anthropic"],
        extra={"custom_llm_provider": "azure"},
        keys=[
            {"name": "k_explicit", "api_key_env": "CRED_OPENAI_MKT", "provider": "vertex"},
            {"name": "k_tag", "api_key_env": "CRED_OPENAI_ENG", "tags": ["provider:bedrock"]},
            {"name": "k_ep_tag", "api_key_env": "CRED_SPARE"},
        ],
    )
    assert endpoint_credential_facts(ep, ep.keys[0]) == CredentialFacts(
        provider="vertex",
        credential="vertex/k_explicit",
        aliases=frozenset({"vertex/k_explicit", "k_explicit"}),
        tags=frozenset({"cloud", "provider:anthropic"}),
    )
    f1 = endpoint_credential_facts(ep, ep.keys[1])
    assert f1.provider == "bedrock" and "provider:bedrock" in f1.tags
    assert endpoint_credential_facts(ep, ep.keys[2]).provider == "anthropic"
    ep_custom = Endpoint(name="c", model="openai/gpt-4o", extra={"custom_llm_provider": "azure"})
    assert endpoint_credential_facts(ep_custom).provider == "azure"
    assert endpoint_credential_facts(Endpoint(name="m", model="openai/gpt-4o")).provider == "openai"
    bare = endpoint_credential_facts(Endpoint(name="b", model="gpt-4o"))
    assert bare.provider is None and bare.credential is None and bare.aliases == frozenset()


def test_endpoint_credential_facts_credential_precedence_and_aliases():
    reg = _reg(
        tag_namespaces=["cred", "team"],
        credentials={
            MKT: {"api_key_env": "CRED_OPENAI_MKT", "tags": ["team:sales"]},
            "bare_cred": {"provider": "openai", "api_key_env": "CRED_OPENAI_ENG"},
        },
        endpoints={
            "single_cred": {"model": "gpt-4o", "credential": MKT},
            "single_bare": {"model": "gpt-4o", "credential": "bare_cred"},
            "tagged_only": {"model": "openai/gpt-4o", "tags": ["cred:growth"]},
            "tagged_full": {"model": "openai/gpt-4o", "tags": ["cred:azure/growth"]},
            "multi": {
                "model": "openai/gpt-4o",
                "keys": [
                    {"name": "mkt", "credential": MKT},
                    {"name": "tagk", "api_key_env": "CRED_SPARE", "tags": ["cred:ops"]},
                    {"name": "plain", "api_key_env": "CRED_OPENAI_ENG"},
                ],
            },
        },
    )
    f_single = endpoint_credential_facts(reg.get("single_cred"))
    assert (f_single.provider, f_single.credential, f_single.aliases) == (
        "openai",
        MKT,
        frozenset({MKT}),
    )
    assert "team:sales" in f_single.tags
    f_bare = endpoint_credential_facts(reg.get("single_bare"))
    assert f_bare.provider == "openai" and f_bare.credential == "bare_cred"
    assert endpoint_credential_facts(reg.get("tagged_only")).aliases == frozenset(
        {"openai/growth", "growth"}
    )
    assert endpoint_credential_facts(reg.get("tagged_full")).credential == "azure/growth"

    multi = reg.get("multi")
    assert endpoint_credential_facts(multi, multi.keys[0]).aliases == frozenset(
        {MKT, "openai/mkt", "mkt"}
    )
    assert endpoint_credential_facts(multi, multi.keys[1]).aliases == frozenset(
        {"openai/ops", "ops", "openai/tagk", "tagk"}
    )
    assert endpoint_credential_facts(multi, multi.keys[2]).aliases == frozenset(
        {"openai/plain", "plain"}
    )
    raw = endpoint_credential_facts(reg.resolve("openai/gpt-4o-mini"))
    assert raw.provider == "openai" and raw.credential is None


# --- target_walk filtering and labels ---------------------------------------------------------


def test_key_order_filters_denied_keys_before_draw_prefer_and_cooling():
    keys = [
        EndpointKey(name="mkt", api_key_env="CRED_OPENAI_MKT", weight=100),
        EndpointKey(name="eng", api_key_env="CRED_OPENAI_ENG", weight=1),
    ]
    res = _FakeResilience(cooling={"chat#mkt": NOW + 60})
    ordered = key_order(
        res, "chat", keys, lambda: 0.0, prefer="mkt", key_allowed=lambda _ep, k: k.name != "mkt"
    )
    assert [k.name for k in ordered] == ["eng"]
    assert key_order(res, "chat", keys, lambda: 0.0, key_allowed=lambda _ep, _k: False) == []
    assert [k.name for k in key_order(res, "chat", keys, lambda: 0.0)] == ["eng", "mkt"]


def test_has_allowed_key_and_cooling_respect_key_allowed():
    reg = _reg(
        credentials=TWO_CREDS,
        endpoints={
            "single": {"model": "openai/gpt-4o", "credential": MKT},
            "multi": {"model": "openai/gpt-4o", "credentials": [MKT, ENG]},
        },
    )
    only_mkt = lambda _ep, k: k.credential == MKT  # noqa: E731
    only_eng = lambda _ep, k: k.credential == ENG  # noqa: E731

    assert has_allowed_key(reg, "single", lambda _ep, _k: False) is True
    assert has_allowed_key(reg, "multi", None) is True
    assert has_allowed_key(reg, "multi", only_eng) is True
    assert has_allowed_key(reg, "multi", lambda _ep, _k: False) is False

    res = _FakeResilience(cooling={"multi#openai_marketing": NOW + 30})
    assert endpoint_cooling(res, reg, "multi") is None
    assert endpoint_cooling(res, reg, "multi", key_allowed=only_mkt) == NOW + 30
    assert endpoint_cooling(res, reg, "multi", key_allowed=only_eng) is None
    assert endpoint_blocked(res, reg, "multi", key_allowed=only_mkt) == "cooling"
    assert endpoint_blocked(res, reg, "multi", key_allowed=only_eng) is None


def test_attempts_skips_denied_keys_without_false_cooling():
    reg = _reg(
        credentials=TWO_CREDS,
        endpoints={
            "chat": {"model": "openai/gpt-4o", "credentials": [MKT, ENG]},
            "spare": {"model": "openai/gpt-4o", "api_key_env": "CRED_SPARE"},
        },
    )
    host = _FakeHost(reg, _FakeResilience(cooling={"chat#openai_marketing": NOW + 60}))
    walk: list[dict] = []
    labels = attempt_labels(reg, [])
    seen = list(
        attempts(
            host, ["chat", "spare"], walk, labels, key_allowed=lambda _ep, k: k.credential != MKT
        )
    )
    assert seen == [("chat", "openai_eng"), ("spare", None)] and walk == []
    all_denied = list(
        attempts(host, ["chat", "spare"], walk, labels, key_allowed=lambda _ep, _k: False)
    )
    assert all_denied == [("spare", None)] and walk == []


def test_credential_labels_only_added_when_credential_explicitly_configured():
    reg = _reg(
        tag_namespaces=["cred"],
        credentials={MKT: {"api_key_env": "CRED_OPENAI_MKT"}},
        endpoints={
            "plain_keys": {
                "model": "openai/gpt-4o",
                "keys": [{"name": "ka", "api_key_env": "CRED_OPENAI_MKT"}],
            },
            "explicit_cred": {"model": "openai/gpt-4o", "credentials": [MKT]},
            "single_cred": {"model": "openai/gpt-4o", "credential": MKT},
            "tagged_cred": {"model": "openai/gpt-4o", "tags": ["cred:growth"]},
        },
    )
    labels = attempt_labels(reg, [])
    assert credential_labels(reg, "plain_keys", "ka") == {}
    assert labels("plain_keys", "ka") == {"key": "ka"}
    want = {"provider": "openai", "credential": MKT}
    assert credential_labels(reg, "explicit_cred", "openai_marketing") == want
    assert labels("explicit_cred", "openai_marketing") == {"key": "openai_marketing", **want}
    assert labels("single_cred", None) == want
    assert labels("tagged_cred", None) == {"provider": "openai", "credential": "openai/growth"}


def test_controller_rotates_declared_credentials_and_records_labels():
    mkt, eng, spare = FakeUpstream("M", "429"), FakeUpstream("E", "ok"), FakeUpstream("S", "ok")
    mkt.retry_after = "30"
    tier = {"router": "random", "threshold": 0.0, "strong": "spare", "weak": "cloud"}
    controller = Controller(
        routers=["random"],
        endpoints=_reg(
            credentials={
                MKT: {"api_key_env": "CRED_OPENAI_MKT", "api_base": mkt.base},
                ENG: {"api_key_env": "CRED_OPENAI_ENG", "api_base": eng.base},
            },
            endpoints={
                "cloud": {"model": "openai/m", "credentials": [MKT, ENG]},
                "spare": {"model": "openai/m", "api_base": spare.base, "api_key_env": "CRED_SPARE"},
            },
            tiers={"default": tier},
        ),
        default_router="random",
        default_threshold=0.0,
        resilience_config=ResilienceConfig(
            rate_limit_cooldown=True, max_retries=0, initial_backoff_ms=1
        ),
        progress_bar=False,
    )
    controller.cache.config.enabled = False
    controller.resilience.clock = lambda: NOW
    controller.pick_random = lambda: 0.0

    res = asyncio.run(controller.acompletion(model="default", messages=MESSAGES))
    assert res.choices[0].message.content == "hello from E"
    assert (len(mkt.hits), len(eng.hits), len(spare.hits)) == (1, 1, 0)
    walk = res._hidden_params["routellm_path"][-1]["walk"]
    assert [
        (w["endpoint"], w.get("credential"), w.get("provider"), w["outcome"]) for w in walk
    ] == [("cloud", MKT, "openai", "failed"), ("cloud", ENG, "openai", "served")]
    assert SECRET_MKT not in str(walk) and SECRET_ENG not in str(walk)
