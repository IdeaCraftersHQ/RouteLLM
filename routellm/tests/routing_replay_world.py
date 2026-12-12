"""The replay fixture: routing_eval_world's eight prompts with recorded router scores.

Two configs over the same endpoints. A is a two-level tree (`default`: `mf`
at 0.5, strong `big`, weak tier `lower`; `lower`: `sw_ranking` at 0.5, strong
`mid`, weak `small`). B is flat (`default`: `mf` at 0.5, strong `big`, weak
`mid`). The recorded scores are the `mf` and `sw_ranking` columns of the
table below; the picks they imply are `routing_eval_world.A_PICKS` and `B_PICKS`.
"""

import yaml

from routellm.evals.outcomes import OutcomeSet
from routellm.tests.routing_eval_world import make_outcomes

IDS = [f"p{i}" for i in range(1, 9)]
MF = dict(zip(IDS, [0.2, 0.3, 0.8, 0.9, 0.4, 0.1, 0.6, 0.4], strict=True))
SW = dict(zip(IDS, [0.3, 0.7, 0.1, 0.2, 0.6, 0.2, 0.4, 0.9], strict=True))

ENDPOINTS = {
    "big": {"model": "gpt-4o"},
    "mid": {"model": "gpt-4o-mini"},
    "small": {"model": "ollama_chat/qwen3:8b"},
    "alt": {"model": "ollama_chat/qwen3:32b"},
}

CONFIG_A = {
    "endpoints": ENDPOINTS,
    "tiers": {
        "default": {"router": "mf", "threshold": 0.5, "strong": "big", "weak": "lower"},
        "lower": {"router": "sw_ranking", "threshold": 0.5, "strong": "mid", "weak": "small"},
    },
}

CONFIG_B = {
    "endpoints": ENDPOINTS,
    "tiers": {
        "default": {"router": "mf", "threshold": 0.5, "strong": "big", "weak": "mid"},
    },
}


def with_lower_router(config: dict, router: str) -> dict:
    """A copy of config A whose `lower` tier runs `router`."""
    tiers = {name: dict(tier) for name, tier in config["tiers"].items()}
    tiers["lower"]["router"] = router
    return {**config, "tiers": tiers}


def make_scored_outcomes(*, messages: bool = False, scores=("mf", "sw_ranking")) -> OutcomeSet:
    """The eight-prompt set with `scores` columns recorded, and prompt text on request."""
    outcomes = make_outcomes()
    columns = {"mf": MF, "sw_ranking": SW}
    for prompt in outcomes.prompts:
        prompt.scores = {name: columns[name][prompt.prompt_id] for name in scores}
        if messages:
            prompt.messages = [{"role": "user", "content": f"question {prompt.prompt_id}"}]
    return outcomes


def write_config(path, config: dict):
    """Write `config` as YAML at `path` and return the path."""
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
