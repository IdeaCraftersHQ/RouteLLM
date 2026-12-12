"""The eval CLI runs to its end: sweep, plot, metrics table.

`routellm/evals/evaluate.py` is a script. Everything after its helpers
sits under `if __name__ == "__main__"`, and it imports matplotlib and
psutil, which only the `eval` extra installs. So it is run here the way
`python -m` runs it, through `runpy`, over stand-ins for those two
modules, for the controller and for the benchmark.

Nothing is routed, called or drawn. What is under test is that the
script's own steps hand each other what the next one reads.
"""

import random
import runpy
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

from routellm.routers.routers import ROUTER_CLS  # the table the script reads
from routellm.types import ModelPair

STRONG, WEAK = "strong-model", "weak-model"

#: A router name for the branch every router but `random` takes. The
#: suite's router table carries `random` alone.
LEARNED = "learned"


class _Controller:
    """Holds the routers and the pair, which is all the script reads."""

    def __init__(self, routers, strong_model, weak_model, **_):
        self.routers = routers
        self.model_pair = ModelPair(strong=strong_model, weak=weak_model)


class _Benchmark:
    """Three sweep points, from every call strong to every call weak."""

    def __init__(self, routed_pair, overwrite_cache):
        self.routed_pair = routed_pair

    def evaluate(self, controller, router, num_results, overwrite_router_cache):
        pair = self.routed_pair
        yield 0.0, 0.9, {pair.strong: 10, pair.weak: 0}, 10
        yield 0.5, 0.7, {pair.strong: 5, pair.weak: 5}, 10
        yield 1.0, 0.5, {pair.strong: 0, pair.weak: 10}, 10

    def get_model_accuracy(self, model):
        return {STRONG: 0.9, WEAK: 0.5}[model]


@pytest.fixture
def pyplot(monkeypatch):
    """Stand in for the `eval` extra's modules; return the fake pyplot."""
    plt = mock.MagicMock(name="matplotlib.pyplot")
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.pyplot = plt
    psutil = types.ModuleType("psutil")
    psutil.cpu_count = lambda logical=True: 1

    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    return plt


@pytest.fixture
def run_cli(monkeypatch, tmp_path, pyplot):
    """Return a function running the script for one router."""
    monkeypatch.setattr("routellm.controller.Controller", _Controller)
    monkeypatch.setattr("routellm.evals.benchmarks.GSM8K", _Benchmark)
    monkeypatch.setattr(
        "routellm.config.load_config", lambda explicit=None: SimpleNamespace(data={})
    )
    # The fake controller never builds a router, so the class is unused.
    monkeypatch.setitem(ROUTER_CLS, LEARNED, object)
    # The script sets this and reseeds `random`; neither may outlive it.
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    seeded = random.getstate()

    def run(router):
        argv = ["evaluate", "--routers", router, "--benchmark", "gsm8k"]
        argv += ["--output", str(tmp_path), "--random-iters", "1"]
        argv += ["--strong-model", STRONG, "--weak-model", WEAK]
        monkeypatch.setattr(sys, "argv", argv)
        runpy.run_module("routellm.evals.evaluate", run_name="__main__")

    yield run
    random.setstate(seeded)


@pytest.mark.parametrize("router", ["random", LEARNED])
def test_the_cli_reaches_the_plot_and_the_metrics_table(router, run_cli, pyplot, tmp_path, capsys):
    """Regression: the run died after the sweep, before any result.

    The script handed `generate_results` the strong model's name where
    it reads a pair's `.weak` and `.strong`, so every run ended in an
    attribute error with the plot unsaved and the metrics unprinted.
    `random` and a learned router take different branches through the
    sweep and meet at that call.
    """
    run_cli(router)

    out = capsys.readouterr().out
    assert f"{WEAK} score: 0.5" in out
    assert f"{STRONG} score: 0.9" in out
    assert "Metrics:" in out
    pyplot.savefig.assert_called_once_with(f"{tmp_path}/gsm8k.png", bbox_inches="tight")


def test_the_cli_runs_where_numpy_has_only_the_old_area_function(run_cli, monkeypatch, capsys):
    """NumPy 1.x has `trapz` and no `trapezoid`; later ones the reverse.

    The first case above runs on whichever NumPy is installed. This one
    presents the other naming, so a fix for one cannot break the other.
    """
    import numpy as np

    area = getattr(np, "trapezoid", None) or np.trapz
    monkeypatch.setattr(np, "trapz", area, raising=False)
    monkeypatch.delattr(np, "trapezoid", raising=False)

    run_cli("random")

    assert "Metrics:" in capsys.readouterr().out
