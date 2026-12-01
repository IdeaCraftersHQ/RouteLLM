"""One environment variable holds the wallet key, for the server and the library.

The server's `--wallet-key-env` default and the x402 adapter's own
fallback used to name different variables, so a key exported for one
was invisible to the other. Both now resolve `WALLET_KEY_ENV`, and the
old server name configures nothing.

The key below is a dummy; no test prints a key.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from routellm.payment import WALLET_KEY_ENV
from routellm.tests.subproc import SUBPROCESS_TIMEOUT

TEST_KEY = "0x" + "11" * 32
RETIRED = "ROUTELLM_WALLET_KEY"
REPO_ROOT = Path(__file__).resolve().parents[3]

# A started server needs something to route into: a `default` tier.
CONFIG = {
    "endpoints": {
        "paid": {"model": "gpt-4o", "api_base": "https://paid.example.com/v1", "pay": True},
        "other": {"model": "gpt-4o-mini", "api_base": "https://other.example.com/v1"},
    },
    "tiers": {"default": {"router": "random", "strong": "paid", "weak": "other"}},
}


def test_the_variable_is_the_explicit_name():
    assert WALLET_KEY_ENV == "ROUTELLM_WALLET_PRIVATE_KEY"


def test_server_defaults_name_the_library_variable():
    import routellm.openai_server as server

    assert server.ServerSettings().wallet_key_env == WALLET_KEY_ENV
    assert server.parse_args([]).wallet_key_env == WALLET_KEY_ENV


def test_adapter_reads_the_variable_by_default(monkeypatch):
    from routellm.payment.x402 import X402Adapter

    monkeypatch.delenv(RETIRED, raising=False)
    monkeypatch.setenv(WALLET_KEY_ENV, TEST_KEY)
    assert X402Adapter()._private_key == TEST_KEY


def test_adapter_ignores_the_retired_name(monkeypatch):
    from routellm.payment.x402 import X402Adapter

    monkeypatch.delenv(WALLET_KEY_ENV, raising=False)
    monkeypatch.setenv(RETIRED, TEST_KEY)
    assert X402Adapter()._private_key == ""


def _server_installs_payment_session(env_name: str) -> bool:
    """Start the server's lifespan with only `env_name` set; report the session."""
    script = textwrap.dedent(
        f"""
        import asyncio, json, os, sys
        sys.argv = ["routellm.openai_server", "--payment-provider", "x402", "--routers", "random"]
        os.environ.pop({WALLET_KEY_ENV!r}, None)
        os.environ.pop({RETIRED!r}, None)
        os.environ[{env_name!r}] = {TEST_KEY!r}

        from routellm import openai_server as server
        from routellm.endpoints import EndpointRegistry
        app = server.create_app(server.ServerSettings.from_args(server.parse_args()))

        server.build_registry = staticmethod(
            lambda file_config, origin, resolve=None: EndpointRegistry.from_config({CONFIG!r})
        )
        server.load_config = lambda explicit=None, skip_user=None: type(
            "Loaded", (), {{"layers": [], "chain": [], "data": {{}}, "resolve_path": staticmethod(lambda k, p: p)}}
        )()

        async def main():
            async with server.lifespan(app):
                import litellm
                print(json.dumps({{"installed": litellm.aclient_session is not None}}))

        asyncio.run(main())
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.strip().splitlines()[-1])["installed"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("env_name", "installed"),
    [(WALLET_KEY_ENV, True), (RETIRED, False)],
    ids=["variable", "retired-name"],
)
def test_server_configures_a_wallet_only_from_the_variable(env_name, installed):
    assert _server_installs_payment_session(env_name) is installed
