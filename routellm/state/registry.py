"""The `state:` section, the backends by name, and building the store.

A backend is registered by name with the import path of its class, the
extra that installs what it imports, and whether it keeps a file. The
class is imported only when the config names it, so a backend's
dependencies are never loaded by a gateway that does not use it. A
backend class carries `atomic` and a `from_config(config, path)`
constructor; see `routellm.state.base.StateStore`.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from routellm.config import ConfigError, path_resolver, private_file
from routellm.state.base import check_holders
from routellm.state.guard import GuardedStore

__all__ = ["BACKENDS", "Backend", "StateConfig", "build_state_store", "register_backend"]


@dataclass(frozen=True)
class Backend:
    """A backend the `state.backend` key may name.

    Attributes
    ----------
    name : str
        The value of `state.backend`.
    target : str
        `module:Class` of the backend.
    extra : str, optional
        The package extra that installs the backend's dependencies,
        named in the error when its import fails.
    uses_path : bool
        The backend keeps a file: `state.path` is required, resolved
        like every config path and created 0600 in a 0700 directory.
    """

    name: str
    target: str
    extra: str | None = None
    uses_path: bool = False


#: The backends by name.
BACKENDS: dict[str, Backend] = {}


def register_backend(backend: Backend) -> None:
    """Make `backend` selectable as `state.backend: <name>`."""
    BACKENDS[backend.name] = backend


register_backend(Backend("memory", "routellm.state.memory:MemoryStore"))
register_backend(Backend("sqlite", "routellm.state.kit:SqliteStore", extra="state", uses_path=True))


class StateConfig(BaseModel):
    """The `state:` section. Absent: the memory backend, as below.

    Attributes
    ----------
    backend : str
        A registered backend name. `memory` (the default) keeps state in
        each process; `sqlite` in a file the processes of a host share.
    path : str, optional
        The file of a file-backed backend; refused for one that keeps none.
    prefix : str
        Prepended to every key, so several gateways can share a backend.
    timeout_ms : int
        Longest one store call may take before it counts as a failure.
    refresh_ms : int
        Longest a holder may keep reading a local copy of shared state.
    """

    model_config = ConfigDict(extra="forbid")

    backend: StrictStr = Field(default="memory", min_length=1)
    path: StrictStr | None = Field(default=None, min_length=1)
    prefix: StrictStr = "routellm/"
    timeout_ms: int = Field(default=50, gt=0)
    refresh_ms: int = Field(default=1000, gt=0)

    @model_validator(mode="after")
    def _known_backend(self) -> StateConfig:
        spec = BACKENDS.get(self.backend)
        if spec is None:
            known = ", ".join(sorted(BACKENDS))
            raise ValueError(f"unknown state backend `{self.backend}`; known: {known}")
        if spec.uses_path and not self.path:
            raise ValueError(f"backend `{self.backend}` keeps a file: set state.path")
        if not spec.uses_path and self.path:
            raise ValueError(
                f"path: backend `{self.backend}` keeps no file; remove state.path "
                "or choose a backend that does"
            )
        return self


def _load(spec: Backend) -> type:
    module_name, _, attr = spec.target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if spec.extra is None:
            raise ConfigError(f"state backend `{spec.name}` cannot be imported: {exc}") from exc
        raise ConfigError(
            f"state backend `{spec.name}` is not installed; install it with "
            f"`pip install 'routellm[{spec.extra}]'`"
        ) from exc
    return getattr(module, attr)


def build_state_store(
    config: StateConfig,
    config_path: str | None = None,
    resolve_path=None,
    holders: Iterable[str] = (),
) -> GuardedStore:
    """Open the store the `state:` section names, behind its timeout and breaker.

    Parameters
    ----------
    config : StateConfig
        The validated section.
    config_path, resolve_path
        Resolve a relative `state.path` as every config path is.
    holders : iterable of str
        The state holders the configuration turns on; checked against the
        backend's `atomic` before anything is opened.

    Raises
    ------
    ConfigError
        If the backend is not installed, cannot hold one of `holders`, or
        its file cannot be made private.
    """
    spec = BACKENDS[config.backend]
    cls = _load(spec)
    check_holders(holders, spec.name, bool(getattr(cls, "atomic", False)))
    path = None
    if spec.uses_path:
        path = Path(os.fspath(path_resolver(config_path, resolve_path)("state.path", config.path)))
        private_file(path, "state")
    return GuardedStore(
        cls.from_config(config, path),
        backend=spec.name,
        prefix=config.prefix,
        timeout_ms=config.timeout_ms,
        refresh_ms=config.refresh_ms,
    )
