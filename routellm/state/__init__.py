"""A store for runtime state that several worker processes can share.

`StateStore` is the interface (`routellm.state.base`), `MemoryStore` the
default backend (one process only), `routellm.state.kit.SqliteStore`
the `sqlite` backend (a file the processes of a host share; the `state`
extra, never imported here), `GuardedStore` what the gateway
holds: a backend behind a key prefix, a per-call timeout and a breaker.
`build_state_store` opens the backend the `state:` section names. See
docs/state.md.
"""

from routellm.state import registry
from routellm.state.base import (
    ATOMIC_HOLDERS,
    HOLDERS,
    StateStore,
    StateUnavailable,
    check_holders,
    decode_int,
    encode_int,
)
from routellm.state.guard import GuardedStore
from routellm.state.memory import MemoryStore
from routellm.state.registry import (
    BACKENDS,
    Backend,
    StateConfig,
    build_state_store,
    register_backend,
)

__all__ = [
    "ATOMIC_HOLDERS",
    "BACKENDS",
    "HOLDERS",
    "Backend",
    "GuardedStore",
    "MemoryStore",
    "StateConfig",
    "StateStore",
    "StateUnavailable",
    "build_state_store",
    "check_holders",
    "decode_int",
    "encode_int",
    "register_backend",
    "registry",
]
