"""Reusing router instances across config reloads.

A reload builds a new controller beside the one being served (see
`routellm.reload`). Building a router can load model weights (`bert`,
`mf`, `causal_llm`) or datasets (`sw_ranking`); building every one again
holds two copies in memory while the old runtime drains, and makes the
reload as slow as a start. So the new controller takes a router from the
previous one when nothing its construction reads has changed.

A router is reused when all of these hold:

- its class itself sets `REUSE_ACROSS_RELOADS = True`
  (`routellm.routers.base.Router`), promising that one instance may serve
  the old and the new runtime at once: nothing it holds is per-config or
  changed by a request. The flag is not inherited: a subclass may add
  state its parent's audit never saw, so it opts in on its own;
- the previous controller built the same name from the same class
  object;
- its build key (`build_key`) is unchanged.

The build key is what construction reads that is visible here:

- the class, and every constructor argument as the controller resolved
  it (a hosted router's `upstream` and `base_url` included), normalised;
- for an argument naming a local file or directory: size, modification
  and change times, inode and device of it and of everything under it,
  symlinks followed; a tree of more than `MAX_DIR_ENTRIES` entries, one
  that cannot be read, or a symlink cycle gives no key;
- for an argument shaped like a hub ID (`org/name`) that names nothing
  local: the refs the local Hugging Face cache holds for that model or
  dataset, so a revision downloaded into the cache before the reload is
  seen;
- the working directory, and a digest of the environment variables that
  steer model loading (`ENV_PREFIXES`, `ENV_NAMES`; never their values).
  A signal does not change the process environment, so in a server these
  only change if code in the process sets them; any other variable a
  library sets on import is ignored.

An argument that cannot be normalised (an object, a callable) gives no
key, and a router without a key is always built anew. Not seen: anything
construction reads that no argument names, such as a module global or a
fixed file; that is why reuse is opted into per class, after checking
there is none. A checkpoint republished under the same hub ID without
the cache being updated is not fetched again: restart to load it.

A removed or rebuilt router is not closed: the previous runtime holds it
while requests that started on it finish, and it is freed with that
runtime.
"""

import hashlib
import logging
import os
import re
import stat
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

#: Class attribute a router sets, on itself, to allow reuse across reloads.
REUSE_ATTR = "REUSE_ACROSS_RELOADS"

#: Entries a directory argument may hold and still be fingerprinted; a
#: larger tree gives no key, so the router is built anew.
MAX_DIR_ENTRIES = 10_000

#: Environment variables in the build key: those that steer where and
#: how models and datasets load.
ENV_PREFIXES = ("HF_", "HUGGINGFACE_", "TRANSFORMERS_", "TORCH_", "PYTORCH_")
ENV_NAMES = ("CUDA_VISIBLE_DEVICES", "XDG_CACHE_HOME", "LLAMA2_HF_TOKEN")

_SCALARS = (bool, int, float, type(None))
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


class Unkeyable(Exception):
    """Construction depends on something with no stable, comparable form."""


def reusable(cls: Any) -> bool:
    """Whether router class `cls` itself opted into reuse across reloads."""
    return getattr(cls, "__dict__", {}).get(REUSE_ATTR, False) is True


def build_key(cls: Any, kwargs: Mapping[str, Any]) -> tuple:
    """The build key of router class `cls` built with `kwargs`.

    Deterministic and normalised: argument order does not matter, while
    `1`, `1.0` and `True` differ, as do a list and a tuple. Two keys are
    equal only if every input they capture is.

    Raises
    ------
    Unkeyable
        Naming the argument (never its value) and why it has no key.
    """
    args = []
    for name in sorted(kwargs):
        if type(name) is not str:
            raise Unkeyable("an argument name is not a string")
        try:
            args.append((name, _norm(kwargs[name])))
        except Unkeyable as exc:
            raise Unkeyable(f"argument {name!r} {exc}") from None
    name = f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', repr(cls))}"
    return (name, tuple(args), os.getcwd(), _environment_digest())


def router_key(cls: Any, kwargs: Mapping[str, Any]) -> tuple | None:
    """`build_key`, or None when there is none."""
    try:
        return build_key(cls, kwargs)
    except Unkeyable:
        return None


def plan(
    previous: Any, name: str, cls: Any, kwargs: Mapping[str, Any]
) -> tuple[Any, tuple | None, str | None]:
    """How the controller gets router `name`: (reused instance, key to record, why built).

    The instance is None when the router is to be built; the reason then
    says why, for the log, except on a fresh start (no `previous`). The
    key is recorded so the next reload can compare against it; it is
    computed on a fresh start too, since the files it fingerprints must
    be read as they were when the router was built. A class that does not
    opt in is never keyed.
    """
    if not reusable(cls):
        return None, None, None if previous is None else "its class does not opt into reuse"
    try:
        key = build_key(cls, kwargs)
    except Unkeyable as exc:
        return None, None, None if previous is None else f"no build key: {exc}"
    if previous is None:
        return None, key, None
    instance = getattr(previous, "routers", {}).get(name)
    if instance is None:
        return None, key, "it is new in this config"
    if type(instance) is not cls:
        return None, key, "its class changed"
    if getattr(previous, "router_keys", {}).get(name) != key:
        return None, key, "its build inputs changed"
    return instance, key, None


def _environment_digest() -> str:
    # A copy, as another thread may set a variable meanwhile; hashed, so
    # the key holds no token the environment carries.
    for _ in range(5):
        try:
            env = os.environ.copy()
            break
        except (RuntimeError, KeyError):
            continue
    else:
        raise Unkeyable("cannot be keyed: the environment kept changing while read")
    digest = hashlib.sha256()
    for k, v in sorted(env.items()):
        if k.startswith(ENV_PREFIXES) or k in ENV_NAMES:
            digest.update(k.encode("utf-8", "surrogateescape") + b"\0")
            digest.update(v.encode("utf-8", "surrogateescape") + b"\0")
    return digest.hexdigest()


def _norm(value: Any) -> tuple:
    kind = type(value)
    if kind in _SCALARS:
        # repr keeps 1, 1.0 and True apart and makes NaN equal to itself.
        return (kind.__name__, repr(value))
    if kind is str or isinstance(value, os.PathLike):
        text = os.fspath(value)
        if not isinstance(text, str):
            raise Unkeyable("is a bytes path")
        return ("path" if kind is not str else "str", text, _fingerprint(text))
    if kind in (list, tuple):
        return (kind.__name__, tuple(_norm(v) for v in value))
    if kind is dict:
        if any(type(k) is not str for k in value):
            raise Unkeyable("holds a mapping with a non-string key")
        return ("dict", tuple(sorted((k, _norm(v)) for k, v in value.items())))
    if kind in (set, frozenset):
        return (kind.__name__, tuple(sorted((_norm(v) for v in value), key=repr)))
    raise Unkeyable(f"has no stable form (a {kind.__name__})")


def _facts(st: os.stat_result) -> tuple:
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


def _fingerprint(text: str) -> tuple | None:
    """What the local file, tree or hub cache entry `text` names looks like now; else None."""
    try:
        st = os.stat(text)
    except (OSError, ValueError):
        return _hub_refs(text)
    if not stat.S_ISDIR(st.st_mode):
        return ("file", _facts(st))
    entries: list = []
    _walk(text, "", {(st.st_dev, st.st_ino)}, entries)
    return ("dir", _facts(st), tuple(entries))


def _walk(root: str, rel: str, ancestors: set, entries: list) -> None:
    """Append (path, facts) under `root/rel`, symlinks followed, capped while listing."""
    names = []
    try:
        with os.scandir(os.path.join(root, rel)) as listing:
            for entry in listing:
                names.append(entry.name)
                if len(entries) + len(names) > MAX_DIR_ENTRIES:
                    raise Unkeyable(f"names a tree of more than {MAX_DIR_ENTRIES} entries")
    except OSError as exc:
        raise Unkeyable(f"names a tree that cannot be read ({type(exc).__name__})") from None
    for name in sorted(names):
        path = os.path.join(rel, name)
        try:
            st = os.stat(os.path.join(root, path))
        except OSError as exc:
            raise Unkeyable(f"names a tree that cannot be read ({type(exc).__name__})") from None
        entries.append((path, _facts(st)))
        if stat.S_ISDIR(st.st_mode):
            node = (st.st_dev, st.st_ino)
            if node in ancestors:
                raise Unkeyable("names a tree with a symlink cycle")
            _walk(root, path, ancestors | {node}, entries)


def _hub_cache() -> str:
    """The Hugging Face hub cache directory, found as `huggingface_hub` finds it."""
    env = os.environ
    cache = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    if cache:
        return os.path.expanduser(cache)
    base = env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    home = env.get("HF_HOME") or os.path.join(base, "huggingface")
    return os.path.join(os.path.expanduser(home), "hub")


def _hub_refs(text: str) -> tuple | None:
    """The cached refs of hub ID `text`, as a model and as a dataset; None if not shaped as one."""
    if not _HUB_ID.fullmatch(text):
        return None
    org, name = text.split("/")
    refs = []
    for kind in ("models", "datasets"):
        folder = os.path.join(_hub_cache(), f"{kind}--{org}--{name}", "refs")
        try:
            with os.scandir(folder) as listing:
                files = sorted(e.name for e in listing if e.is_file())
            for ref in files:
                with open(os.path.join(folder, ref), encoding="utf-8") as fh:
                    refs.append((kind, ref, fh.read(256).strip()))
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise Unkeyable(
                f"names a hub cache entry that cannot be read ({type(exc).__name__})"
            ) from None
    return ("hub", tuple(refs))
