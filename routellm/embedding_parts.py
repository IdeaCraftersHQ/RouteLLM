"""One embeddings request served by several upstream calls, answered as one.

A dialect batch whose entries ask for different provider parameters
(Gemini `taskType`, `title`, `outputDimensionality`) cannot be one
upstream call, which takes one value of each. The route splits it into
`EmbeddingPart`s, inputs that share their parameters; the pipeline makes
one call per part against the same endpoint, under the same checks, and
`merge` puts the vectors back in the client's order. The client sees one
request: one answer, or one error and never part of an answer
(`EmbeddingIncomplete` carries what the calls already served, so their
spend is still recorded).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from litellm.types.utils import Usage

from routellm.embedding_native import NativeParams

__all__ = ["MAX_PARTS", "EmbeddingIncomplete", "EmbeddingPart", "merge"]

#: The most upstream calls one client request may fan out to.
MAX_PARTS = 8


@dataclass(frozen=True)
class EmbeddingPart:
    """The inputs at `indices` (positions in the request's `input`), with their parameters."""

    indices: tuple[int, ...]
    dimensions: int | None = None
    native: NativeParams | None = None


class EmbeddingIncomplete(Exception):
    """A later part failed after earlier ones were served.

    `cause` is the failure the client is answered with; `served` is the
    merged response of the parts already served (their usage, and the
    path for the audit), which the caller charges.
    """

    def __init__(self, cause: Exception, served: Any):
        super().__init__(str(cause))
        self.cause = cause
        self.served = served


def _get(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _set_index(item: Any, index: int) -> None:
    if isinstance(item, dict):
        item["index"] = index
    else:
        item.index = index


def merge(served: Sequence[Any], parts: Sequence[EmbeddingPart]) -> Any:
    """One response from the parts' responses, vectors at the client's positions.

    `served` holds the responses of the first `len(served)` parts, in
    order. Usage is their sum when every one reported it, else None (not
    reported: a sum missing a part would be an invented figure).
    """
    out = served[0]
    data = []
    for res, part in zip(served, parts, strict=False):
        items = sorted(res.data or [], key=lambda item: _get(item, "index", 0))
        for item, index in zip(items, part.indices, strict=True):
            _set_index(item, index)
            data.append(item)
    out.data = sorted(data, key=lambda item: _get(item, "index", 0))
    usages = [getattr(res, "usage", None) for res in served]
    if any(usage is None for usage in usages):
        out.usage = None
    else:
        tokens = sum(getattr(usage, "prompt_tokens", 0) or 0 for usage in usages)
        out.usage = Usage(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens)
    return out
