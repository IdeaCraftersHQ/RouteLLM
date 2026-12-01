"""Settings of the response cache: the `cache:` section of the config."""

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)


class CacheConfig(BaseModel):
    """Configuration for completion caching.

    Attributes
    ----------
    enabled : bool
        Whether caching is enabled. Default: False.
    db_path : str
        Path to SQLite cache database. Default: ".routellm_cache.db".
    ttl_seconds : int
        Time-to-live for cache entries in whole seconds, at least 1.
        Default: 86400 (24h).
    semantic_enabled : bool
        Whether to enable semantic matching via embeddings. Default: False.
    semantic_threshold : float
        Cosine similarity threshold for semantic matching in [0, 1]; a
        whole number (0 or 1) is accepted. Default: 0.95.
    max_entries : int, optional
        Most entries kept; the least recently used go first. None (the
        default) is no limit.
    max_bytes : int, optional
        Most payload bytes kept (prompt, response and embedding of every
        entry); the least recently used go first. None is no limit.

    Every value is checked strictly: a string, a float or a boolean where
    another type is expected is refused, never coerced.

    Semantic matching embeds prompts through the embedding endpoint
    (`embeddings.endpoint`, else the endpoint named `embedding`); there is
    no model setting here and no default.
    """

    enabled: StrictBool = False
    db_path: Annotated[StrictStr, Field(min_length=1)] = ".routellm_cache.db"
    ttl_seconds: Annotated[StrictInt, Field(ge=1)] = 86400  # 24 hours
    semantic_enabled: StrictBool = False
    semantic_threshold: Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)] = 0.95
    max_entries: Annotated[StrictInt, Field(ge=1)] | None = None
    max_bytes: Annotated[StrictInt, Field(ge=1)] | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_embedding_model(cls, data: Any) -> Any:
        if isinstance(data, dict) and "embedding_model" in data:
            raise ValueError(
                "embedding_model is gone: semantic matching embeds through the registry; "
                "name the endpoint with `embeddings.endpoint` or define one named 'embedding'"
            )
        return data
