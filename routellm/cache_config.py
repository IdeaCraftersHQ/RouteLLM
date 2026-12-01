"""Settings of the response cache: the `cache:` section of the config."""

from typing import Annotated, Any

from pydantic import BaseModel, Field, StrictInt, model_validator


class CacheConfig(BaseModel):
    """Configuration for completion caching.

    Attributes
    ----------
    enabled : bool
        Whether caching is enabled. Default: False.
    db_path : str
        Path to SQLite cache database. Default: ".routellm_cache.db".
    ttl_seconds : int
        Time-to-live for cache entries in seconds. Default: 86400 (24h).
    semantic_enabled : bool
        Whether to enable semantic matching via embeddings. Default: False.
    semantic_threshold : float
        Cosine similarity threshold for semantic matching in [0, 1].
        Default: 0.95.
    max_entries : int, optional
        Most entries kept; the least recently used go first. None (the
        default) is no limit.
    max_bytes : int, optional
        Most payload bytes kept (prompt, response and embedding of every
        entry); the least recently used go first. None is no limit.

    Semantic matching embeds prompts through the embedding endpoint
    (`embeddings.endpoint`, else the endpoint named `embedding`); there is
    no model setting here and no default.
    """

    enabled: bool = False
    db_path: str = ".routellm_cache.db"
    ttl_seconds: int = 86400  # 24 hours
    semantic_enabled: bool = False
    semantic_threshold: float = 0.95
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
