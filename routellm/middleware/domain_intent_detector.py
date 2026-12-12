"""
Domain-specific intent detector for RouteLLM.

This module provides a specialized intent detector that can be fine-tuned
for specific domains or use cases.

An embedding call that fails at runtime (provider, network, timeout, or
an answer that is not one vector of the width in use) raises
`IntentUnavailable`; nothing stands in for the missing vector, so no
similarity is computed from it and nothing is cached.
"""

import json
import logging
import os

import numpy as np

from routellm.middleware.intent_calls import PROVIDER_ERRORS, unavailable
from routellm.middleware.intent_model_selector import IntentModelMapping
from routellm.ollama_models import contain_call
from routellm.types import IntentUnavailable

logger = logging.getLogger(__name__)


def _unavailable(reason: str) -> IntentUnavailable:
    """Log the failed embedding and return the exception to raise."""
    return unavailable(logger, "embedding", reason)


def _first_embedding(response):
    """The first vector of a litellm embedding answer, or None if it has none."""
    try:
        return response["data"][0]["embedding"]
    except (LookupError, TypeError):
        # Only the provider's answer is read here: a missing key, an
        # empty list or a None is a malformed answer.
        return None


def _vector(raw) -> np.ndarray | None:
    """Return `raw` as a finite, non-empty 1-D float vector, or None."""
    try:
        vector = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        return None
    return vector


class DomainIntentDetector:
    """
    Domain-specific intent detector that uses embeddings to classify intents.

    This detector can be fine-tuned with domain-specific examples to improve
    intent detection accuracy for specific use cases.
    """

    def __init__(
        self,
        intent_mappings: list[IntentModelMapping],
        embedding_model: str | None = None,
        examples_per_intent: int = 5,
        cache_path: str | None = None,
    ):
        """Initialize the domain-specific intent detector.

        Parameters
        ----------
        intent_mappings : list[IntentModelMapping]
            List of intent mappings.
        embedding_model : str, optional
            litellm model name to embed with. None (the default) embeds
            through the registry embedding endpoint, like the routers.
        examples_per_intent : int, optional
            Number of examples to use per intent for fine-tuning (default 5).
        cache_path : str, optional
            Path to cache embeddings (default None).
        """
        self.intent_mappings = intent_mappings
        self.embedding_model = embedding_model
        self.examples_per_intent = examples_per_intent
        self.cache_path = cache_path
        self.intent_examples = {}
        self.intent_embeddings = {}
        self.embedding_cache = {}

        # Load cache if available
        if cache_path and os.path.exists(cache_path):
            self._load_cache()

    def add_examples(self, intent: str, examples: list[str]) -> None:
        """Add examples for a specific intent.

        All of the intent's examples are embedded before anything is
        kept, so a failed embedding leaves the detector as it was.

        Parameters
        ----------
        intent : str
            The intent to add examples for.
        examples : list[str]
            List of example prompts for the intent.

        Raises
        ------
        IntentUnavailable
            If an example could not be embedded.
        """
        merged = [*self.intent_examples.get(intent, []), *examples]
        embeddings = [self._get_embedding(example) for example in merged]
        self.intent_examples[intent] = merged
        self.intent_embeddings[intent] = embeddings

        # Save cache if path is specified
        if self.cache_path:
            self._save_cache()

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a text using the specified embedding model.

        Parameters
        ----------
        text : str
            Text to get embedding for.

        Returns
        -------
        np.ndarray
            Embedding as numpy array.

        Raises
        ------
        IntentUnavailable
            If the provider call failed or its answer is not a vector.
            Nothing is cached then.
        """
        # Check cache first
        if text in self.embedding_cache:
            return self.embedding_cache[text]

        try:
            if self.embedding_model is None:
                from routellm.routers.embeddings import embed

                raw = embed(text)
            else:
                # Import here to avoid circular imports
                from litellm import embedding

                contain_call({"model": self.embedding_model})
                raw = _first_embedding(embedding(model=self.embedding_model, input=text))
        except PROVIDER_ERRORS as e:
            raise _unavailable(type(e).__name__) from None

        embedding_vector = _vector(raw)
        if embedding_vector is None:
            raise _unavailable("malformed answer")

        self._adopt_width(embedding_vector.shape[0])
        self.embedding_cache[text] = embedding_vector
        return embedding_vector

    def _adopt_width(self, width: int) -> None:
        """Hold the cache to the width the embedding model answers with.

        A cache loaded from disk whose vectors have another width was
        written by another model: it is dropped, with one warning, and
        the intent examples are re-embedded on the next detection.
        """
        cached = self._cache_width()
        if cached is not None and cached != width:
            logger.warning(
                "embedding cache %s holds vectors of width %d, the embedding model "
                "answers with %d; ignoring the cache and rebuilding it",
                self.cache_path or "(in memory)",
                cached,
                width,
            )
            self.embedding_cache = {}

    def _cache_width(self) -> int | None:
        """Width of the cached vectors, or None when the cache is empty."""
        for vector in self.embedding_cache.values():
            return vector.shape[0]
        return None

    def _update_intent_embeddings(self, intent: str) -> None:
        """Update embeddings for a specific intent.

        Parameters
        ----------
        intent : str
            The intent to update embeddings for.
        """
        if intent not in self.intent_examples or not self.intent_examples[intent]:
            return

        # Get embeddings for examples
        examples = self.intent_examples[intent]
        embeddings = [self._get_embedding(example) for example in examples]

        # Store embeddings
        self.intent_embeddings[intent] = embeddings

    def _save_cache(self) -> None:
        """Save embeddings cache to file.

        Serializes embedding cache to JSON format and writes to the cache path
        specified during initialization.
        """
        if not self.cache_path:
            return

        # Convert numpy arrays to lists for JSON serialization
        serializable_cache = {
            text: embedding.tolist() for text, embedding in self.embedding_cache.items()
        }

        # Save to file
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump(serializable_cache, f)

    def _load_cache(self) -> None:
        """Load embeddings cache from file.

        Reads cached embeddings from JSON file and deserializes into
        embedding_cache dictionary.
        """
        if not self.cache_path or not os.path.exists(self.cache_path):
            return

        try:
            with open(self.cache_path) as f:
                serializable_cache = json.load(f)

            if not isinstance(serializable_cache, dict):
                raise TypeError(f"expected a mapping, got {type(serializable_cache).__name__}")
            # Convert lists back to numpy arrays
            cache = {
                text: np.array(embedding, dtype=float)
                for text, embedding in serializable_cache.items()
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
            # An unreadable or malformed cache is a cold start, not an
            # error: the embeddings are recomputed on demand.
            logger.warning(
                "embedding cache %s unreadable, starting cold: %s: %s",
                self.cache_path,
                type(e).__name__,
                e,
            )
            return

        # One model wrote every vector, so they share one width; a cache
        # that mixes widths cannot be trusted and is ignored.
        widths = {vector.shape[0] if vector.ndim == 1 else None for vector in cache.values()}
        if len(widths) > 1 or None in widths:
            logger.warning(
                "embedding cache %s mixes vector widths or shapes, starting cold",
                self.cache_path,
            )
            return
        self.embedding_cache = cache

    def _scores(self, prompt: str) -> dict[str, float]:
        """Average cosine similarity of the prompt to each intent's examples.

        Example vectors of another width than the prompt's were read
        from a cache another model wrote; they are re-embedded once.

        Raises
        ------
        IntentUnavailable
            If the prompt could not be embedded, or the widths still
            disagree after re-embedding.
        """
        prompt_embedding = self._get_embedding(prompt)
        width = prompt_embedding.shape[0]

        if any(v.shape[0] != width for vs in self.intent_embeddings.values() for v in vs):
            for intent in list(self.intent_embeddings):
                self._update_intent_embeddings(intent)
            if any(v.shape[0] != width for vs in self.intent_embeddings.values() for v in vs):
                raise _unavailable("embedding width changed")

        from sklearn.metrics.pairwise import cosine_similarity

        intent_scores = {}
        for intent, embeddings in self.intent_embeddings.items():
            if not embeddings:
                continue
            similarities = [
                cosine_similarity(
                    prompt_embedding.reshape(1, -1), example_embedding.reshape(1, -1)
                )[0][0]
                for example_embedding in embeddings
            ]
            intent_scores[intent] = sum(similarities) / len(similarities)
        return intent_scores

    def detect_intent(self, prompt: str) -> str:
        """Detect the intent of a prompt using embeddings similarity.

        Computes embedding for the prompt and compares against intent
        embeddings using cosine similarity. Returns intent with highest
        average similarity score.

        Parameters
        ----------
        prompt : str
            The prompt to detect intent for.

        Returns
        -------
        str
            The detected intent. Returns "general" if no intents have examples.

        Raises
        ------
        IntentUnavailable
            If the prompt could not be embedded.
        """
        # If no intents have examples, return "general"
        if not self.intent_embeddings:
            return "general"

        intent_scores = self._scores(prompt)

        # Return intent with highest score, or "general" if no scores
        if not intent_scores:
            return "general"

        return max(intent_scores.items(), key=lambda x: x[1])[0]

    def get_intent_confidence(self, prompt: str) -> dict[str, float]:
        """Get confidence scores for each intent.

        Computes normalized confidence scores for each intent by comparing
        the prompt embedding against all intent embeddings using cosine
        similarity. Scores sum to 1.0.

        Parameters
        ----------
        prompt : str
            The prompt to analyze.

        Returns
        -------
        dict[str, float]
            Dictionary mapping intent names to normalized confidence scores
            in [0.0, 1.0].

        Raises
        ------
        IntentUnavailable
            If the prompt could not be embedded.
        """
        # If no intents have examples, return empty dict
        if not self.intent_embeddings:
            return {}

        intent_scores = self._scores(prompt)

        # Normalize scores to sum to 1
        total_score = sum(intent_scores.values())
        if total_score > 0:
            intent_scores = {intent: score / total_score for intent, score in intent_scores.items()}

        return intent_scores

    def export_examples(self, filepath: str) -> None:
        """Export intent examples to a JSON file.

        Parameters
        ----------
        filepath : str
            Path to save examples to.
        """
        with open(filepath, "w") as f:
            json.dump(self.intent_examples, f, indent=2)

    def import_examples(self, filepath: str) -> None:
        """Import intent examples from a JSON file.

        Loads intent examples from file and adds them via add_examples().

        Parameters
        ----------
        filepath : str
            Path to load examples from.
        """
        with open(filepath) as f:
            examples = json.load(f)

        for intent, intent_examples in examples.items():
            self.add_examples(intent, intent_examples)
