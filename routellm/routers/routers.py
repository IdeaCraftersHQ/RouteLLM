"""Router implementations for prompt routing.

The abstract base class lives in `routellm.routers.base`; this module
provides router classes that compute confidence scores for routing
prompts to either strong or weak models based on difficulty estimation.
"""

import functools
import logging
import random

import numpy as np

from routellm.routers._ml import require_ml
from routellm.routers.base import Router, no_parallel
from routellm.routers.causal_llm.configs import RouterModelConfig
from routellm.routers.embeddings import embed
from routellm.routers.registry import (
    ROUTER_CLS,
    discover_routers,
    register_router,
)

# The `ml` extra (torch, transformers, datasets, huggingface_hub) and the
# similarity_weighted helpers (pandas, sklearn) are imported inside the
# routers that need them, after `require_ml`, so this module loads -- and
# the random router serves -- without them.

# ROUTER_CLS is re-exported here: the controller, the server and the
# eval entry points all import it from this module, not the registry.
__all__ = ["ROUTER_CLS", "discover_routers", "register_router"]

logger = logging.getLogger(__name__)


@no_parallel
class CausalLLMRouter(Router):
    """Route prompts using fine-tuned causal language model.

    This router uses a causal LLM (e.g., Llama-3-8B) fine-tuned to predict
    prompt difficulty. Scores are obtained via probability of special tokens
    indicating difficulty levels.

    Non-parallelizable: maintains model state during inference.

    Reused across reloads: the model, tokenizer and prompt texts are
    loaded once and only read when scoring. Scores are serial per
    instance, and a reload hands the new runtime the old one's executor
    for it, so the two runtimes never score on it at once.
    """

    REUSE_ACROSS_RELOADS = True

    def __init__(
        self,
        checkpoint_path,
        score_threshold=4,
        special_tokens=None,
        num_outputs=5,
        model_type="causal",
        model_id="meta-llama/Meta-Llama-3-8B",
        flash_attention_2=False,
    ):
        """Initialize causal LLM router.

        Parameters
        ----------
        checkpoint_path : str
            HuggingFace model ID or path to fine-tuned router model.
        score_threshold : float, optional
            Logit threshold for binary classification (default 4).
        special_tokens : list[str], optional
            Special tokens for difficulty levels (default 5 levels).
        num_outputs : int, optional
            Number of output classes (default 5).
        model_type : str, optional
            Model architecture type (default "causal").
        model_id : str, optional
            Base model ID from HuggingFace (default "meta-llama/Meta-Llama-3-8B").
        flash_attention_2 : bool, optional
            Enable Flash Attention 2 optimization (default False).
        """
        require_ml("causal_llm", "torch", "transformers", "huggingface_hub")
        from huggingface_hub import hf_hub_download

        from routellm.routers.causal_llm.llm_utils import (
            load_prompt_format,
            to_openai_api_messages,
        )
        from routellm.routers.causal_llm.model import CausalLLMClassifier

        model_config = RouterModelConfig(
            model_id=model_id,
            model_type=model_type,
            flash_attention_2=flash_attention_2,
            special_tokens=(
                ["[[1]]", "[[2]]", "[[3]]", "[[4]]", "[[5]]"]
                if special_tokens is None
                else special_tokens
            ),
            num_outputs=num_outputs,
        )
        prompt_format = load_prompt_format(model_config.model_id)
        self.router_model = CausalLLMClassifier(
            config=model_config,
            ckpt_local_path=checkpoint_path,
            score_threshold=score_threshold,
            prompt_format=prompt_format,
            prompt_field="messages",
            additional_fields=[],
            use_last_turn=True,
        )
        system_message = hf_hub_download(repo_id=checkpoint_path, filename="system_ft_v5.txt")
        classifier_message = hf_hub_download(
            repo_id=checkpoint_path, filename="classifier_ft_v5.txt"
        )
        with open(system_message) as pr:
            system_message = pr.read()
        with open(classifier_message) as pr:
            classifier_message = pr.read()
        self.to_openai_messages = functools.partial(
            to_openai_api_messages, system_message, classifier_message
        )

    def calculate_strong_win_rate(self, prompt):
        """Calculate strong model win rate using causal LLM score.

        Parameters
        ----------
        prompt : str
            Input prompt to evaluate.

        Returns
        -------
        float
            Strong model win rate in [0, 1]. Returns 1.0 if output is invalid
            (routes to strong model as fallback).
        """
        input = {}
        input["messages"] = self.to_openai_messages([prompt])
        output = self.router_model(input)
        if output is None:
            # Route to strong model if output is invalid
            return 1
        else:
            return 1 - output["binary_prob"]


@no_parallel
class BERTRouter(Router):
    """Route prompts using BERT-based sequence classifier.

    This router uses a BERT model fine-tuned for prompt difficulty
    classification. Converts multi-class probabilities to binary routing
    scores by summing probabilities of "hard" classes.

    Non-parallelizable in batch scoring (`no_parallel`). At request time
    one instance scores concurrently: inference runs under `no_grad` on a
    model in eval mode and mutates nothing, and the constructor makes the
    tokenizer's one mutation (see `_tokenize`).

    Reused across reloads for the same reason: nothing a score does
    changes the instance, so two runtimes may share it.
    """

    CONCURRENT_SCORING = True
    REUSE_ACROSS_RELOADS = True

    def __init__(
        self,
        checkpoint_path,
        num_labels=3,
    ):
        """Initialize BERT router.

        Parameters
        ----------
        checkpoint_path : str
            HuggingFace model ID or path to fine-tuned BERT router.
        num_labels : int, optional
            Number of classification labels (default 3).
        """
        require_ml("bert", "torch", "transformers")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint_path, num_labels=num_labels
        )
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        self._tokenize("")

    def _tokenize(self, prompt):
        # A fast tokenizer's first call with these options turns padding
        # on in the shared Rust tokenizer, a write; every later call finds
        # it set and only reads. Making that call in the constructor keeps
        # the write away from concurrent scores.
        return self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)

    def calculate_strong_win_rate(self, prompt):
        """Calculate strong model win rate using BERT classification.

        Sums softmax probabilities of hard classes (last 2 of 3) and returns
        1 - (sum of hard probs) as the strong model win rate.

        Parameters
        ----------
        prompt : str
            Input prompt to evaluate.

        Returns
        -------
        float
            Strong model win rate in [0, 1].
        """
        import torch

        inputs = self._tokenize(prompt)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits.numpy()[0]

        exp_scores = np.exp(logits - np.max(logits))
        softmax_scores = exp_scores / np.sum(exp_scores)

        # Compute prob of label 1 and 2 (tie, tier 2 wins)
        binary_prob = np.sum(softmax_scores[-2:])
        return 1 - binary_prob


class SWRankingRouter(Router):
    """Route prompts using Similarity Weighted ranking algorithm.

    Finds similar conversations in arena battle dataset using embeddings,
    then computes Elo-based win rates weighted by similarity. Routes based
    on expected strong model win rate relative to weak model.

    Scores concurrently at request time: a score reads the battle frame
    and embeddings and fits a fresh regression, mutating nothing shared.
    Reused across reloads for the same reason; the prompt is embedded
    through the requesting runtime's embedding endpoint, not one fixed
    at construction.
    """

    CONCURRENT_SCORING = True
    REUSE_ACROSS_RELOADS = True
    requires_embedding = True

    def __init__(
        self,
        arena_battle_datasets,
        arena_embedding_datasets,
        # This is the model pair for Elo calculations at inference time,
        # and can be different from the model pair used for routing.
        strong_model="gpt-4-1106-preview",
        weak_model="mixtral-8x7b-instruct-v0.1",
        num_tiers=10,
    ):
        """Initialize similarity weighted ranking router.

        Parameters
        ----------
        arena_battle_datasets : list[str]
            HuggingFace dataset IDs containing model battle comparisons.
        arena_embedding_datasets : list[str]
            HuggingFace dataset IDs containing conversation embeddings
            corresponding to arena_battle_datasets.
        strong_model : str, optional
            Model name for strong model in Elo calculations (default
            "gpt-4-1106-preview").
        weak_model : str, optional
            Model name for weak model in Elo calculations (default
            "mixtral-8x7b-instruct-v0.1").
        num_tiers : int, optional
            Number of tiers for model grouping (default 10).
        """
        require_ml("sw_ranking", "datasets")
        from datasets import concatenate_datasets, load_dataset

        from routellm.routers.similarity_weighted.utils import (
            compute_elo_mle_with_tie,
            compute_tiers,
            preprocess_battles,
        )

        self.strong_model = strong_model
        self.weak_model = weak_model

        self.arena_df = concatenate_datasets(
            [load_dataset(dataset, split="train") for dataset in arena_battle_datasets]
        ).to_pandas()
        self.arena_df = preprocess_battles(self.arena_df)

        embeddings = [
            np.array(load_dataset(dataset, split="train").to_dict()["embeddings"])
            for dataset in arena_embedding_datasets
        ]
        self.arena_conv_embedding = np.concatenate(embeddings)

        assert len(self.arena_df) == len(self.arena_conv_embedding), (
            "Number of battle embeddings is mismatched to data"
        )

        model_ratings = compute_elo_mle_with_tie(self.arena_df)
        self.model2tier = compute_tiers(model_ratings, num_tiers=num_tiers)

        self.arena_df["model_a"] = self.arena_df["model_a"].apply(lambda x: self.model2tier[x])
        self.arena_df["model_b"] = self.arena_df["model_b"].apply(lambda x: self.model2tier[x])

    def get_weightings(self, similarities):
        """Compute exponential weightings from similarity scores.

        Parameters
        ----------
        similarities : np.ndarray
            Array of cosine similarities in [-1, 1].

        Returns
        -------
        np.ndarray
            Exponentially scaled weights favoring high-similarity samples.
        """
        max_sim = np.max(similarities)
        return 10 * 10 ** (similarities / max_sim)

    def calculate_strong_win_rate(
        self,
        prompt,
    ):
        """Calculate strong model win rate using weighted Elo estimates.

        Embeds prompt, finds similar conversations, computes weighted Elo
        ratings, and returns expected win rate.

        Parameters
        ----------
        prompt : str
            Input prompt to evaluate.

        Returns
        -------
        float
            Strong model expected win rate in [0, 1].
        """
        from routellm.routers.similarity_weighted.utils import compute_elo_mle_with_tie

        prompt_emb = embed(prompt)
        similarities = np.dot(self.arena_conv_embedding, prompt_emb) / (
            np.linalg.norm(self.arena_conv_embedding, axis=1) * np.linalg.norm(prompt_emb)
        )

        weightings = self.get_weightings(similarities)
        res = compute_elo_mle_with_tie(self.arena_df, sample_weight=weightings)

        weak_score, strong_score = (
            res[self.model2tier[self.weak_model]],
            res[self.model2tier[self.strong_model]],
        )
        weak_winrate = 1 / (1 + 10 ** ((strong_score - weak_score) / 400))
        strong_winrate = 1 - weak_winrate

        # If the expected strong winrate is greater than the threshold, use strong
        return strong_winrate


@no_parallel
class MatrixFactorizationRouter(Router):
    """Route prompts using matrix factorization model.

    Factorizes model-text interactions into latent embeddings, then predicts
    win rates for model pairs given prompts.

    Non-parallelizable in batch scoring (`no_parallel`). At request time
    one instance scores concurrently: the prediction runs under `no_grad`
    on a model in eval mode, and the embedding call shares only litellm's
    client.

    Reused across reloads: the model is read-only after construction, and
    its device is chosen from what the process has, which a reload does
    not change.
    """

    requires_embedding = True
    CONCURRENT_SCORING = True
    REUSE_ACROSS_RELOADS = True

    def __init__(
        self,
        checkpoint_path,
        # This is the model pair for scoring at inference time,
        # and can be different from the model pair used for routing.
        strong_model="gpt-4-1106-preview",
        weak_model="mixtral-8x7b-instruct-v0.1",
        hidden_size=128,
        num_models=64,
        text_dim=1536,
        num_classes=1,
        use_proj=True,
    ):
        """Initialize matrix factorization router.

        Parameters
        ----------
        checkpoint_path : str
            HuggingFace model ID or path to fine-tuned MF router.
        strong_model : str, optional
            Strong model name for win rate prediction (default
            "gpt-4-1106-preview").
        weak_model : str, optional
            Weak model name for win rate prediction (default
            "mixtral-8x7b-instruct-v0.1").
        hidden_size : int, optional
            Latent embedding dimension (default 128).
        num_models : int, optional
            Number of models in the factorization (default 64).
        text_dim : int, optional
            Text embedding dimension (default 1536).
        num_classes : int, optional
            Number of output classes (default 1).
        use_proj : bool, optional
            Whether to use projection layer (default True).
        """
        require_ml("mf", "torch", "huggingface_hub")
        import torch

        from routellm.routers.matrix_factorization.model import MODEL_IDS, MFModel

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = MFModel.from_pretrained(
            checkpoint_path,
            dim=hidden_size,
            num_models=num_models,
            text_dim=text_dim,
            num_classes=num_classes,
            use_proj=use_proj,
        )
        self.model = self.model.eval().to(device)
        self.strong_model_id = MODEL_IDS[strong_model]
        self.weak_model_id = MODEL_IDS[weak_model]

    def calculate_strong_win_rate(self, prompt):
        """Calculate strong model win rate using MF prediction.

        Parameters
        ----------
        prompt : str
            Input prompt to evaluate.

        Returns
        -------
        float
            Strong model win rate in [0, 1].
        """
        winrate = self.model.pred_win_rate(self.strong_model_id, self.weak_model_id, prompt)
        return winrate


# Parallelism makes the randomness non deterministic
@no_parallel
class RandomRouter(Router):
    """Route prompts using uniform random score.

    Returns a uniformly random score in [0, 1] for each prompt. Used for
    testing and baseline comparisons.

    Non-parallelizable: randomness is non-deterministic under parallelism.
    Holds no state, so a reload reuses it.
    """

    REUSE_ACROSS_RELOADS = True

    def calculate_strong_win_rate(
        self,
        prompt,
    ):
        """Calculate strong model win rate as random uniform value.

        Parameters
        ----------
        prompt : str
            Input prompt (unused).

        Returns
        -------
        float
            Random score uniformly sampled from [0, 1].
        """
        res = random.uniform(0, 1)
        logger.debug("random router win_rate=%s", res)
        return res


register_router("random", RandomRouter)
register_router("mf", MatrixFactorizationRouter)
register_router("causal_llm", CausalLLMRouter)
register_router("bert", BERTRouter)
register_router("sw_ranking", SWRankingRouter)

# Entry points come from installed packages: a broken one must never
# keep this module from importing.
try:
    discover_routers()
except Exception:
    logger.warning("router entry point discovery failed", exc_info=True)
