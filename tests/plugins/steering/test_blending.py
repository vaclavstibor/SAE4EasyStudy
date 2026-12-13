"""Tests for SAE feature-conditioned reranking and signal blending."""

import numpy as np
import torch


def _dummy_recommender():
    from server.plugins.steering.recommendation.sae_recommender import SAERecommender

    recommender = SAERecommender(model_id="TopKSAE-1024")
    recommender._loaded = True
    recommender.item_ids = [101, 102]
    recommender.item_features = torch.tensor(
        [
            [0.1, 0.0],
            [2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    recommender.item_embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
        ],
        dtype=torch.float32,
    )
    return recommender


def test_explicit_steering_uses_steering_primary_blend():
    recommender = _dummy_recommender()

    results = recommender.get_recommendations(
        feature_adjustments={0: 1.0},
        n_items=2,
        exclude_items=[],
        allowed_ids={101, 102},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        genre_bonus=np.array([1.0, 0.0], dtype=np.float32),
        return_debug=True,
    )

    assert results["results"][0]["movie_id"] == 102
    assert results["debug"]["blend_strategy"] == "steering_primary"
    assert results["debug"]["genre_weight"] == 0.0


def test_no_steering_keeps_profile_prior_blend():
    recommender = _dummy_recommender()

    results = recommender.get_recommendations(
        feature_adjustments={},
        n_items=2,
        exclude_items=[],
        allowed_ids={101, 102},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        genre_bonus=np.array([1.0, 0.0], dtype=np.float32),
        return_debug=True,
    )

    assert results["results"][0]["movie_id"] == 101
    assert results["debug"]["blend_strategy"] == "profile_prior"


# Reranking strategies (see equations.md §10).


def _recommender_with_decoder():
    """Same as ``_dummy_recommender`` but also wires a fake SAE model so
    that ``_decode_sae_profile_to_embedding_space`` returns a real vector.

    The decoder is an identity-like matrix between two equal-dim spaces
    so the test can reason about the perturbation direction directly.
    """
    from server.plugins.steering.recommendation.sae_recommender import (
        SAERecommender,
        TopKSAE,
    )

    recommender = SAERecommender(model_id="TopKSAE-1024")
    recommender._loaded = True
    recommender.item_ids = [101, 102, 103]
    # item 101: aligns with feature 0 only (sae_score = 1.0 for {0: 1})
    # item 102: aligns with feature 0 strongly (sae_score = 2.0 for {0: 1})
    # item 103: aligns with feature 1 (orthogonal to feature 0)
    recommender.item_features = torch.tensor(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 3.0],
        ],
        dtype=torch.float32,
    )
    # Item embeddings: 101 and 103 sit close to the seed direction;
    # 102 sits further away. With seed=(1, 0), pure CF would rank
    # 101 > 102 > 103. Steering toward feature 0 should bring 102 up.
    recommender.item_embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.6, 0.8],
            [0.9, 0.1],
        ],
        dtype=torch.float32,
    )
    # Minimal SAE module with a decoder that maps feature 0 →
    # direction (1, 0) and feature 1 → direction (0, 1) so the
    # latent perturbation math has a known target.
    sae = TopKSAE(input_dim=2, embedding_dim=2, k=1)
    with torch.no_grad():
        sae.decoder_w.copy_(torch.eye(2))
        sae.decoder_b.zero_()
    recommender.sae_model = sae
    return recommender


def test_feature_conditioned_strategy_is_default():
    """Calling without ``reranking_strategy`` keeps the historical math."""
    recommender = _recommender_with_decoder()

    results = recommender.get_recommendations(
        feature_adjustments={0: 1.0},
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        genre_bonus=None,
        return_debug=True,
    )

    assert results["debug"]["reranking_strategy"] == "feature-conditioned"
    # With a positive feature-0 adjustment, item 102 (highest sae_score)
    # should rank first.
    assert results["results"][0]["movie_id"] == 102


def test_latent_perturbation_strategy_rotates_seed_and_drops_additive_term():
    """``latent-perturbation`` must NOT add the SAE term to scores.

    Each result's ``steering_score`` must be 0 because the additive
    branch is bypassed; the influence shows up as a different cf_score
    (the seed has been rotated by α · decoder(sae_profile)).
    """
    recommender = _recommender_with_decoder()

    baseline = recommender.get_recommendations(
        feature_adjustments={},
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        return_debug=True,
    )
    rotated = recommender.get_recommendations(
        feature_adjustments={1: 1.0},  # push seed toward feature 1 (item 103)
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        reranking_strategy="latent-perturbation",
        reranking_params={"latent_perturbation_alpha": 0.9},
        return_debug=True,
    )

    assert rotated["debug"]["reranking_strategy"] == "latent-perturbation"
    # No additive SAE term in any item's score.
    for item in rotated["results"]:
        assert item["steering_score"] == 0.0
    # The perturbation has changed the cf scores compared to the
    # un-steered baseline.
    base_cf_by_id = {r["movie_id"]: r["cf_score"] for r in baseline["results"]}
    rotated_cf_by_id = {r["movie_id"]: r["cf_score"] for r in rotated["results"]}
    assert rotated_cf_by_id != base_cf_by_id


def test_constrained_subset_strategy_filters_out_non_conformant_items():
    """Items whose SAE score is below the threshold get -inf scores."""
    recommender = _recommender_with_decoder()

    results = recommender.get_recommendations(
        feature_adjustments={0: 1.0},  # only items 101 (sae=1) and 102 (sae=2) match
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        reranking_strategy="constrained-subset",
        reranking_params={"constrained_subset_tau": 0.5},  # τ × max(2.0) = 1.0
        return_debug=True,
    )

    assert results["debug"]["reranking_strategy"] == "constrained-subset"
    returned_ids = [r["movie_id"] for r in results["results"]]
    # Item 103 (sae=0) falls below the τ threshold → must not appear.
    assert 103 not in returned_ids
    assert set(returned_ids) == {101, 102}
    # No additive steering term in this strategy either.
    for item in results["results"]:
        assert item["steering_score"] == 0.0
    assert results["debug"]["constrained_subset_survivors"] == 2


def test_constrained_subset_strategy_falls_back_when_no_survivors():
    """If τ × max-sae filters out everything, ranking falls back to base."""
    recommender = _recommender_with_decoder()

    results = recommender.get_recommendations(
        # An adjustment that targets a feature no item uses → no
        # positive SAE scores anywhere → mask is empty.
        feature_adjustments={},
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        reranking_strategy="constrained-subset",
        reranking_params={"constrained_subset_tau": 0.99},
        return_debug=True,
    )

    assert len(results["results"]) == 3  # nothing was filtered out
    assert results["debug"]["reranking_strategy"] == "constrained-subset"


# Latent strategies: routing to the latent runtime (equations.md §11 and §12).


class _StubLatentRuntime:
    """Records the rank call; scores move item 103 to the top."""

    def __init__(self):
        self.calls = []

    def rank(self, seed, neuron_adjustments, alpha_max, *, operator="latent-share", beta=None, text_vector=None,
             step_per_action=False):
        # the same keywords as LatentRuntime.rank: the recommender passes the text request's vector (design A, the T
        # condition) as text_vector, None without a request, and step_per_action (latent-feature sliders)
        self.calls.append(
            {"adjustments": dict(neuron_adjustments), "alpha_max": alpha_max, "operator": operator, "beta": beta,
             "text_vector": None if text_vector is None else np.asarray(text_vector).tolist(),
             "step_per_action": step_per_action}
        )
        return {
            "base_scores": np.array([0.9, 0.5, 0.1]),
            "scores": np.array([0.9, 0.5, 1.2]),
            "cluster_values": {"cluster_7": 1.0},
            "moved_share": 0.1,
        }


def _latent_route(monkeypatch, strategy, params):
    stub = _StubLatentRuntime()
    monkeypatch.setattr(
        "server.plugins.steering.recommendation.latent_runtime.get_latent_runtime",
        lambda *_args, **_kwargs: stub,
    )
    recommender = _recommender_with_decoder()
    payload = recommender.get_recommendations(
        feature_adjustments={0: 2.0},
        n_items=3,
        exclude_items=[],
        allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32),
        reranking_strategy=strategy,
        reranking_params=params,
        return_debug=True,
    )
    return payload, stub.calls


def test_latent_additive_routes_to_the_latent_runtime_with_its_beta(monkeypatch):
    payload, calls = _latent_route(
        monkeypatch,
        " LATENT-ADDITIVE ",
        {"latent_share_alpha_max": 0.2, "latent_additive_beta": 5.5},
    )
    assert calls == [
        {"adjustments": {0: 2.0}, "alpha_max": 0.2, "operator": "latent-additive", "beta": 5.5, "text_vector": None,
         "step_per_action": False}
    ]
    assert [r["movie_id"] for r in payload["results"]] == [103, 101, 102]
    debug = payload["debug"]
    assert debug["reranking_strategy"] == "latent-additive"
    assert debug["blend_strategy"] == "latent-additive"
    assert debug["latent_additive_beta"] == 5.5
    assert debug["latent_additive_moved_share"] == 0.1
    assert debug["latent_additive_cluster_values"] == {"cluster_7": 1.0}
    assert not [key for key in debug if key.startswith("latent_share_")]
    # The generic keys the service logs are still there.
    assert debug["influence_level"] == "Medium impact"
    assert debug["steering_ratio"] == 0.1
    assert debug["adaptive_gamma"] == 0.0 and debug["steering_clamp"] == 0.0


def test_latent_additive_beta_defaults_to_the_constant(monkeypatch):
    from server.plugins.steering.constants import DEFAULT_LATENT_ADDITIVE_BETA

    payload, calls = _latent_route(monkeypatch, "latent-additive", None)
    assert calls[0]["beta"] == DEFAULT_LATENT_ADDITIVE_BETA == 3.7
    assert payload["debug"]["latent_additive_beta"] == 3.7


def test_latent_share_debug_payload_keeps_its_keys(monkeypatch):
    payload, calls = _latent_route(monkeypatch, "latent-share", {"latent_share_alpha_max": 0.3})
    assert calls[0]["operator"] == "latent-share" and calls[0]["alpha_max"] == 0.3
    assert list(payload["debug"]) == [
        "blend_strategy",
        "reranking_strategy",
        "cf_weight",
        "genre_weight",
        "prior_tiebreak_weight",
        "adaptive_gamma",
        "steering_clamp",
        "steering_ratio",
        "influence_level",
        "latent_share_alpha_max",
        "latent_share_moved_share",
        "latent_share_cluster_values",
        "latent_perturbation_alpha",
        "constrained_subset_tau",
        "constrained_subset_survivors",
        "top_up",
        "top_down",
    ]
    assert payload["debug"]["reranking_strategy"] == "latent-share"
    assert payload["debug"]["latent_share_alpha_max"] == 0.3


def test_latent_additive_without_a_seed_skips_the_latent_runtime(monkeypatch):
    stub = _StubLatentRuntime()
    monkeypatch.setattr(
        "server.plugins.steering.recommendation.latent_runtime.get_latent_runtime",
        lambda *_args, **_kwargs: stub,
    )
    payload = _recommender_with_decoder().get_recommendations(
        feature_adjustments={0: 1.0},
        n_items=3,
        allowed_ids={101, 102, 103},
        seed_embedding=None,
        reranking_strategy="latent-additive",
        return_debug=True,
    )
    # Same as latent-share: the generic path, which has no latent branch.
    assert stub.calls == []
    assert payload["debug"]["reranking_strategy"] == "latent-additive"


# Latent strategies: config normalisation and gating.


def test_latent_additive_config_is_accepted_with_its_beta_knob():
    from server.plugins.steering.study_config import (
        get_reranking_settings,
        normalize_reranking_strategy,
        normalize_study_config,
    )

    for raw in ("latent-additive", "LATENT-ADDITIVE ", " Latent-Additive"):
        assert normalize_reranking_strategy(raw) == "latent-additive"
    conf = normalize_study_config(
        {
            "reranking_strategy": "LATENT-ADDITIVE ",
            "models": [
                {"id": "a", "latent_additive_beta": 5.0},
                {"id": "b"},
            ],
        }
    )
    assert conf["reranking_strategy"] == "latent-additive"
    assert conf["models"][0]["latent_additive_beta"] == 5.0  # survives normalisation
    strategy, params = get_reranking_settings(conf, conf["models"][1])
    assert strategy == "latent-additive"
    assert params["latent_additive_beta"] == 3.7
    # The other knobs are unchanged.
    assert params["latent_share_alpha_max"] == 0.2
    assert params["latent_perturbation_alpha"] == 0.3
    assert params["constrained_subset_tau"] == 0.25
    # Approach level wins over study level, which wins over the constant.
    conf["latent_additive_beta"] = 4.2
    assert get_reranking_settings(conf, conf["models"][0])[1]["latent_additive_beta"] == 5.0
    assert get_reranking_settings(conf, conf["models"][1])[1]["latent_additive_beta"] == 4.2


def test_both_latent_strategies_enable_grounded_text_and_suggestions():
    from server.plugins.steering.constants import (
        LATENT_STRATEGIES,
        SUPPORTED_RERANKING_STRATEGIES,
        is_latent_strategy,
    )
    from server.plugins.steering.modalities.text_grounded import is_grounded

    assert LATENT_STRATEGIES == {
        "latent-share",
        "latent-additive",
        "latent-centroid",
        "latent-encoder",
        "latent-feature",
    }
    assert LATENT_STRATEGIES <= SUPPORTED_RERANKING_STRATEGIES
    for strategy in (
        "latent-share",
        "latent-additive",
        "latent-centroid",
        "latent-encoder",
        "latent-feature",
        " Latent-Additive ",
    ):
        assert is_latent_strategy(strategy)
        assert is_grounded({"reranking_strategy": strategy})
    for strategy in ("feature-conditioned", "latent-perturbation", "constrained-subset", None, ""):
        assert not is_latent_strategy(strategy)
        assert not is_grounded({"reranking_strategy": strategy})
    assert not is_grounded(None)


def test_latent_encoder_routes_to_the_runtime_with_its_beta(monkeypatch):
    payload, calls = _latent_route(monkeypatch, "latent-encoder", None)
    assert calls[0]["operator"] == "latent-encoder" and calls[0]["beta"] == 12.0123
    assert payload["debug"]["latent_encoder_beta"] == 12.0123
    assert "latent_encoder_moved_share" in payload["debug"]
    payload, calls = _latent_route(monkeypatch, "latent-encoder", {"latent_encoder_beta": 5.0})
    assert calls[0]["beta"] == 5.0
    _, calls = _latent_route(monkeypatch, "latent-centroid", None)
    assert calls[0]["beta"] == 2.15


def test_the_text_requests_vector_reaches_the_latent_runtime_unchanged(monkeypatch):
    """The T condition (design A): reranking_params["text_vector"] goes to LatentRuntime.rank as text_vector, for the
    step operators that add it (centroid, encoder); without a request it is None."""
    _, calls = _latent_route(monkeypatch, "latent-centroid", {"text_vector": [0.5, -0.25]})
    assert calls[0]["text_vector"] == [0.5, -0.25] and calls[0]["operator"] == "latent-centroid"
    _, calls = _latent_route(monkeypatch, "latent-encoder", {"text_vector": [1.0, 0.0]})
    assert calls[0]["text_vector"] == [1.0, 0.0]
    _, calls = _latent_route(monkeypatch, "latent-centroid", None)
    assert calls[0]["text_vector"] is None
