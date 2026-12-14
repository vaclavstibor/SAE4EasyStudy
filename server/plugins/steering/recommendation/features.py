"""Feature selection pipeline for steering controls."""

import numpy as np

from ..constants import DEFAULT_TOPK_SAE_MODEL_ID
from ..study_config import concept_catalogue_of, normalize_feature_selection_algorithm, slider_pool_of
from ..constants import CATALOGUE_INTERVENTION_AWARE_ALL
from .semantic_registry import evidence_fields, load_semantic_clusters


def select_cluster_features(model_id: str = None, top_k: int = 21, pool=None, catalogue=None) -> list:
    """``pool``: the cluster ids that may be offered (the study's slider pool), None = all; every rule below
    applies unchanged to the pool's concepts. ``catalogue``: the study's concept catalogue (None = this request's)."""
    import re as _re

    from .llm_labels import get_llm_labels

    stop_words = {
        "the",
        "and",
        "of",
        "in",
        "a",
        "an",
        "to",
        "for",
        "with",
        "on",
        "at",
        "by",
        "from",
        "its",
        "that",
        "this",
        "but",
        "or",
        "as",
    }

    effective_model_id = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    semantic_clusters = load_semantic_clusters(effective_model_id, catalogue)
    neuron_stats = get_llm_labels(model_id=effective_model_id)

    candidates = []
    for cluster in semantic_clusters["clusters"]:
        if pool is not None and cluster["cluster_id"] not in pool:
            continue
        label = cluster["label"]
        if not label:
            continue
        neuron_ids = cluster["neuron_ids"]
        total_act = 0
        selectivities = []
        for neuron_id in neuron_ids:
            info = neuron_stats.get(neuron_id, {})
            total_act += info.get("activation_count", 0)
            selectivity = info.get("selectivity", 0)
            if selectivity > 0:
                selectivities.append(selectivity)
        mean_selectivity = np.mean(selectivities) if selectivities else 0
        if total_act < 50 or mean_selectivity < 0.3:
            continue
        candidates.append(
            {
                "cluster_id": cluster["cluster_id"],
                "label": label,
                "description": cluster.get("description", ""),
                "neuron_ids": neuron_ids,
                "score": mean_selectivity * np.log(total_act + 1),
                "total_act": total_act,
                "name": cluster.get("name", label),
                "rule_text": cluster.get("rule_text", label),
                **evidence_fields(cluster),
            }
        )

    candidates.sort(key=lambda x: -x["score"])
    # the word rule below reads the name; in the all-features catalogue a shared name carries a cue ("· feature 12"), whose
    # words would otherwise count against the rule. The study catalogue keeps its rule on the text it read before every
    # slider got an example movie ("rule_text": the movie only beside a shared name), so the sliders offered are unchanged.
    words_from = "name" if semantic_clusters.get("catalogue") == CATALOGUE_INTERVENTION_AWARE_ALL else "rule_text"

    selected = []
    used_words = {}
    max_word_uses = 2

    for candidate in candidates:
        if len(selected) >= top_k:
            break
        words = {
            word
            for word in _re.split(r"[\s·\-–—/,&]+", candidate[words_from].lower())
            if len(word) > 2 and word not in stop_words
        }
        if any(used_words.get(word, 0) >= max_word_uses for word in words):
            continue
        selected.append(candidate)
        for word in words:
            used_words[word] = used_words.get(word, 0) + 1

    features = []
    for item in selected:
        features.append(
            {
                "id": item["cluster_id"],
                "label": item["label"],
                "category": "latent",
                "description": item["description"],
                "member_ids": item["neuron_ids"],
                "activation": 0.5,
                "movie_count": item["total_act"],
                **evidence_fields(item),
            }
        )
    features.sort(key=lambda feature: -feature["movie_count"])
    return features


def get_sae_features(top_k: int = 21, model_id: str = None, pool=None, catalogue=None) -> list:
    effective_model_id = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    features = select_cluster_features(model_id=effective_model_id, top_k=top_k, pool=pool, catalogue=catalogue)
    print(f"[get_sae_features] Selected {len(features)} cluster features")
    return features


def personalized_features(
    selected_movies: list, model_id: str = None, num_sliders: int = 21, pool=None, catalogue=None
) -> list:
    import re as _re

    import torch as _torch

    from .sae_recommender import get_sae_recommender

    if not selected_movies:
        return get_sae_features(top_k=num_sliders, model_id=model_id, pool=pool, catalogue=catalogue)

    effective_model_id = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    recommender = get_sae_recommender(model_id=effective_model_id)
    recommender.load()

    if recommender.item_features is None or recommender.item_ids is None:
        return get_sae_features(top_k=num_sliders, model_id=model_id, pool=pool, catalogue=catalogue)

    id_to_idx = {int(mid): i for i, mid in enumerate(recommender.item_ids)}
    activations = []
    for movie_id in selected_movies:
        idx = id_to_idx.get(int(movie_id))
        if idx is not None:
            activation = recommender.item_features[idx]
            if isinstance(activation, _torch.Tensor):
                activation = activation.cpu().numpy()
            activations.append(activation)

    if not activations:
        return get_sae_features(top_k=num_sliders, model_id=model_id, pool=pool, catalogue=catalogue)

    mean_act = np.mean(activations, axis=0)
    print(f"[personalized_features] {len(activations)}/{len(selected_movies)} movies matched")

    semantic_clusters = load_semantic_clusters(effective_model_id, catalogue)
    stop_words = {
        "the",
        "and",
        "of",
        "in",
        "a",
        "an",
        "to",
        "for",
        "with",
        "on",
        "at",
        "by",
        "from",
        "its",
        "that",
        "this",
        "but",
        "or",
        "as",
    }

    candidates = []
    for cluster in semantic_clusters["clusters"]:
        if pool is not None and cluster["cluster_id"] not in pool:
            continue
        neuron_ids = cluster["neuron_ids"]
        cluster_score = float(np.mean([mean_act[n] for n in neuron_ids if n < len(mean_act)]))
        if cluster_score <= 0:
            continue
        total_act = sum(mean_act[n] for n in neuron_ids if n < len(mean_act))
        candidates.append(
            {
                "cluster_id": cluster["cluster_id"],
                "label": cluster["label"],
                "description": cluster.get("description", ""),
                "neuron_ids": neuron_ids,
                "score": cluster_score,
                "total_act": int(total_act * 100),
                "name": cluster.get("name", cluster["label"]),
                "rule_text": cluster.get("rule_text", cluster["label"]),
                **evidence_fields(cluster),
            }
        )

    candidates.sort(key=lambda x: -x["score"])
    # the word rule below reads the name; in the all-features catalogue a shared name carries a cue ("· feature 12"), whose
    # words would otherwise count against the rule. The study catalogue keeps its rule on the text it read before every
    # slider got an example movie ("rule_text": the movie only beside a shared name), so the sliders offered are unchanged.
    words_from = "name" if semantic_clusters.get("catalogue") == CATALOGUE_INTERVENTION_AWARE_ALL else "rule_text"

    selected = []
    used_words = {}
    max_word_uses = 2

    for candidate in candidates:
        if len(selected) >= num_sliders:
            break
        words = {
            word
            for word in _re.split(r"[\s·\-–—/,&]+", candidate[words_from].lower())
            if len(word) > 2 and word not in stop_words
        }
        if any(used_words.get(word, 0) >= max_word_uses for word in words):
            continue
        selected.append(candidate)
        for word in words:
            used_words[word] = used_words.get(word, 0) + 1

    if selected:
        print(
            f"[personalized_features] {len(selected)} clusters "
            f"(top: {selected[0]['label']} score={selected[0]['score']:.4f})"
        )

    features = []
    for item in selected:
        features.append(
            {
                "id": item["cluster_id"],
                "label": item["label"],
                "category": "latent",
                "description": item["description"],
                "member_ids": item["neuron_ids"],
                "activation": 0.5,
                "movie_count": item["total_act"],
                **evidence_fields(item),
            }
        )
    return features


def select_slider_features(
    selected_movies: list, conf: dict, active_model_cfg: dict, num_sliders: int
) -> list:
    algorithm = normalize_feature_selection_algorithm(
        active_model_cfg.get("feature_selection_algorithm", conf.get("feature_selection_algorithm"))
    )
    active_sae_model_id = active_model_cfg.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    pool = slider_pool_of(conf, active_model_cfg)
    catalogue = concept_catalogue_of(conf)
    if algorithm == "global_label_topk":
        return get_sae_features(top_k=num_sliders, model_id=active_sae_model_id, pool=pool, catalogue=catalogue)
    return personalized_features(
        selected_movies=selected_movies,
        model_id=active_sae_model_id,
        num_sliders=num_sliders,
        pool=pool,
        catalogue=catalogue,
    )
