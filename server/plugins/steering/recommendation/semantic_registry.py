"""Semantic cluster registry and label deduplication helpers."""

import json
import os
import re

from ..constants import DEFAULT_TOPK_SAE_MODEL_ID, FUZZY_LABEL_JACCARD_THRESHOLD

SEMANTIC_CLUSTERS_CACHE = {}
UNIT_CLUSTERS_CACHE = {}
SLIDER_POOL_CACHE = {}

#: The two cluster maps: the concepts of the first naming round ("cluster_<n>", several units each; data/) and the
#: single units of the second ("unit_<n>", one unit each; slider_pools/units_<sae>.json). A study uses one of them.
REGISTRY_CONCEPT = "concept"
REGISTRY_UNIT = "unit"


def normalize_label(label: str) -> str:
    return " ".join(label.lower().split())


def label_word_set(label: str) -> set:
    return {w for w in re.split(r"[\s·\-–—/,&]+", label.lower()) if len(w) > 2}


def is_near_duplicate_label(new_label: str, existing_labels: set) -> bool:
    norm = normalize_label(new_label)
    if norm in existing_labels:
        return True
    new_words = label_word_set(new_label)
    if not new_words:
        return False
    for existing in existing_labels:
        ex_words = label_word_set(existing)
        if not ex_words:
            continue
        intersection = new_words & ex_words
        union = new_words | ex_words
        if len(intersection) / len(union) >= FUZZY_LABEL_JACCARD_THRESHOLD:
            return True
    return False


def expand_feature_adjustments(raw_adjustments: dict, cluster_map: dict = None) -> dict:
    feature_adjustments = {}
    cluster_map = cluster_map or {}
    for key, val in (raw_adjustments or {}).items():
        delta = float(val)
        if abs(delta) < 0.0001:
            continue
        neuron_ids = cluster_map.get(key)
        if neuron_ids:
            for nid in neuron_ids:
                skey = str(nid)
                feature_adjustments[skey] = feature_adjustments.get(skey, 0.0) + delta
        else:
            feature_adjustments[key] = feature_adjustments.get(key, 0.0) + delta
    return feature_adjustments


def slider_pool_path(pool: str, model_id: str = None) -> str:
    """slider_pools/<pool>_<model>.json: tracked in git, unlike data/ (gitignored; replaced by a volume in Docker)."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    return os.path.join(os.path.dirname(__file__), "..", "slider_pools", f"{pool}_{resolved}.json")


def load_slider_pool(pool: str, model_id: str = None) -> frozenset:
    """The cluster ids of a slider pool (study option ``slider_pool``). Fails loudly when the file is missing or
    inconsistent: a study that asks for a pool must never fall back to every concept."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    key = (pool, resolved)
    if key in SLIDER_POOL_CACHE:
        return SLIDER_POOL_CACHE[key]
    path = slider_pool_path(pool, resolved)
    if not os.path.exists(path):
        raise RuntimeError(f"Slider pool not found: {path} (bench-taste/k_slider_pool_export.py writes it).")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    ids = [str(cid) for cid in raw.get("cluster_ids", [])]
    consistent = len(set(ids)) == len(ids) == raw.get("count")
    if raw.get("pool") != pool or raw.get("model_id") != resolved or not consistent or not ids:
        raise RuntimeError(f"Slider pool {path} does not match its header (pool, model_id, count).")
    result = frozenset(ids)
    SLIDER_POOL_CACHE[key] = result
    print(f"[clusters] Slider pool {pool}: {len(result)} concepts from {path}")
    return result


def units_path(model_id: str = None) -> str:
    """slider_pools/units_<model>.json: the single-unit registry (tracked in git; bench-taste/k_unit_registry_export.py)."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    return os.path.join(os.path.dirname(__file__), "..", "slider_pools", f"units_{resolved}.json")


def _registry_from_clusters(raw_clusters) -> dict:
    clusters = []
    cluster_map = {}
    neuron_to_cluster = {}
    for cluster in raw_clusters:
        cluster_id = cluster["cluster_id"]
        neuron_ids = [int(n) for n in cluster["neuron_ids"]]
        row = {
            "cluster_id": cluster_id,
            "label": cluster["label"],
            "description": cluster.get("description", ""),
            "neuron_ids": neuron_ids,
            "support": cluster.get("support", len(neuron_ids)),
        }
        if "mark" in cluster:  # the single-unit registry: the second round's coherence mark of the unit
            row["mark"] = cluster["mark"]
        clusters.append(row)
        cluster_map[cluster_id] = neuron_ids
        for neuron_id in neuron_ids:
            neuron_to_cluster[neuron_id] = cluster_id
    return {"clusters": clusters, "cluster_map": cluster_map, "neuron_to_cluster": neuron_to_cluster}


def load_unit_clusters(model_id: str = None) -> dict:
    """The second cluster map: every SAE unit its own concept, with the whole-set name, description and mark. Same
    structure as ``load_semantic_clusters`` (plus ``mark`` per cluster); fails loudly when the file is missing or odd."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if resolved in UNIT_CLUSTERS_CACHE:
        return UNIT_CLUSTERS_CACHE[resolved]
    path = units_path(resolved)
    if not os.path.exists(path):
        raise RuntimeError(f"Unit registry not found: {path} (bench-taste/k_unit_registry_export.py writes it).")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result = _registry_from_clusters(raw.get("clusters", []))
    units = sorted(n for ns in result["cluster_map"].values() for n in ns)
    single = all(len(ns) == 1 and cid == "unit_%d" % ns[0] for cid, ns in result["cluster_map"].items())
    if raw.get("registry") != REGISTRY_UNIT or raw.get("model_id") != resolved or not single or not units \
            or units != sorted(set(units)):
        raise RuntimeError(f"Unit registry {path} does not match its header (registry, model_id, one unit per concept).")
    UNIT_CLUSTERS_CACHE[resolved] = result
    print(f"[clusters] Loaded {len(result['clusters'])} single-unit concepts from {path}")
    return result


def load_semantic_clusters(model_id: str = None, registry: str = REGISTRY_CONCEPT) -> dict:
    """The cluster registry a study uses: the concepts (default) or, with ``registry="unit"``, the single units."""
    if registry == REGISTRY_UNIT:
        return load_unit_clusters(model_id)
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if resolved in SEMANTIC_CLUSTERS_CACHE:
        return SEMANTIC_CLUSTERS_CACHE[resolved]

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    path = os.path.join(data_dir, f"semantic_merged_{resolved}.json")
    if not os.path.exists(path):
        raise RuntimeError(f"Semantic clusters not found: {path}. Copy from labeling/artifacts/.")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    result = _registry_from_clusters(raw.get("clusters", []))
    SEMANTIC_CLUSTERS_CACHE[resolved] = result
    print(
        f"[clusters] Loaded {len(result['clusters'])} clusters "
        f"({sum(len(v) for v in result['cluster_map'].values())} neurons) from {path}"
    )
    return result
