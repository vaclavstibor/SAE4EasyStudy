"""Semantic cluster registry and label deduplication helpers."""

import json
import os
import re

from ..constants import (
    CATALOGUE_INTERVENTION_AWARE,
    CATALOGUE_MERGED,
    DEFAULT_TOPK_SAE_MODEL_ID,
    FUZZY_LABEL_JACCARD_THRESHOLD,
    INTERVENTION_AWARE_POOL,
)

SEMANTIC_CLUSTERS_CACHE = {}
SLIDER_POOL_CACHE = {}
INTERVENTION_AWARE_CACHE = {}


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
    if pool == INTERVENTION_AWARE_POOL:  # a catalogue of its own: every one of its features is offered
        result = frozenset(c["cluster_id"] for c in load_intervention_aware_catalogue(resolved)["clusters"])
        SLIDER_POOL_CACHE[key] = result
        return result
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


def feature_cluster_id(unit) -> str:
    """The control id of one SAE feature in the intervention-aware catalogue."""
    return f"feature_{int(unit)}"


def load_intervention_aware_catalogue(model_id: str = None) -> dict:
    """The intervention-aware catalogue (slider_pools/intervention_aware_<sae>.json, written by
    bench-taste/n4_catalogue_export.py of the thesis repository): ONE control per SAE feature, with the name written
    from the effect of its steering step. Returns the registry shape of ``load_semantic_clusters`` plus
    ``feature_names``: {feature: {"label", "description", "in_catalogue"}} for every named feature, used only to name
    a dictionary direction in a read-only explanation (features outside the catalogue are never offered as controls).
    Fails loudly when the file is missing or inconsistent: a study that asks for this catalogue must never fall back
    to the merged concepts. Features are never merged by name; equal labels stay separate controls."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if resolved in INTERVENTION_AWARE_CACHE:
        return INTERVENTION_AWARE_CACHE[resolved]
    path = slider_pool_path(INTERVENTION_AWARE_POOL, resolved)
    if not os.path.exists(path):
        raise RuntimeError(
            f"Intervention-aware catalogue not found: {path} (bench-taste/n4_catalogue_export.py writes it)."
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rows = raw.get("features", [])
    units = [int(r["unit"]) for r in rows]
    consistent = (
        raw.get("pool") == INTERVENTION_AWARE_POOL
        and raw.get("model_id") == resolved
        and len(units) == len(set(units)) == raw.get("count")
        and bool(units)
        and all(r.get("cluster_id") == feature_cluster_id(r["unit"]) and str(r.get("label", "")).strip() for r in rows)
    )
    if not consistent:
        raise RuntimeError(f"Intervention-aware catalogue {path} does not match its header (pool, model_id, count, ids).")
    # Features that share a label are never merged. Each shows its label with one of its most promoted movies
    # ("Label · e.g. Movie"; the file's "example"), so that two controls never look the same on the page. The name
    # written by the naming model stays in "name".
    label_count = {}
    for r in rows:
        label_count[r["label"].lower()] = label_count.get(r["label"].lower(), 0) + 1
    clusters, cluster_map, neuron_to_cluster, feature_names = [], {}, {}, {}
    shown_labels = set()
    for r in rows:
        unit = int(r["unit"])
        cid = feature_cluster_id(unit)
        shares = label_count[r["label"].lower()] > 1
        if shares and not str(r.get("example", "")).strip():
            raise RuntimeError(f"Intervention-aware catalogue {path}: feature {unit} shares its label and has no example.")
        shown = f"{r['label']} · e.g. {r['example']}" if shares else r["label"]
        if shown.lower() in shown_labels:
            raise RuntimeError(f"Intervention-aware catalogue {path}: two controls would show the same text ({shown}).")
        shown_labels.add(shown.lower())
        clusters.append(
            {
                "cluster_id": cid,
                "label": shown,
                "name": r["label"],
                "description": r.get("description", ""),
                "neuron_ids": [unit],
                "support": 1,
            }
        )
        cluster_map[cid] = [unit]
        neuron_to_cluster[unit] = cid
        feature_names[unit] = {"label": shown, "description": r.get("description", ""), "in_catalogue": True}
    for unit, r in (raw.get("other_names") or {}).items():
        unit = int(unit)
        if unit in feature_names:
            raise RuntimeError(f"Intervention-aware catalogue {path}: feature {unit} is listed twice.")
        feature_names[unit] = {"label": r["label"], "description": r.get("description", ""), "in_catalogue": False}
    result = {
        "clusters": clusters,
        "cluster_map": cluster_map,
        "neuron_to_cluster": neuron_to_cluster,
        "feature_names": feature_names,
        "catalogue": CATALOGUE_INTERVENTION_AWARE,
    }
    INTERVENTION_AWARE_CACHE[resolved] = result
    print(f"[clusters] Intervention-aware catalogue: {len(clusters)} features (one control each) from {path}")
    return result


def load_semantic_clusters(model_id: str = None, catalogue: str = None) -> dict:
    """The concept registry of a catalogue (recommendation/catalogue.py). ``catalogue`` None = the catalogue of the
    study of this request (the merged concepts outside a request)."""
    from .catalogue import normalize_catalogue

    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if normalize_catalogue(catalogue) == CATALOGUE_INTERVENTION_AWARE:
        return load_intervention_aware_catalogue(resolved)
    if resolved in SEMANTIC_CLUSTERS_CACHE:
        return SEMANTIC_CLUSTERS_CACHE[resolved]

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    path = os.path.join(data_dir, f"semantic_merged_{resolved}.json")
    if not os.path.exists(path):
        raise RuntimeError(f"Semantic clusters not found: {path}. Copy from labeling/artifacts/.")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    clusters = []
    cluster_map = {}
    neuron_to_cluster = {}
    for cluster in raw.get("clusters", []):
        cluster_id = cluster["cluster_id"]
        neuron_ids = [int(n) for n in cluster["neuron_ids"]]
        clusters.append(
            {
                "cluster_id": cluster_id,
                "label": cluster["label"],
                "description": cluster.get("description", ""),
                "neuron_ids": neuron_ids,
                "support": cluster.get("support", len(neuron_ids)),
            }
        )
        cluster_map[cluster_id] = neuron_ids
        for neuron_id in neuron_ids:
            neuron_to_cluster[neuron_id] = cluster_id

    result = {
        "clusters": clusters,
        "cluster_map": cluster_map,
        "neuron_to_cluster": neuron_to_cluster,
        "catalogue": CATALOGUE_MERGED,
    }
    SEMANTIC_CLUSTERS_CACHE[resolved] = result
    print(
        f"[clusters] Loaded {len(clusters)} clusters "
        f"({sum(len(v) for v in cluster_map.values())} neurons) from {path}"
    )
    return result
