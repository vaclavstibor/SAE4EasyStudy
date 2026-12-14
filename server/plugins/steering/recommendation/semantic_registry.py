"""Semantic cluster registry and label deduplication helpers."""

import json
import os
import re

from ..constants import (
    CATALOGUE_INTERVENTION_AWARE,
    CATALOGUE_INTERVENTION_AWARE_ALL,
    CATALOGUE_MERGED,
    DEFAULT_TOPK_SAE_MODEL_ID,
    EVIDENCE_LIMITED,
    EVIDENCE_SELECTED,
    FUZZY_LABEL_JACCARD_THRESHOLD,
    INTERVENTION_AWARE_ALL_POOL,
    INTERVENTION_AWARE_POOL,
    NAME_STATUS_CATALOGUE,
    NAME_STATUS_LIMITED,
    NAME_STATUS_UNNAMED,
)

SEMANTIC_CLUSTERS_CACHE = {}
SLIDER_POOL_CACHE = {}
INTERVENTION_AWARE_CACHE = {}
INTERVENTION_AWARE_ALL_CACHE = {}


def has_limited_evidence(entry) -> bool:
    """The ONE decision "does this name get the mark" on the server: True for a catalogue row or a feature name whose
    ``evidence`` is "limited". The page decides the same way, in one function of its own (``evidenceMarkHtml`` in
    templates/steering_interface.html); both read the field ``evidence``, nothing else."""
    return str((entry or {}).get("evidence") or "").strip().lower() == EVIDENCE_LIMITED


def evidence_fields(entry) -> dict:
    """The field a catalogue row carries into a page row: ``{"evidence": "limited"}`` for a name with limited evidence,
    nothing otherwise (so a row of the study catalogue is the same as before the field existed)."""
    return {"evidence": EVIDENCE_LIMITED} if has_limited_evidence(entry) else {}


def name_status(entry) -> str:
    """Where a feature stands in the names catalogue: ``study_catalogue``, ``limited_evidence`` (a named feature outside
    the study catalogue; the one with the mark) or ``unnamed`` (``entry`` None: the catalogue has no name for it)."""
    if not entry:
        return NAME_STATUS_UNNAMED
    return NAME_STATUS_LIMITED if has_limited_evidence(entry) else NAME_STATUS_CATALOGUE


def feature_trace(feature_names, unit, on_slider=False) -> dict:
    """What a log row says about one SAE feature (the decoder row ``unit``), from the catalogue's ``feature_names``:
    ``feature`` (the integer), ``label`` (the exact string the page shows; "Feature n (no name)" for an unnamed
    feature), ``name`` (the plain intervention-aware name, None when unnamed) and ``name_status``. Empty when the
    catalogue has no feature names (the earlier catalogues group features into concepts). ``on_slider``: the row is
    about a slider, whose text carries the example movie of the feature; a read-only bar shows the name alone."""
    if not feature_names:
        return {}
    info = feature_names.get(int(unit))
    shown = (info.get("slider_label") if on_slider else None) or info["label"] if info else None
    return {
        "feature": int(unit),
        "label": shown if info else f"Feature {int(unit)} (no name)",
        "name": (info.get("name") or info["label"]) if info else None,
        "name_status": name_status(info),
    }


def bar_trace_fields(row) -> dict:
    """The fields a read-only bar carries from the runtime into the page and the log: the trace of its feature and
    ``evidence`` "limited" for the mark. A row without them (the earlier catalogues) gives nothing."""
    row = row or {}
    out = {k: row[k] for k in ("feature", "name", "name_status") if k in row}
    if has_limited_evidence(row) or row.get("name_status") == NAME_STATUS_LIMITED:
        out["evidence"] = EVIDENCE_LIMITED
    return out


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
    if pool in (INTERVENTION_AWARE_POOL, INTERVENTION_AWARE_ALL_POOL):  # a catalogue of its own: every feature is offered
        catalogue = (load_intervention_aware_catalogue if pool == INTERVENTION_AWARE_POOL
                     else load_intervention_aware_all_catalogue)(resolved)
        result = frozenset(c["cluster_id"] for c in catalogue["clusters"])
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


def _read_intervention_aware_file(resolved: str):
    """``(path, raw, rows)`` of slider_pools/intervention_aware_<sae>.json; fails loudly when it is missing or does not
    match its header."""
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
    return path, raw, rows


def load_intervention_aware_catalogue(model_id: str = None) -> dict:
    """The intervention-aware catalogue (slider_pools/intervention_aware_<sae>.json, written by
    bench-taste/n4_catalogue_export.py of the thesis repository): ONE control per SAE feature, with the name written
    from the effect of its steering step. Returns the registry shape of ``load_semantic_clusters`` plus
    ``feature_names``: {feature: {"label" (as shown), "name" (plain), "description", "in_catalogue", "evidence"}} for every named feature, used only to name
    a dictionary direction in a read-only explanation (features outside the catalogue are never offered as controls).
    Fails loudly when the file is missing or inconsistent: a study that asks for this catalogue must never fall back
    to the merged concepts. Features are never merged by name; equal labels stay separate controls."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if resolved in INTERVENTION_AWARE_CACHE:
        return INTERVENTION_AWARE_CACHE[resolved]
    path, raw, rows = _read_intervention_aware_file(resolved)
    # Features that share a label are never merged. A slider shows its label with one of the feature's most promoted
    # movies ("Label · e.g. Movie"; the file's "example") whenever the file gives one: since 2026-12-14 it does for
    # every feature (the supervisor's feedback: the example on every slider), and a feature that shares its label must
    # have one, so that two controls never look the same on the page. The name written by the naming model stays in
    # "name". "rule_text" is the text as it was shown before that date (the movie only where the label is shared): the
    # word rule that picks the sliders of a screen (features.py) reads it, so the same sliders are offered as before.
    # The read-only bars of a text or example step show the name alone (the author, 2026-12-14: the example on sliders
    # only, and never beside some bars and not others; a bar can name any of the 1,023 named features and only these
    # 456 have an example): ``feature_names`` keeps the name as "label" and the slider's own text as "slider_label"
    # (the log of a slider step). Two bars of one request can therefore carry the same name.
    label_count = {}
    for r in rows:
        label_count[r["label"].lower()] = label_count.get(r["label"].lower(), 0) + 1
    clusters, cluster_map, neuron_to_cluster, feature_names = [], {}, {}, {}
    shown_labels = set()
    for r in rows:
        unit = int(r["unit"])
        cid = feature_cluster_id(unit)
        shares = label_count[r["label"].lower()] > 1
        example = str(r.get("example", "")).strip()
        if shares and not example:
            raise RuntimeError(f"Intervention-aware catalogue {path}: feature {unit} shares its label and has no example.")
        shown = f"{r['label']} · e.g. {example}" if example else r["label"]
        rule_text = shown if shares else r["label"]
        if shown.lower() in shown_labels:
            raise RuntimeError(f"Intervention-aware catalogue {path}: two controls would show the same text ({shown}).")
        shown_labels.add(shown.lower())
        clusters.append(
            {
                "cluster_id": cid,
                "label": shown,
                "name": r["label"],
                "rule_text": rule_text,
                "description": r.get("description", ""),
                "neuron_ids": [unit],
                "support": 1,
                "evidence": EVIDENCE_SELECTED,
            }
        )
        cluster_map[cid] = [unit]
        neuron_to_cluster[unit] = cid
        feature_names[unit] = {"label": r["label"], "slider_label": shown, "name": r["label"],
                               "description": r.get("description", ""), "in_catalogue": True, "evidence": EVIDENCE_SELECTED}
    for unit, r in (raw.get("other_names") or {}).items():
        unit = int(unit)
        if unit in feature_names:
            raise RuntimeError(f"Intervention-aware catalogue {path}: feature {unit} is listed twice.")
        feature_names[unit] = {"label": r["label"], "name": r["label"], "description": r.get("description", ""),
                               "in_catalogue": False, "evidence": EVIDENCE_LIMITED}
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


def load_intervention_aware_all_catalogue(model_id: str = None) -> dict:
    """EXPERIMENTAL (study option ``slider_pool = "intervention_aware_all"``, custom configurations only): every named
    SAE feature of slider_pools/intervention_aware_<sae>.json is a control, one slider each: the 456 features of the study
    catalogue (``evidence`` "selected") and the 567 of ``other_names`` (``evidence`` "limited"; ``in_catalogue`` stays
    False for them in ``feature_names``). Features are never merged by name. A name shared by several features shows its
    example movie ("Name · e.g. Movie") when the feature has one, else its SAE feature number ("Name · feature 123"), so
    that no two controls show the same text; loading fails loudly when two would. An unnamed feature is never offered.
    The study catalogue (``load_intervention_aware_catalogue``) is not touched."""
    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    if resolved in INTERVENTION_AWARE_ALL_CACHE:
        return INTERVENTION_AWARE_ALL_CACHE[resolved]
    path, raw, rows = _read_intervention_aware_file(resolved)
    named = [(int(r["unit"]), r["label"], r.get("description", ""), str(r.get("example", "")).strip(), EVIDENCE_SELECTED)
             for r in rows]
    seen = {u for u, *_ in named}
    for unit, r in sorted((int(u), r) for u, r in (raw.get("other_names") or {}).items()):
        if unit in seen:
            raise RuntimeError(f"Intervention-aware catalogue {path}: feature {unit} is listed twice.")
        seen.add(unit)
        if str(r.get("label", "")).strip():  # an unnamed feature is never offered
            named.append((unit, r["label"], r.get("description", ""), str(r.get("example", "")).strip(), EVIDENCE_LIMITED))
    label_count = {}
    for _unit, label, *_rest in named:
        label_count[label.lower()] = label_count.get(label.lower(), 0) + 1
    clusters, cluster_map, neuron_to_cluster, feature_names, shown_labels = [], {}, {}, {}, set()
    for unit, label, description, example, evidence in named:
        cid = feature_cluster_id(unit)
        shown = label
        if label_count[label.lower()] > 1:
            shown = f"{label} · e.g. {example}" if example else f"{label} · feature {unit}"
        if shown.lower() in shown_labels:
            raise RuntimeError(f"Intervention-aware catalogue {path}: two controls would show the same text ({shown}).")
        shown_labels.add(shown.lower())
        clusters.append({"cluster_id": cid, "label": shown, "name": label, "description": description,
                         "neuron_ids": [unit], "support": 1, "evidence": evidence})
        cluster_map[cid] = [unit]
        neuron_to_cluster[unit] = cid
        feature_names[unit] = {"label": shown, "name": label, "description": description,
                               "in_catalogue": evidence == EVIDENCE_SELECTED, "evidence": evidence}
    result = {
        "clusters": clusters,
        "cluster_map": cluster_map,
        "neuron_to_cluster": neuron_to_cluster,
        "feature_names": feature_names,
        "catalogue": CATALOGUE_INTERVENTION_AWARE_ALL,
    }
    INTERVENTION_AWARE_ALL_CACHE[resolved] = result
    print(f"[clusters] Intervention-aware catalogue (experimental, all named features): {len(clusters)} features from {path}")
    return result


CATALOGUE_FILE_SHA256 = {}


def catalogue_identity(catalogue: str, model_id: str = None) -> dict:
    """Which names catalogue a study used, as the log states it: ``catalogue`` (its id), ``catalogue_file``, its
    ``catalogue_sha256``, ``catalogue_controls`` (features offered as controls: 456 for the study) and ``named_features``
    (features with a name: 1,023 for TopKSAE-1024). The earlier catalogue is the merged concepts file. A file that is
    missing gives None for the hash."""
    from .artifact_identity import sha256_of

    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    wanted = catalogue or CATALOGUE_MERGED
    intervention = wanted in (CATALOGUE_INTERVENTION_AWARE, CATALOGUE_INTERVENTION_AWARE_ALL)
    path = (slider_pool_path(INTERVENTION_AWARE_POOL, resolved) if intervention else
            os.path.join(os.path.dirname(__file__), "..", "data", f"semantic_merged_{resolved}.json"))
    key = os.path.realpath(path)
    if key not in CATALOGUE_FILE_SHA256:
        CATALOGUE_FILE_SHA256[key] = sha256_of(key) if os.path.isfile(key) else None
    out = {"catalogue": wanted, "catalogue_file": os.path.basename(path), "catalogue_sha256": CATALOGUE_FILE_SHA256[key],
           "catalogue_controls": None, "named_features": None}
    if intervention and out["catalogue_sha256"]:
        registry = load_semantic_clusters(resolved, wanted)
        out["catalogue_controls"] = len(registry["clusters"])
        out["named_features"] = len(registry["feature_names"])
    return out


def load_semantic_clusters(model_id: str = None, catalogue: str = None) -> dict:
    """The concept registry of a catalogue (recommendation/catalogue.py). ``catalogue`` None = the catalogue of the
    study of this request (the merged concepts outside a request)."""
    from .catalogue import normalize_catalogue

    resolved = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    wanted = normalize_catalogue(catalogue)
    if wanted == CATALOGUE_INTERVENTION_AWARE:
        return load_intervention_aware_catalogue(resolved)
    if wanted == CATALOGUE_INTERVENTION_AWARE_ALL:
        return load_intervention_aware_all_catalogue(resolved)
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
