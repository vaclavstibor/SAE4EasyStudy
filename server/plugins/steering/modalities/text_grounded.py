"""Grounded text steering for the latent backend (``latent-share``,
``latent-additive`` and ``latent-centroid``).

The request is split into signed phrases; each phrase is grounded in the
movies it describes (a sentence-encoder map, or TF-IDF over user tags and
genres), an exact concept label, or a "like <title>" reference, and becomes
slider values on the same concept clusters the participant sees as sliders
(docs/equations.md §11.3). Each phrase carries its evidence, the movies and
(with the word map) the tag terms it was read as, so that the interface can
show how the text was understood. The approach's ``text_evidence`` picks the
text map (fusion, ..., or the text evidence T0-T2; docs/equations.md §14).
"""

from __future__ import annotations

from typing import Any, Dict

from ..constants import DEFAULT_TOPK_SAE_MODEL_ID, is_latent_strategy
from ..recommendation.latent_runtime import get_latent_runtime
from ..recommendation.latent_steering import snap_to_slider_grid
from ..recommendation.sae_recommender import get_sae_recommender
from .base import SteeringResult


def apply_grounded_text(query: str, *, active_model: dict) -> SteeringResult:
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id)
    kind = active_model.get("text_evidence")  # normalised by study_config
    phrases = runtime.ground(query, kind=kind)

    values: Dict[str, float] = {}
    origin: Dict[str, str] = {}
    for phrase in phrases:
        for cluster_id, value in phrase["clusters"].items():
            values[cluster_id] = values.get(cluster_id, 0.0) + value
            origin.setdefault(cluster_id, phrase["phrase"])
    # A-6: the values act and are shown on the slider grid (0.05), so a read-only
    # slider shows exactly the value that acts.
    adjustments = {}
    for cluster_id, value in values.items():
        snapped = snap_to_slider_grid(value)
        if snapped != 0.0:
            adjustments[cluster_id] = snapped

    features = [
        {
            "id": cluster_id,
            "label": runtime.labels.get(cluster_id, cluster_id),
            "description": runtime.descriptions.get(cluster_id, ""),
            "weight": weight,
            "direction": "boost" if weight >= 0 else "suppress",
            "match_score": abs(weight),
            "intensity": 1.0,
            "member_ids": [int(n) for n in runtime.cluster_map.get(cluster_id, [])],
            "phrase": origin[cluster_id],
        }
        for cluster_id, weight in sorted(adjustments.items(), key=lambda kv: -abs(kv[1]))
    ]
    segments = [
        {
            "text": p["phrase"],
            "direction": p["sign"],
            "kind": p["kind"],
            "terms": p["matched_terms"],
            "clusters": p["clusters"],
            "evidence": p.get("evidence", []),
            "words": p.get("words", []),
            "intensity": p.get("intensity", 1.0),
            "negated": bool(p.get("negated", False)),
        }
        for p in phrases
    ]
    return SteeringResult(
        features=features,
        adjustments=adjustments,
        metadata={
            "query": query,
            "segments": segments,
            "method": "grounded",
            "text_evidence": kind,
        },
    )


def is_grounded(conf: Dict[str, Any]) -> bool:
    return is_latent_strategy((conf or {}).get("reranking_strategy"))
