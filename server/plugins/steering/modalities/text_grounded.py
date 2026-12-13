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

from ..constants import (
    DEFAULT_TEXT_BRIDGE,
    DEFAULT_TEXT_CENTROID,
    DEFAULT_TOPK_SAE_MODEL_ID,
    TEXT_BRIDGE_KIND,
    TEXT_CENTROID_KIND,
    default_latent_beta,
    is_latent_strategy,
)
from ..recommendation.latent_runtime import get_latent_runtime
from ..recommendation.latent_steering import snap_to_slider_grid
from ..recommendation.sae_recommender import get_sae_recommender
from ..recommendation.semantic_registry import bar_trace_fields
from .base import SteeringResult


def _catalogue(conf):
    """The study's concept catalogue (None = this request's study; recommendation/catalogue.py)."""
    if not conf:
        return None
    from ..study_config import concept_catalogue_of

    return concept_catalogue_of(conf)


#: The operators whose step is a vector in ELSA space, so a text vector can be added to it.
STEP_OPERATORS = ("latent-centroid", "latent-encoder", "latent-feature")


def text_centroid_acts_as_vector(conf: dict, active_model: dict) -> bool:
    """True when design A's vector itself steers (not its read-back on the sliders): the approach's
    ``text_evidence`` is ``text-centroid``, ``snap_to_sliders`` is off and the strategy is a step
    operator. Otherwise the read-back values act through the slider path (snap)."""
    cfg = (active_model or {}).get("text_centroid") or DEFAULT_TEXT_CENTROID
    strategy = str((conf or {}).get("reranking_strategy") or "").strip().lower()
    kind = (active_model or {}).get("text_evidence")
    if kind == TEXT_BRIDGE_KIND:  # the bridge has no slider path: it always acts as a vector
        return strategy in STEP_OPERATORS
    return kind == TEXT_CENTROID_KIND and not cfg.get("snap_to_sliders") and strategy in STEP_OPERATORS


def apply_text_centroid(query: str, *, active_model: dict, conf: dict) -> SteeringResult:
    """Design A (docs/equations.md §16). Evidence movies per phrase; the vector read back onto the
    concepts. Snap mode (or a strategy without a vector step): the read-back values are the
    adjustments and act through the centroid step. Otherwise they are display-only
    (``metadata["display_adjustments"]``) and the vector acts (``text_centroid_acts_as_vector``)."""
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id, _catalogue(conf))
    cfg = active_model.get("text_centroid") or DEFAULT_TEXT_CENTROID
    out = runtime.text_centroid(query, cfg)
    acts = text_centroid_acts_as_vector(conf, active_model)
    shown = {c: snap_to_slider_grid(v) for c, v in out["read_back"].items()}
    shown = {c: v for c, v in shown.items() if v != 0.0}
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
            "phrase": query,
        }
        for cluster_id, weight in sorted(shown.items(), key=lambda kv: -abs(kv[1]))
    ]
    segments = [
        {
            "text": p["phrase"],
            "direction": p["sign"],
            "kind": "text-centroid",
            "terms": p["query"].split(),
            "clusters": {},
            "evidence": p["evidence"],
            "words": [],
            "intensity": p["intensity"],
            "negated": p["negated"],
        }
        for p in out["phrases"]
    ]
    return SteeringResult(
        features=features,
        adjustments={} if acts else shown,
        metadata={
            "query": query,
            "segments": segments,
            "method": "text-centroid",
            "text_evidence": TEXT_CENTROID_KIND,
            "matched": len(out["phrases"]),
            "display_only": acts,
            "display_adjustments": shown,
            "text_centroid": {
                "source": out["source"],
                "k": int(cfg["k"]),
                "weights": cfg["weights"],
                "snap_to_sliders": not acts,
                "read_back": shown,
                "fidelity": round(float(out["fidelity"]), 4),
                "phrases": [
                    {
                        "query": p["query"],
                        "coef": p["coef"],
                        "evidence_movie_ids": [e["movie_id"] for e in p["evidence"]],
                    }
                    for p in out["phrases"]
                ],
            },
        },
    )


def apply_text_bridge(query: str, *, active_model: dict, conf: dict, clauses=None) -> SteeringResult:
    """Text -> vector bridge -> SAE steering (docs/equations.md §17). The code's atoms are shown read-only
    (``metadata["text_bridge"]``); the sliders are NOT set and no adjustments are returned: the step acts as a
    vector (``text_centroid_acts_as_vector``, applied in the iteration controller). ``clauses``: the block's clauses
    to bridge instead of ``query`` (the active ones with their counts and the draft; service/text_requests.py)."""
    if not text_centroid_acts_as_vector(conf, active_model):
        raise ValueError("text-bridge needs reranking_strategy latent-centroid or latent-encoder (a step in ELSA space)")
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id, _catalogue(conf))
    cfg = active_model.get("text_bridge") or DEFAULT_TEXT_BRIDGE
    strategy = str(conf.get("reranking_strategy") or "").strip().lower()
    from ..study_config import get_reranking_settings

    if get_reranking_settings(conf, active_model)[1]["step_per_action"]:  # the bars show the step that is applied
        cfg = {**cfg, "step_per_action": True}
    out = runtime.text_bridge(query, cfg, default_latent_beta(strategy), clauses=clauses)
    shown = [
        {"id": c["atom_id"], "label": c["label"], "coef": round(c["coef"], 4), "atoms": list(c.get("atoms", [])),
         **({"in_catalogue": bool(c["in_catalogue"])} if "in_catalogue" in c else {}), **bar_trace_fields(c)}
        for c in out["shown"]
    ]
    segments = [
        {"text": c["clause"], "direction": c["sign"], "kind": "text-bridge", "terms": c["query"].split(),
         "clusters": {}, "evidence": [], "words": [], "intensity": 1.0, "negated": False}
        for c in out["clauses"]
    ]
    return SteeringResult(
        features=[],
        adjustments={},
        metadata={
            "query": query,
            "segments": segments,
            "method": "text-bridge",
            "text_evidence": TEXT_BRIDGE_KIND,
            "matched": len(out["clauses"]),
            "display_only": True,
            "display_adjustments": {},
            "text_bridge_shown": shown,
            "text_bridge": {
                "form": cfg["form"], "beta": out["beta"], "k": out["k"], "nonneg": out["nonneg"],
                "dictionary": cfg["dictionary"],
                "conditional_pool": bool(out.get("conditional_pool", False)),
                "atom_kind": out["atom_kind"],
                "clauses": [
                    {"query": c["query"], "sign": c["sign"], "residual": round(float(c["residual"]), 6), "code": c["code"],
                     "pool": c.get("pool", "all")}
                    for c in out["clauses"]
                ],
                "code": [
                    {"atom_id": c["atom_id"], "label": c["label"], "coef": float(c["coef"]),
                     "coef_raw": float(c.get("coef_raw", c["coef"])),
                     **({"in_catalogue": bool(c["in_catalogue"])} if "in_catalogue" in c else {}),
                     **bar_trace_fields(c)} for c in out["code"]
                ],
                "residual": round(float(out["residual"]), 6),
                "step_norm": float(out["step_norm"]),
                "step_norm_clause": float(out.get("step_norm_clause", 0.0)),
                "latency_ms": {k: round(v, 3) for k, v in out["latency_ms"].items()},
            },
        },
    )


def apply_grounded_text(query: str, *, active_model: dict, conf: dict = None, clauses=None) -> SteeringResult:
    if active_model.get("text_evidence") == TEXT_BRIDGE_KIND:
        return apply_text_bridge(query, active_model=active_model, conf=conf or {}, clauses=clauses)
    if active_model.get("text_evidence") == TEXT_CENTROID_KIND:
        return apply_text_centroid(query, active_model=active_model, conf=conf or {})
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id, _catalogue(conf))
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
