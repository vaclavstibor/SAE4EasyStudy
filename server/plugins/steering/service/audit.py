"""Strict typed audit persistence for SAE steering studies.

Every user action lands in one or more typed domain tables, one ``SaeSteeringEvent``
envelope row (legacy timeline, still read by the results pages) and one row of the
append-only ``study_event`` log, which is the complete, ordered record. All of them are
written in ONE transaction (see ``transactional``): either everything commits or, on a
database error, the event goes to the outbox file and is replayed later.
"""

from __future__ import annotations

import datetime
import functools
import json
from typing import Any, Iterable, List, Optional

from sqlalchemy import func

from server.platform.eventlog import build_envelope, stage, transaction
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.platform.shared.common import load_user_study_config
from server.plugins.steering.results import attention_checks
from server.plugins.steering.persistence.models import (
    SaeApproachRun,
    SaeElicitationPick,
    SaeExampleSteering,
    SaeExampleSteeringMovie,
    SaeFeatureAdjustment,
    SaeFeatureSearch,
    SaeFeatureSearchHit,
    SaeMovieFeedback,
    SaeQuestionnaireResponse,
    SaeRecommendationItem,
    SaeRecommendationSet,
    SaeResetAction,
    SaeSteeringEvent,
    SaeStudyRun,
    SaeTextSteeringMatch,
    SaeTextSteeringQuery,
)
from server.plugins.utils.data_loading import load_ml_dataset

from . import event_types  # noqa: F401  (registers the steering event schemas)
from ..constants import DEFAULT_TOPK_SAE_MODEL_ID
from ..recommendation.catalogue import catalogue_of_config
from ..recommendation.semantic_registry import (
    bar_trace_fields,
    catalogue_identity,
    expand_feature_adjustments,
    feature_trace,
    load_semantic_clusters,
)
from ..study_config import (
    UI_VERSION,
    get_active_model_config,
    get_study_dataset_variant,
    normalize_study_config,
)

SCHEMA_VERSION = 1


class AuditContractError(RuntimeError):
    """Raised when a committee-critical audit row would be incomplete."""


def transactional(fn):
    """Run ``fn`` in one transaction: its rows and events commit together or not at all.

    Nested calls join the outermost transaction. A database error sends the staged
    events to the outbox (see ``server.platform.eventlog.writer.transaction``).
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with transaction():
            return fn(*args, **kwargs)

    return wrapper


def utcnow() -> datetime.datetime:
    return datetime.datetime.utcnow()


def _json_dict(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except Exception as exc:
        raise AuditContractError("Expected JSON object") from exc
    if not isinstance(loaded, dict):
        raise AuditContractError("Expected JSON object")
    return loaded


def _participation(participation_id: Optional[int] = None) -> Participation:
    """Return the ``Participation`` row for a given id.

    Args:
        participation_id: Foreign key into ``Participation``.

    Returns:
        The persisted ``Participation`` row.
    """
    if not participation_id:
        raise AuditContractError("Missing participation_id")
    participation = Participation.query.filter(Participation.id == int(participation_id)).first()
    if participation is None:
        raise AuditContractError(f"Participation {participation_id} does not exist")
    return participation


def _study(participation: Participation) -> UserStudy:
    """Return the ``UserStudy`` row for a given participation.

    Args:
        participation: The ``Participation`` row.

    Returns:
        The persisted ``UserStudy`` row.
    """
    study = UserStudy.query.filter(UserStudy.id == participation.user_study_id).first()
    if study is None:
        raise AuditContractError(f"UserStudy {participation.user_study_id} does not exist")
    return study


def _conf(participation: Participation) -> dict:
    """Return the normalized study config for a given participation.

    Args:
        participation: The ``Participation`` row.

    Returns:
        The normalized study config.
    """
    return normalize_study_config(load_user_study_config(participation.user_study_id))


def _feature_names(conf: dict, model_id: str) -> Optional[dict]:
    """The names of every SAE feature of the study's catalogue (``feature_names`` of the registry), or None when the
    catalogue has none (the earlier catalogues group features into concepts): then the rows carry no feature trace."""
    try:
        return load_semantic_clusters(model_id, catalogue_of_config(conf)).get("feature_names") or None
    except Exception:  # noqa: BLE001  (the trace is additive: a missing registry must not fail the action)
        return None


def _identity_fields(conf: dict, model_id: str) -> dict:
    """The names catalogue the study used, for ``study-started`` and ``approach-started``: slider_pool, catalogue id, file,
    SHA-256 of the file, number of controls and of named features (``catalogue_identity``)."""
    try:
        return {"slider_pool": (conf or {}).get("slider_pool"), **catalogue_identity(catalogue_of_config(conf), model_id)}
    except Exception:  # noqa: BLE001
        return {}


def _control_units(control_id: str, cluster_map: dict) -> list:
    """The SAE features behind one control id (``feature_<n>`` is feature n; a grouped concept lists its features)."""
    units = (cluster_map or {}).get(control_id)
    if units is None and str(control_id).startswith("feature_") and str(control_id)[8:].isdigit():
        units = [int(str(control_id)[8:])]
    return [int(u) for u in units or []]


def _slider_trace(names: dict, raw_adjustments: dict, recommendation_adjustments: dict, control_state: list,
                  cluster_map: dict) -> tuple:
    """``(features, acting_features)`` of a steering step: the features of the sliders moved in this action (``coef`` = the
    value sent, with the slider's before and after when the page sent its control state) and the features that act
    after it (``coef`` = the value used for ranking)."""
    state = {str(i.get("id")): i for i in control_state or [] if isinstance(i, dict) and i.get("id") is not None}
    moved = []
    for cid, value in (raw_adjustments or {}).items():
        if abs(float(value or 0)) <= 1e-9:
            continue
        for unit in _control_units(str(cid), cluster_map):
            row = {**feature_trace(names, unit, on_slider=True), "control_id": str(cid), "coef": float(value)}
            if str(cid) in state:
                row["before"], row["after"] = float(state[str(cid)].get("before", 0) or 0), float(state[str(cid)].get("after", 0) or 0)
            moved.append(row)
    acting = [{**feature_trace(names, int(u), on_slider=True), "coef": float(v)}
              for u, v in sorted((recommendation_adjustments or {}).items(), key=lambda kv: str(kv[0]))
              if str(u).isdigit() and abs(float(v)) > 1e-9]
    return moved, acting


def _movie_snapshot(loader, movie_id: Any) -> dict:
    """Return the movie snapshot for a given movie id.

    Args:
        loader: The dataset loader.
        movie_id: The movie id.

    Returns:
        The movie snapshot.
    """
    mid = int(movie_id)
    if mid not in loader.movies_df_indexed.index:
        raise AuditContractError(f"Movie {mid} missing from dataset")
    row = loader.movies_df_indexed.loc[mid]
    return {
        "movie_id": mid,
        "title": str(row.title),
        "genres": str(row.genres),
    }


def _approach_order(conf: dict, raw_order: Optional[list] = None) -> tuple[list, list]:
    canonical_models = list(normalize_study_config(conf).get("models", []))
    if raw_order is None:
        raw_order = list(range(len(canonical_models)))
    if len(raw_order) != len(canonical_models):
        raise AuditContractError("Approach order length does not match effective models")
    effective_names = [canonical_models[int(idx)].get("name") for idx in raw_order]
    if any(not name for name in effective_names):
        raise AuditContractError("Approach order contains unnamed approach")
    return list(raw_order), effective_names


def _order_slot(participation: Participation) -> Optional[int]:
    try:
        extra = json.loads(participation.extra_data) if participation.extra_data else {}
    except ValueError:
        return None
    slot = extra.get("assignment_slot") if isinstance(extra, dict) else None
    return int(slot) if isinstance(slot, int) else None


def _stage_event(
    event_type: str,
    payload: dict,
    participation: Participation,
    *,
    approach_run: Optional[SaeApproachRun] = None,
    approach_index: Optional[int] = None,
    iteration: Optional[int] = None,
    steering_mode: Optional[str] = None,
):
    """Stage the ``study_event`` row for an action in the open transaction.

    Returns ``(row, envelope)``; the envelope may be updated with ``_attach_refs``
    until the transaction commits.
    """
    env = build_envelope(
        event_type,
        payload,
        participation_id=participation.id,
        source="server",
        study_id=participation.user_study_id,
        approach_id=approach_run.approach_id if approach_run is not None else None,
        condition=steering_mode or (approach_run.steering_mode if approach_run is not None else None),
        order_slot=_order_slot(participation),
        approach_index=approach_run.approach_index if approach_run is not None else approach_index,
        iteration=iteration,
    )
    return stage(env), env


def _attach_refs(event: Any, **refs: Any) -> None:
    """Record the ids of the derived rows written with ``event`` in its log entry."""
    row, env = event._study_event, event._study_envelope
    clean = {key: value for key, value in refs.items() if value is not None}
    env["payload"] = dict(env["payload"], refs=clean)
    row.payload = env["payload"]


def _study_identity(conf: dict) -> dict:
    """``sae_model_id`` (the first approach's) and the names catalogue of the study (see ``_identity_fields``)."""
    try:
        model_id = str(get_active_model_config(normalize_study_config(conf), 0).get("sae") or DEFAULT_TOPK_SAE_MODEL_ID)
    except Exception:  # noqa: BLE001
        return {}
    return {"sae_model_id": model_id, **_identity_fields(conf, model_id)}


@transactional
def ensure_study_run(
    participation_id: int,
    *,
    approach_order: Optional[list] = None,
) -> SaeStudyRun:
    """Return the ``SaeStudyRun`` for a participation, creating it on first call.

    Args:
        participation_id: Foreign key into ``Participation``.
        approach_order: Optional explicit approach permutation; if omitted the
            order is derived from the study config.

    Returns:
        The persisted ``SaeStudyRun`` row.
    """
    participation = _participation(participation_id)
    existing = SaeStudyRun.query.filter(SaeStudyRun.participation_id == participation.id).first()
    if existing:
        return existing
    study = _study(participation)
    conf = _conf(participation)
    raw_order, effective_names = _approach_order(conf, raw_order=approach_order)
    run = SaeStudyRun(
        participation_id=participation.id,
        user_study_id=study.id,
        schema_version=SCHEMA_VERSION,
        study_guid=study.guid,
        config_snapshot=conf,
        approach_order=raw_order,
        effective_order=effective_names,
        started_at=utcnow(),
        status="active",
    )
    db.session.add(run)
    db.session.flush()
    from .channel import channel_of

    _stage_event(
        "study-started",
        {
            "approach_order": list(raw_order),
            "effective_order": list(effective_names),
            "channel": channel_of(participation),
            "ui_version": UI_VERSION,
            **_study_identity(conf),
        },
        participation,
    )
    return run


@transactional
def ensure_approach_run(
    participation_id: int,
    *,
    approach_index: int,
    conf: Optional[dict] = None,
    approach_order: Optional[list] = None,
) -> SaeApproachRun:
    """Return the ``SaeApproachRun`` for a participation+approach, creating it on first call.

    Args:
        participation_id: Foreign key into ``Participation``.
        approach_index: 0-based index into the effective approach order.
        conf: Optional pre-loaded study config (otherwise loaded by ``user_study_id``).
        approach_order: Optional explicit approach permutation forwarded to
            ``ensure_study_run``.

    Returns:
        The persisted ``SaeApproachRun`` row with a snapshot of the active model
        configuration.

    Raises:
        AuditContractError: If the active model is missing committee-critical fields.
    """
    participation = _participation(participation_id)
    conf = normalize_study_config(conf or load_user_study_config(participation.user_study_id))
    idx = int(approach_index)
    study_run = ensure_study_run(participation.id, approach_order=approach_order)
    existing = SaeApproachRun.query.filter(
        SaeApproachRun.study_run_id == study_run.id,
        SaeApproachRun.approach_index == idx,
    ).first()
    if existing:
        return existing
    model = get_active_model_config(conf, idx)
    for key in ("id", "name", "steering_mode", "enabled_modalities", "sae", "base"):
        if model.get(key) in (None, ""):
            raise AuditContractError(f"Approach {idx} missing {key}")
    text_cfg = (
        (conf.get("text_steering") or {}) if isinstance(conf.get("text_steering"), dict) else {}
    )
    composition_mode = str(
        model.get("text_composition_mode") or text_cfg.get("composition_mode") or "replace"
    )
    run = SaeApproachRun(
        study_run_id=study_run.id,
        participation_id=participation.id,
        approach_index=idx,
        approach_id=str(model["id"]),
        approach_name=str(model["name"]),
        steering_mode=str(model["steering_mode"]),
        enabled_modalities=list(model["enabled_modalities"]),
        sae_model_id=str(model["sae"]),
        base_model_id=str(model["base"]),
        composition_mode=composition_mode,
        reranking_strategy=str(conf.get("reranking_strategy", "feature-conditioned")),
        started_at=utcnow(),
        status="active",
        summary={},
        total_slider_changes=0,
    )
    db.session.add(run)
    db.session.flush()
    _stage_event(
        "approach-started",
        {
            "approach_index": run.approach_index,
            "approach_name": run.approach_name,
            "steering_mode": run.steering_mode,
            "enabled_modalities": list(run.enabled_modalities),
            "sae_model_id": run.sae_model_id,
            "base_model_id": run.base_model_id,
            "composition_mode": run.composition_mode,
            "reranking_strategy": run.reranking_strategy,
            **_identity_fields(conf, run.sae_model_id),
        },
        participation,
        approach_run=run,
    )
    return run


@transactional
def record_event(
    event_type: str,
    *,
    participation_id: int,
    approach_index: Optional[int] = None,
    iteration: Optional[int] = None,
    modality: Optional[str] = None,
    steering_mode: Optional[str] = None,
    source: Optional[str] = None,
    search_query: Optional[str] = None,
    raw_payload: Optional[dict] = None,
    allow_no_approach: bool = False,
    approach_order: Optional[list] = None,
    event_payload: Optional[dict] = None,
) -> SaeSteeringEvent:
    """Append an envelope row to the ``SaeSteeringEvent`` timeline and to the event log.

    The envelope carries only ids, timestamps, and an optional ``raw_payload``
    for debugging; the actual data for each interaction lives in the typed
    domain tables (see the ``record_*`` helpers below).

    Args:
        event_type: One of the controlled event types (e.g. ``"text-steering"``).
        participation_id: Foreign key into ``Participation``.
        approach_index: 0-based index into the effective approach order. Required
            unless ``allow_no_approach=True``.
        iteration: 1-based iteration counter within the approach.
        modality, steering_mode, source, search_query: Optional dimensions.
        raw_payload: Optional debug payload (must be JSON-serialisable).
        allow_no_approach: Allow envelope rows that are not bound to an approach
            (e.g. for study-level events).
        approach_order: Optional approach permutation forwarded to ``ensure_*``.
        event_payload: Payload for the ``study_event`` log if it should be richer than
            ``raw_payload`` (which stays the legacy debug payload).

    Returns:
        The envelope row; ``_study_event`` / ``_study_envelope`` hold its log entry.
    """
    participation = _participation(participation_id)
    conf = _conf(participation)
    study_run = ensure_study_run(participation.id, approach_order=approach_order)
    approach_run = None
    if not allow_no_approach:
        if approach_index is None:
            raise AuditContractError("approach_index is required unless allow_no_approach=True")
        approach_run = ensure_approach_run(
            participation.id,
            approach_index=approach_index,
            conf=conf,
            approach_order=approach_order,
        )
        approach_index = approach_run.approach_index
        approach_name = approach_run.approach_name
        steering_mode = steering_mode or approach_run.steering_mode
    else:
        approach_name = None
    event = SaeSteeringEvent(
        study_run_id=study_run.id,
        approach_run_id=approach_run.id if approach_run else None,
        participation_id=participation.id,
        event_type=event_type,
        approach_index=approach_index,
        approach_name=approach_name,
        iteration=iteration,
        modality=modality,
        steering_mode=steering_mode,
        source=source,
        search_query=search_query,
        raw_payload=raw_payload or {},
        created_at=utcnow(),
    )
    db.session.add(event)
    db.session.flush()
    event._study_event, event._study_envelope = _stage_event(
        event_type,
        (raw_payload or {}) if event_payload is None else event_payload,
        participation,
        approach_run=approach_run,
        approach_index=approach_index,
        iteration=iteration,
        steering_mode=steering_mode,
    )
    return event


def _cluster_details(
    model_id: str, raw_adjustments: dict, *, cluster_map: Optional[dict] = None
) -> List[dict]:
    if not raw_adjustments:
        return []
    registry = load_semantic_clusters(model_id)
    clusters_by_id = {row["cluster_id"]: row for row in registry.get("clusters", [])}
    cluster_map = cluster_map or registry.get("cluster_map", {})
    expanded = expand_feature_adjustments(raw_adjustments, cluster_map)
    details = []
    for cluster_id, raw_value in raw_adjustments.items():
        cid = str(cluster_id)
        cluster = clusters_by_id.get(cid)
        if cluster is None:
            raise AuditContractError(f"Cluster {cid} missing from semantic registry")
        neuron_ids = [int(nid) for nid in cluster.get("neuron_ids", [])]
        details.append(
            {
                "cluster_id": cid,
                "label": cluster.get("label"),
                "description": cluster.get("description", ""),
                "raw_delta": float(raw_value),
                "neuron_ids": neuron_ids,
                "expanded_neuron_adjustments": {
                    str(nid): float(expanded[str(nid)])
                    for nid in neuron_ids
                    if str(nid) in expanded
                },
            }
        )
    return details


@transactional
def record_elicitation_completed(
    selected_movies: Iterable[int],
    *,
    participation_id: int,
) -> SaeSteeringEvent:
    participation = _participation(participation_id)
    conf = _conf(participation)
    loader = load_ml_dataset(ml_variant=get_study_dataset_variant(conf))
    movies = [_movie_snapshot(loader, mid) for mid in selected_movies]
    return record_event(
        "elicitation-completed",
        participation_id=participation.id,
        raw_payload={"selected_movies": movies},
        allow_no_approach=True,
    )


@transactional
def record_consent_given(*, participation_id: int, page: str = "movie-picking") -> None:
    """Consent given on the intro page: logged when the page behind its consent button loads (2026-11-28)."""
    _stage_event("consent-given", {"page": page}, _participation(participation_id))


@transactional
def record_elicitation_pick(
    movie_id: Any,
    action: str,
    *,
    participation_id: int,
    selected_count: Optional[int] = None,
    movie_index: Optional[int] = None,
) -> SaeElicitationPick:
    """One pick or un-pick on the movie-picking page (logged by /utils/selected-item and /utils/deselected-item
    through ``elicitation_hooks``; 2026-11-28)."""
    participation = _participation(participation_id)
    pick = SaeElicitationPick(
        study_run_id=None,
        participation_id=participation.id,
        user_study_id=participation.user_study_id,
        movie_id=int(movie_id),
        action=str(action),
        created_at=utcnow(),
    )
    db.session.add(pick)
    db.session.flush()
    payload = {"movie_id": int(movie_id), "action": str(action), "refs": {"sae_elicitation_pick": pick.id}}
    if selected_count is not None:
        payload["selected_count"] = int(selected_count)
    if movie_index is not None:
        payload["movie_index"] = int(movie_index)
    event_row, env = _stage_event("elicitation-pick", payload, participation)
    return pick


def _resolve_text_match_direction(weight: Any) -> Optional[str]:
    if weight is None:
        return None
    try:
        w = float(weight)
    except (TypeError, ValueError):
        return None
    if w > 0:
        return "boost"
    if w < 0:
        return "suppress"
    return "neutral"


@transactional
def record_text_steering(
    query: str,
    resolved,
    *,
    participation_id: int,
    approach_index: int,
    active_model: dict,
    iteration: int,
    composition_mode: str = "replace",
    implicit: bool = False,
    trigger: Optional[str] = None,
    changed: Optional[bool] = None,
) -> SaeTextSteeringQuery:
    if not query:
        raise AuditContractError("Text steering query is required")
    features = resolved.features or []
    event = record_event(
        "text-steering-parsed",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="text",
        steering_mode=active_model.get("steering_mode"),
        raw_payload={
            "query": query,
            "segments": resolved.metadata.get("segments", []),
            "cluster_adjustments": resolved.adjustments,
            "composition_mode": composition_mode,
            # True: applied by "Get Recommendations", not by an explicit apply click.
            "implicit": bool(implicit),
            # The text map that grounded it (grounded text only).
            "text_evidence": resolved.metadata.get("text_evidence"),
            "text_centroid": resolved.metadata.get("text_centroid"),
            "text_bridge": resolved.metadata.get("text_bridge"),
            **({"requests": resolved.metadata["requests"]} if resolved.metadata.get("requests") else {}),
            **({"trigger": trigger} if trigger else {}),
            **({"changed": bool(changed)} if changed is not None else {}),
        },
        event_payload={
            "query": query,
            "segments": resolved.metadata.get("segments", []),
            "cluster_adjustments": resolved.adjustments,
            "composition_mode": composition_mode,
            "implicit": bool(implicit),
            "text_evidence": resolved.metadata.get("text_evidence"),
            "text_centroid": resolved.metadata.get("text_centroid"),
            "text_bridge": resolved.metadata.get("text_bridge"),
            # the block's requests: the active clauses before, this request's draft, the acting state after it
            **({"requests": resolved.metadata["requests"]} if resolved.metadata.get("requests") else {}),
            **({"trigger": trigger} if trigger else {}),
            **({"changed": bool(changed)} if changed is not None else {}),
            # the read-only bars the page shows for this request (text bridge; 2026-11-28)
            **({"shown": _bars(resolved.metadata.get("text_bridge_shown"))}
               if resolved.metadata.get("text_bridge_shown") is not None else {}),
            "features": [
                {
                    "id": row.get("id"),
                    "label": row.get("label"),
                    "weight": row.get("weight"),
                    "match_score": row.get("match_score"),
                }
                for row in features
            ],
        },
    )
    query_row = SaeTextSteeringQuery(
        study_run_id=event.study_run_id,
        approach_run_id=event.approach_run_id,
        participation_id=event.participation_id,
        event_id=event.id,
        iteration=int(iteration),
        query_text=query,
        length_chars=len(query),
        composition_mode=composition_mode,
        created_at=utcnow(),
    )
    db.session.add(query_row)
    db.session.flush()
    for row in features:
        cluster_id = row.get("id")
        if not cluster_id:
            raise AuditContractError("Resolved text cluster missing id")
        weight = row.get("weight")
        db.session.add(
            SaeTextSteeringMatch(
                query_id=query_row.id,
                cluster_id=str(cluster_id),
                label=row.get("label"),
                weight=float(weight) if weight is not None else 0.0,
                match_score=row.get("match_score"),
                direction=_resolve_text_match_direction(weight),
            )
        )
    db.session.flush()
    _attach_refs(event, sae_steering_event=event.id, sae_text_steering_query=query_row.id)
    return query_row


@transactional
def record_feature_search(
    query: str,
    hits: Iterable[dict],
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
    visible: Optional[int] = None,
    origin: Optional[str] = None,
) -> SaeFeatureSearch:
    """``visible`` / ``origin``: set for a search the page ran itself (``origin`` "page"): the hits are the result
    cards in display order and ``visible`` how many of them the page showed before "Show more"."""
    if not query:
        raise AuditContractError("Feature search query is required")
    hit_list = list(hits or [])
    conf = _conf(_participation(participation_id))
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    names = _feature_names(conf, model_id)
    cluster_map = load_semantic_clusters(model_id, catalogue_of_config(conf)).get("cluster_map", {}) if names else {}

    def _hit_trace(hit):
        units = _control_units(str(hit.get("id") or hit.get("feature_id")), cluster_map) if names else []
        return {k: v for k, v in feature_trace(names, units[0]).items() if k != "label"} if len(units) == 1 else {}

    event = record_event(
        "feature-search",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="feature-search",
        steering_mode=active_model.get("steering_mode"),
        source="search",
        search_query=query,
        raw_payload={"query": query, "result_count": len(hit_list)},
        event_payload={
            "query": query,
            "result_count": len(hit_list),
            "hits": [
                {
                    "rank": rank,
                    "id": str(hit.get("id") or hit.get("feature_id")),
                    "label": hit.get("label"),
                    "score": hit.get("match_score") or hit.get("score"),
                    **_hit_trace(hit),
                }
                for rank, hit in enumerate(hit_list, start=1)
            ],
            **({"visible": int(visible)} if visible is not None else {}),
            **({"origin": str(origin)} if origin else {}),
        },
    )
    search_row = SaeFeatureSearch(
        study_run_id=event.study_run_id,
        approach_run_id=event.approach_run_id,
        participation_id=event.participation_id,
        event_id=event.id,
        iteration=int(iteration),
        query_text=query,
        result_count=len(hit_list),
        created_at=utcnow(),
    )
    db.session.add(search_row)
    db.session.flush()
    for rank, hit in enumerate(hit_list, start=1):
        feature_id = hit.get("id") or hit.get("feature_id")
        if feature_id is None:
            raise AuditContractError("Feature search hit missing id")
        db.session.add(
            SaeFeatureSearchHit(
                search_id=search_row.id,
                feature_id=str(feature_id),
                label=hit.get("label"),
                match_score=hit.get("match_score") or hit.get("score"),
                rank=rank,
            )
        )
    db.session.flush()
    _attach_refs(event, sae_steering_event=event.id, sae_feature_search=search_row.id)
    return search_row


@transactional
def record_example_steering(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
    movies: Iterable[dict],
    example_strength: Optional[float] = None,
    example_top_k: Optional[int] = None,
) -> SaeExampleSteering:
    movie_list = list(movies or [])
    event = record_event(
        "example-steering-applied",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="examples",
        steering_mode=active_model.get("steering_mode"),
        source="example",
        raw_payload={
            "movie_ids": [
                int(m.get("movie_id", m.get("id")))
                for m in movie_list
                if m.get("movie_id") or m.get("id")
            ],
            "example_strength": example_strength,
            "example_top_k": example_top_k,
        },
        event_payload={
            "movie_ids": [
                int(m.get("movie_id", m.get("id")))
                for m in movie_list
                if m.get("movie_id") or m.get("id")
            ],
            "example_strength": example_strength,
            "example_top_k": example_top_k,
            "movies": [
                {"movie_id": m.get("movie_id", m.get("id")), "title": m.get("title")}
                for m in movie_list
            ],
        },
    )
    example_row = SaeExampleSteering(
        study_run_id=event.study_run_id,
        approach_run_id=event.approach_run_id,
        participation_id=event.participation_id,
        event_id=event.id,
        iteration=int(iteration),
        example_strength=example_strength,
        example_top_k=example_top_k,
        created_at=utcnow(),
    )
    db.session.add(example_row)
    db.session.flush()
    for rank, movie in enumerate(movie_list, start=1):
        movie_id = movie.get("movie_id") or movie.get("id")
        if movie_id is None:
            raise AuditContractError("Example steering movie missing id")
        db.session.add(
            SaeExampleSteeringMovie(
                example_id=example_row.id,
                movie_id=int(movie_id),
                title=movie.get("title"),
                rank=rank,
            )
        )
    db.session.flush()
    _attach_refs(event, sae_steering_event=event.id, sae_example_steering=example_row.id)
    return example_row


EXAMPLE_STEP_CENTRE = "mean of all catalogue movies (unit item embeddings, as in the centroid step)"


def _bars(shown) -> list:
    return [
        {"id": c.get("atom_id", c.get("id")), "label": c.get("label"), "coef": round(float(c["coef"]), 4),
         "atoms": list(c.get("atoms", [])),
         # intervention-aware catalogue: whether the named SAE feature is one of the catalogue's sliders
         **({"in_catalogue": bool(c["in_catalogue"])} if "in_catalogue" in c else {}),
         # the feature trace (intervention-aware catalogues): feature number, plain name, name_status, evidence "limited"
         **bar_trace_fields(c)}
        for c in shown or []
    ]


def record_text_clause_removed(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
    removed: list,
    requests: dict,
    trigger: str = "remove",
    shown: Optional[list] = None,
    code: Optional[list] = None,
) -> SaeSteeringEvent:
    """Condition T (text bridge): the participant removed a clause chip (all its counts); it acts with the next list."""
    payload = {"removed": removed, "requests": requests, "trigger": str(trigger)}
    if code is not None:
        payload["code"] = code  # every feature of the acting state after the removal (the rows of text_bridge.code)
    if shown is not None:
        payload["shown"] = _bars(shown)  # the bars of the acting state after the removal, with the feature trace
    return record_event(
        "text-clause-removed",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="text",
        steering_mode=(active_model or {}).get("steering_mode"),
        source=str(trigger),
        raw_payload=payload,
    )


def record_block_finished_early(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
    round_number: int,
    rounds_used: int,
    max_rounds: int,
    pending_changes: bool,
    pending_count: int,
    discarded_text: Optional[list] = None,
    recommendation_set_id: Optional[int] = None,
) -> SaeSteeringEvent:
    """The participant finished the block with the list on screen (round 2 on, selection confirmed): the list is the
    block's final list; changes not yet sent are discarded (``pending_changes``, ``pending_count``)."""
    payload = {
        "round": int(round_number),
        "rounds_used": int(rounds_used),
        "max_rounds": int(max_rounds),
        "pending_changes": bool(pending_changes),
        "pending_count": int(pending_count),
        "discarded_text_clauses": discarded_text or [],
        "recommendation_set_id": recommendation_set_id,
    }
    return record_event(
        "block-finished-early",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="approval",
        steering_mode=(active_model or {}).get("steering_mode"),
        raw_payload=payload,
    )


def record_example_mark(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    movie_id: int,
    direction: int,
    previous: int,
    trigger: str,
    rank: Optional[float],
    list_id: Optional[str],
    marks_in_round: int,
    shown: Optional[list] = None,
    pending_step_norm: Optional[float] = None,
    round_number: Optional[int] = None,
) -> SaeSteeringEvent:
    """Condition C: one mark (more like this +1, less like this -1, removed 0) on a movie of the list on screen, or (trigger
    "history", ``round_number`` set) a mark of an earlier request taken out in the collapsed history."""
    payload = {
        "movie_id": int(movie_id),
        "direction": int(direction),
        "previous": int(previous),
        "trigger": str(trigger),
        "rank": rank,
        "list_id": list_id,
        "marks_in_round": int(marks_in_round),
        "shown": _bars(shown) if shown is not None else None,
        "pending_step_norm": float(pending_step_norm) if pending_step_norm is not None else None,
    }
    if round_number is not None:
        payload["round"] = int(round_number)  # additive (2026-12-11): history removals only
    return record_event(
        "example-mark",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="examples",
        source=str(trigger),
        raw_payload=payload,
    )


def record_example_step(
    out: dict,
    marks: list,
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
) -> SaeSteeringEvent:
    """Condition C: the step applied by one "Get Recommendations" (also when nothing was marked) and the block's
    accumulated step (recommendation/example_step.py), as an ``example-steering-applied`` event (the field names the
    three-way analysis reads: more_movie_ids, less_movie_ids). ``out`` is ``compute_example_step``'s result; its last
    round is this request."""
    rounds = list(out.get("rounds") or [])
    this = rounds[-1] if rounds else {}
    marked = [int(m["movie_id"]) for m in marks or []]
    payload = {
        "movie_ids": marked,
        "more_movie_ids": [int(m) for m in this.get("more_movie_ids", [])],
        "less_movie_ids": [int(m) for m in this.get("less_movie_ids", [])],
        "kind": this.get("kind", "none"),
        "rounds": len(rounds),
        "direction_norm": round(float(this.get("direction_norm", 0.0)), 6),
        "residual": None if this.get("residual") is None else round(float(this["residual"]), 6),
        "code": [
            {"atom_id": c["atom_id"], "label": c["label"], "coef": float(c["coef"]),
             "coef_raw": float(c.get("coef_raw", c["coef"])), **bar_trace_fields(c)}
            for c in this.get("code", [])
        ],
        "step": [round(float(x), 6) for x in (this["step"] if this.get("step") is not None else [])],
        "step_norm": float(this.get("step_norm", 0.0)),
        "step_norm_group": float(out.get("step_norm_group", 0.0)),
        "total_step_norm": float(out.get("step_norm", 0.0)),
        "shown": _bars(out.get("shown")),
        "act": this.get("act") or (active_model.get("example_step") or {}).get("act"),
        "k": this.get("k"),
        "nonneg": this.get("nonneg"),
        "atom_kind": out.get("atom_kind"),
        "beta": None if out.get("beta") is None else float(out["beta"]),
        "centre": EXAMPLE_STEP_CENTRE,
        # What the step is: with act "dense" the step is the direct latent step from the marked movies' item embeddings and
        # no SAE feature builds it; the bars and the code only explain it. With act "coded" the code's direction acts.
        "step_basis": "feature-code" if (this.get("act") or (active_model.get("example_step") or {}).get("act")) == "coded"
        else "direct-latent",
        "step_built_from_features": (this.get("act") or (active_model.get("example_step") or {}).get("act")) == "coded",
    }
    return record_event(
        "example-steering-applied",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="examples",
        steering_mode=active_model.get("steering_mode"),
        source="marks",
        raw_payload=payload,
    )


@transactional
def record_goal(text: str, *, participation_id: int, approach_index: int) -> SaeSteeringEvent:
    """The goal stated before a block (free text) as a ``goal-text`` event."""
    return record_event(
        "goal-text",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=1,
        modality="goal",
        source="goal-page",
        raw_payload={},  # the legacy envelope carries no free text
        event_payload={"text": text, "field": "block-goal"},
    )


@transactional
def record_study_goal(text: str, *, participation_id: int) -> SaeSteeringEvent:
    """The one goal of the whole study (goal_scope "study", free text) as a ``study-goal`` event, not bound to a block."""
    return record_event(
        "study-goal",
        participation_id=participation_id,
        iteration=1,
        modality="goal",
        source="goal-page",
        raw_payload={},  # the legacy envelope carries no free text
        event_payload={"text": text, "field": "study-goal", "scope": "study"},
        allow_no_approach=True,
    )


@transactional
def record_global_reset(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    trigger: Optional[str] = None,
    scope: str = "all-features",
    active_model: Optional[dict] = None,
) -> SaeResetAction:
    event = record_event(
        "global-reset",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="reset",
        steering_mode=(active_model or {}).get("steering_mode"),
        source="reset",
        raw_payload={"trigger": trigger, "scope": scope},
    )
    reset_row = SaeResetAction(
        study_run_id=event.study_run_id,
        approach_run_id=event.approach_run_id,
        participation_id=event.participation_id,
        event_id=event.id,
        iteration=int(iteration),
        trigger=trigger,
        scope=scope,
        created_at=utcnow(),
    )
    db.session.add(reset_row)
    db.session.flush()
    _attach_refs(event, sae_steering_event=event.id, sae_reset_action=reset_row.id)
    return reset_row


@transactional
def record_feature_adjustment(
    *,
    participation_id: int,
    approach_index: int,
    raw_adjustments: dict,
    recommendation_adjustments: dict,
    previous_adjustments: dict,
    resulting_adjustments: dict,
    active_model: dict,
    iteration: int,
    modality: str,
    search_context: dict,
    control_state: list,
    liked_movies: list,
    example_adjustments: dict,
    example_metadata: dict,
    cluster_map: Optional[dict] = None,
    steering_changed: Optional[bool] = None,
    text_requests_acted: Optional[dict] = None,
) -> SaeSteeringEvent:
    model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    conf = _conf(_participation(participation_id))
    names = _feature_names(conf, model_id)
    searched_feature_ids = {
        str(item.get("id"))
        for item in (search_context or {}).get("adjusted_features", [])
        if item.get("id") is not None
    }
    normalized_control_state: list[dict] = []
    search_queries: list[str] = []
    for item in control_state or []:
        raw_feature_id = item.get("id")
        if raw_feature_id is None:
            continue
        feature_id = str(raw_feature_id)
        item_search_query = item.get("search_query")
        if item_search_query and item_search_query not in search_queries:
            search_queries.append(str(item_search_query))
        normalized_control_state.append(
            {
                "id": feature_id,
                "label": item.get("label"),
                "description": item.get("description"),
                "before": float(item.get("before", 0) or 0),
                "after": float(item.get("after", 0) or 0),
                "delta": float(item.get("delta", 0) or 0),
                "source": item.get("source")
                or ("search" if feature_id in searched_feature_ids else "displayed"),
                "search_query": item.get("search_query"),
            }
        )
    for item in (search_context or {}).get("adjusted_features", []):
        query = item.get("query")
        if query and query not in search_queries:
            search_queries.append(str(query))
    if search_queries:
        event_source = "search"
    elif example_adjustments:
        event_source = "selected-movie-examples"
    else:
        event_source = "displayed-controls"
    payload = {
        "raw_cluster_adjustments": raw_adjustments,
        "previous_neuron_adjustments": previous_adjustments,
        "resulting_neuron_adjustments": resulting_adjustments,
        "recommendation_neuron_adjustments": recommendation_adjustments,
        "selected_movie_example_neuron_adjustments": example_adjustments,
        "selected_movie_example_metadata": example_metadata,
        "cluster_details": _cluster_details(
            model_id, raw_adjustments, cluster_map=cluster_map or {}
        ),
        "liked_movie_ids": liked_movies,
        "search_context": search_context,
    }
    event = record_event(
        "feature-adjustment",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality=modality,
        steering_mode=active_model.get("steering_mode"),
        source=event_source,
        search_query="; ".join(search_queries) if search_queries else None,
        raw_payload=payload,
        event_payload=dict(
            payload,
            control_state=normalized_control_state,
            modality=modality,
            source=event_source,
            strategy=conf.get("reranking_strategy"),
            **({"steering_changed": bool(steering_changed)} if steering_changed is not None else {}),
            # text bridge: the block's active clauses (with counts) that acted on this list
            **({"text_requests": text_requests_acted} if text_requests_acted is not None else {}),
            # the feature trace (intervention-aware catalogues): the features of the sliders moved in this action and the
            # features that act after it, each with feature number, shown label, plain name, name_status, coef
            **(dict(zip(("features", "acting_features"), _slider_trace(
                names, raw_adjustments, recommendation_adjustments, control_state,
                cluster_map or load_semantic_clusters(model_id, catalogue_of_config(conf)).get("cluster_map", {}))))
               if names is not None else {}),
        ),
    )
    now = utcnow()
    nonzero_rows = 0
    for entry in normalized_control_state:
        if abs(entry["delta"]) < 1e-9:
            continue
        nonzero_rows += 1
        db.session.add(
            SaeFeatureAdjustment(
                study_run_id=event.study_run_id,
                approach_run_id=event.approach_run_id,
                participation_id=event.participation_id,
                event_id=event.id,
                iteration=int(iteration),
                feature_id=entry["id"],
                cluster_label=entry["label"],
                before_value=entry["before"],
                after_value=entry["after"],
                delta=entry["delta"],
                applied_via=entry["source"],
                search_query=entry.get("search_query"),
                created_at=now,
            )
        )
    if nonzero_rows:
        if event.approach_run_id is not None:
            approach_run = db.session.get(SaeApproachRun, event.approach_run_id)
            if approach_run is not None:
                approach_run.total_slider_changes = (
                    int(approach_run.total_slider_changes or 0) + nonzero_rows
                )
    _attach_refs(event, sae_steering_event=event.id, adjustment_rows=nonzero_rows)
    db.session.flush()
    return event


@transactional
def record_recommendation_set(
    recommendations: list,
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    list_id: str,
    steering_mode: str,
    debug_payload: dict,
    no_steering: Optional[bool] = None,
    replaced_share: Optional[float] = None,
    list_without_step: Optional[list] = None,
) -> SaeRecommendationSet:
    participation = _participation(participation_id)
    conf = _conf(participation)
    approach_run = ensure_approach_run(participation.id, approach_index=approach_index, conf=conf)
    study_run = ensure_study_run(participation.id)
    rec_set = SaeRecommendationSet(
        study_run_id=study_run.id,
        approach_run_id=approach_run.id,
        participation_id=participation.id,
        approach_index=approach_run.approach_index,
        approach_name=approach_run.approach_name,
        iteration=int(iteration),
        list_id=list_id,
        steering_mode=steering_mode,
        generated_at=utcnow(),
        debug_payload=debug_payload or {},
    )
    db.session.add(rec_set)
    db.session.flush()
    for rank, row in enumerate(recommendations or [], start=1):
        movie_id = row.get("movie_idx", row.get("movie_id"))
        title = row.get("title")
        genres = row.get("metadata", row.get("genres"))
        if movie_id is None or not title or genres is None:
            raise AuditContractError("Recommendation item missing movie_id/title/genres")
        db.session.add(
            SaeRecommendationItem(
                recommendation_set_id=rec_set.id,
                movie_id=int(movie_id),
                title=str(title),
                genres=str(genres),
                rank=rank,
                list_id=list_id,
                score=row.get("score"),
                cf_score=row.get("cf_score"),
                genre_score=row.get("genre_score"),
                steering_score=row.get("steering_score"),
                raw_payload=dict(row),
            )
        )
    db.session.flush()
    # which list of the block this is (1 = first; rounds + 1 = the final list); the iteration below is the round of
    # the request that produced it (2026-11-28)
    list_number = (
        db.session.query(func.count(SaeRecommendationSet.id))
        .filter(SaeRecommendationSet.approach_run_id == approach_run.id)
        .scalar()
    )
    event = record_event(
        "recommendations-shown",
        participation_id=participation_id,
        approach_index=approach_run.approach_index,
        iteration=iteration,
        modality="recommendations",
        steering_mode=steering_mode,
        raw_payload={
            "recommendation_set_id": rec_set.id,
            "movie_count": len(recommendations or []),
            "list_id": list_id,
        },
        event_payload={
            "recommendation_set_id": rec_set.id,
            "movie_count": len(recommendations or []),
            "list_id": list_id,
            "steering_mode": steering_mode,
            "items": [
                {
                    "rank": rank,
                    "movie_id": row.get("movie_idx", row.get("movie_id")),
                    "title": row.get("title"),
                    "genres": row.get("metadata", row.get("genres")),
                    "score": row.get("score"),
                    "cf_score": row.get("cf_score"),
                    "genre_score": row.get("genre_score"),
                    "steering_score": row.get("steering_score"),
                }
                for rank, row in enumerate(recommendations or [], start=1)
            ],
            "debug": debug_payload or {},
            **({"no_steering": bool(no_steering)} if no_steering is not None else {}),
            **({"replaced_share": float(replaced_share)} if replaced_share is not None else {}),
            **({"list_without_step": [int(m) for m in list_without_step]} if list_without_step is not None else {}),
            "list_number": int(list_number or 0),
        },
    )
    _attach_refs(event, sae_steering_event=event.id, sae_recommendation_set=rec_set.id)
    return rec_set


def acting_controls(touched, cumulative: dict, cluster_map: dict, control_state: Optional[list] = None) -> list:
    """The controls that act after a list request, the ones the page keeps in Previous adjustments: ``[{"id", "value"}]``.

    A control acts when one of its SAE features carries a value in the server's cumulative record (``cumulative``:
    {feature: value}); ``touched`` are the control ids moved in the block. The order and ``value`` (the slider's
    position) are those of the control state the page sent with the request; an acting control the page did not
    name follows, in id order, without a value."""
    cumulative = cumulative or {}

    def acts(key) -> bool:
        try:
            return abs(float(cumulative.get(str(key), 0) or 0)) > 0.001
        except (TypeError, ValueError):
            return False

    acting = set()
    for cid in touched or ():
        units = _control_units(str(cid), cluster_map)
        if any(acts(u) for u in units) if units else acts(cid):
            acting.add(str(cid))
    out, seen = [], set()
    for item in control_state or []:
        cid = str(item.get("id")) if isinstance(item, dict) and item.get("id") is not None else None
        if cid in acting and cid not in seen:
            seen.add(cid)
            try:
                value = float(item.get("after", 0) or 0)
            except (TypeError, ValueError):
                value = None
            out.append({"id": cid, "value": value})
    out.extend({"id": cid, "value": None} for cid in sorted(acting - seen))
    return out


@transactional
def record_sliders_shown(
    features: list,
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    active_model: dict,
    screen: str,
    panel_visible: bool = True,
    reasons: Optional[dict] = None,
    reason: Optional[str] = None,
    kept: Optional[list] = None,
    selection_rule: Optional[str] = None,
) -> SaeSteeringEvent:
    """The exposure record (``sliders-shown``): every slider control on screen with one list of a block, moved or not.

    ``features``: the slider grid the server gave the page for this list, in display order (the session's
    ``current_features``). ``kept``: the controls that act after the request (``acting_controls``); the page shows
    them in Previous adjustments and not in the grid. ``screen``: "block-start" (the page of a block built for the
    first time), "reload" (built again), "page" (one of the two: decided here from the lists the block already has)
    or "list" (after Get Recommendations). ``panel_visible`` False: the list is the
    block's final list, whose page hides the steering panel, so no control is on screen and none is listed.
    ``reasons`` {control id: why it is in the grid} (``reason`` for every control without one).

    Written right after the list's ``recommendations-shown``: ``list_number`` and ``recommendation_set_id`` are those
    of the newest list of the block. It reads the selection and never changes it."""
    participation = _participation(participation_id)
    conf = _conf(participation)
    model = active_model or {}
    model_id = model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    registry = load_semantic_clusters(model_id, catalogue_of_config(conf)) or {}
    names = registry.get("feature_names") or None
    cluster_map = registry.get("cluster_map") or {}
    by_id = {str(c.get("cluster_id")): c for c in registry.get("clusters") or []}
    approach_run = ensure_approach_run(participation.id, approach_index=approach_index, conf=conf)
    list_number, last_set = (
        db.session.query(func.count(SaeRecommendationSet.id), func.max(SaeRecommendationSet.id))
        .filter(SaeRecommendationSet.approach_run_id == approach_run.id)
        .one()
    )
    from_search = {
        str(row.feature_id)
        for row in SaeFeatureAdjustment.query.filter_by(approach_run_id=approach_run.id, applied_via="search")
    }

    def control(position: int, place: str, cid: str, shown_label, extra: dict) -> dict:
        entry = by_id.get(cid) or {}
        units = _control_units(cid, cluster_map)
        row = {"position": position, "place": place, "control_id": cid, "features": units,
               "label": shown_label if shown_label is not None else entry.get("label")}
        if names is not None and len(units) == 1:  # one SAE feature per control: its number, plain name and status
            trace = feature_trace(names, units[0])
            row.update(feature=trace["feature"], name=trace["name"], name_status=trace["name_status"])
        else:  # a grouped concept: its features are the list above, its name is the concept's
            row["name"] = entry.get("name") or entry.get("label") or row["label"]
        row.update({k: v for k, v in extra.items() if v is not None})
        return row

    kept = [k for k in (kept or []) if isinstance(k, dict) and k.get("id") is not None] if panel_visible else []
    kept_ids = {str(k["id"]) for k in kept}
    grid = [f for f in (features or []) if isinstance(f, dict) and f.get("id") is not None
            and str(f["id"]) not in kept_ids] if panel_visible else []
    controls = [
        control(i, "grid", str(f["id"]), f.get("label"), {"reason": (reasons or {}).get(str(f["id"])) or reason})
        for i, f in enumerate(grid, start=1)
    ] + [
        control(i, "previous-adjustments", str(k["id"]), None,
                {"reason": "kept-moved", "added_from": "search" if str(k["id"]) in from_search else "displayed",
                 "value": k.get("value")})
        for i, k in enumerate(kept, start=1)
    ]
    if screen == "page":  # the page of the block: built for the first time, or again (a reload)
        screen = "block-start" if int(list_number or 0) <= 1 else "reload"
    payload = {
        "screen": str(screen),
        "list_number": int(list_number or 0),
        "panel_visible": bool(panel_visible),
        "n_controls": len(controls),
        "n_grid": len(grid),
        "controls": controls,
        "num_sliders": int(conf.get("num_sliders", 16) or 0),
        "sae_model_id": str(model_id),
        **_identity_fields(conf, model_id),
        **({"recommendation_set_id": int(last_set)} if last_set is not None else {}),
        **({"selection_rule": str(selection_rule)} if selection_rule else {}),
    }
    event = record_event(
        "sliders-shown",
        participation_id=participation_id,
        approach_index=approach_run.approach_index,
        iteration=iteration,
        modality=None,  # not a steering action: the dashboard counts the envelope rows by modality
        steering_mode=model.get("steering_mode"),
        raw_payload={k: payload[k] for k in ("screen", "list_number", "panel_visible", "n_controls", "n_grid")},
        event_payload=payload,
    )
    _attach_refs(event, sae_steering_event=event.id, sae_recommendation_set=last_set)
    return event


def lookup_recommendation_set_id(
    *,
    participation_id: int,
    approach_index: int,
    list_id: str,
) -> Optional[int]:
    """Return the most recent recommendation set id for an approach+list_id pair."""
    rec_set = (
        SaeRecommendationSet.query.filter(
            SaeRecommendationSet.participation_id == participation_id,
            SaeRecommendationSet.approach_index == int(approach_index),
            SaeRecommendationSet.list_id == list_id,
        )
        .order_by(SaeRecommendationSet.generated_at.desc(), SaeRecommendationSet.id.desc())
        .first()
    )
    return rec_set.id if rec_set else None


#: Mapping from the *column* list_id used in side-by-side comparison mode
#: to the approach_index that owns that column. Sequential studies use
#: ``list_id="recs-single"`` and stay with the caller-provided
#: ``approach_index`` (== current_phase).
_COMPARISON_LIST_TO_APPROACH = {
    "recs-model-a": 0,
    "recs-model-b": 1,
}


@transactional
def record_movie_feedback(
    data: dict,
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    extra: Optional[dict] = None,
) -> SaeMovieFeedback:
    participation = _participation(participation_id)
    conf = _conf(participation)
    movie_id = data.get("movie_id")
    if movie_id is None:
        raise AuditContractError("Movie feedback missing movie_id")
    list_id = data.get("list_id")
    if not list_id:
        raise AuditContractError("Movie feedback missing list_id")
    # Side-by-side studies keep ``current_phase`` at 0 for both columns
    # because there is no phase boundary between them. The *column*
    # determines the approach: ``recs-model-a`` → approach 0,
    # ``recs-model-b`` → approach 1. Without this remap, a like on the
    # right-hand column would look up SaeRecommendationSet
    # (approach_index=0, list_id="recs-model-b") which does not exist
    # (column B's rec set was written with approach_index=1) and the
    # whole feedback row is dropped on the floor with a 400. The
    # remap fixes a critical data-loss bug, see design-decisions §22.
    if list_id in _COMPARISON_LIST_TO_APPROACH:
        approach_index = _COMPARISON_LIST_TO_APPROACH[list_id]
    approach_run = ensure_approach_run(participation.id, approach_index=approach_index, conf=conf)
    loader = load_ml_dataset(ml_variant=get_study_dataset_variant(conf))
    movie = _movie_snapshot(loader, movie_id)
    rec_set_id = lookup_recommendation_set_id(
        participation_id=participation.id,
        approach_index=approach_index,
        list_id=list_id,
    )
    if rec_set_id is None:
        raise AuditContractError(
            f"Movie feedback cannot be linked to a recommendation set for "
            f"approach={approach_index}, list_id={list_id}"
        )
    final_iteration = int(data.get("iteration", iteration))
    action = data.get("action", "neutral")
    event = record_event(
        "movie-feedback",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=final_iteration,
        modality="movie-feedback",
        steering_mode=approach_run.steering_mode,
        raw_payload={
            "movie_id": int(movie["movie_id"]),
            "action": action,
            "rank": data.get("rank"),
            "list_id": list_id,
            "recommendation_set_id": rec_set_id,
            **(extra or {}),  # additive: list_number, selection_scope
        },
    )
    feedback = SaeMovieFeedback(
        study_run_id=event.study_run_id,
        approach_run_id=approach_run.id,
        recommendation_set_id=rec_set_id,
        participation_id=participation.id,
        event_id=event.id,
        approach_index=approach_index,
        approach_name=approach_run.approach_name,
        iteration=final_iteration,
        movie_id=movie["movie_id"],
        title=movie["title"],
        genres=movie["genres"],
        rank=data.get("rank"),
        list_id=list_id,
        action=action,
        created_at=utcnow(),
    )
    db.session.add(feedback)
    db.session.flush()
    _attach_refs(event, sae_steering_event=event.id, sae_movie_feedback=feedback.id)
    return feedback


@transactional
def record_selection_prefilled(
    *,
    participation_id: int,
    approach_index: int,
    iteration: int,
    source_approach_index: int,
    movies: list,
    not_on_list: list,
    list_id: str = "recs-single",
) -> SaeSteeringEvent:
    """The starting list of a second or later block opened with an earlier starting selection filled in
    (service/selections.py). One ``selection-prefilled`` event says which movies and from which block; each movie also
    gets a ``movie-feedback`` event (action like, ``prefilled`` true, with its rank), so that everything that reads the
    selections of a list (the recall aid, the block summary, the counts) sees a filled-in movie as selected, and the
    analysis can still tell it from a click. ``movies``: ``[{"movie_id", "rank"}]`` in the list's order."""
    movie_ids = [int(m["movie_id"]) for m in movies]
    rec_set_id = lookup_recommendation_set_id(
        participation_id=participation_id, approach_index=approach_index, list_id=list_id)
    event = record_event(
        "selection-prefilled",
        participation_id=participation_id,
        approach_index=approach_index,
        iteration=iteration,
        modality="movie-feedback",
        source="prefill",
        raw_payload={
            "list_number": 1,
            "selection_scope": "starting",
            "source_approach_index": int(source_approach_index),
            "movie_ids": movie_ids,
            "n_prefilled": len(movie_ids),
            "not_on_list": [int(m) for m in not_on_list or []],
            **({"recommendation_set_id": rec_set_id} if rec_set_id is not None else {}),
        },
    )
    for movie in movies:
        record_movie_feedback(
            {"movie_id": int(movie["movie_id"]), "action": "like", "rank": movie.get("rank"), "list_id": list_id,
             "iteration": iteration},
            participation_id=participation_id,
            approach_index=approach_index,
            iteration=iteration,
            extra={"list_number": 1, "selection_scope": "starting", "prefilled": True},
        )
    return event


@transactional
def complete_approach_run(
    approach_index: int, *, participation_id: int, summary: dict
) -> SaeApproachRun:
    participation = _participation(participation_id)
    approach_run = ensure_approach_run(
        participation.id, approach_index=approach_index, conf=_conf(participation)
    )
    approach_run.completed_at = utcnow()
    approach_run.status = "completed"
    approach_run.final_liked_count = summary.get("final_liked_count")
    approach_run.iterations_used = summary.get("iterations_used")
    if summary.get("total_slider_changes") is not None:
        approach_run.total_slider_changes = int(summary["total_slider_changes"])
    approach_run.summary = summary
    db.session.flush()
    record_event(
        "approach-complete",
        participation_id=participation_id,
        approach_index=approach_run.approach_index,
        steering_mode=approach_run.steering_mode,
        raw_payload=summary,
    )
    return approach_run


@transactional
def record_questionnaire_response(
    response_type: str,
    answers: dict,
    *,
    participation_id: int,
    approach_index: Optional[int] = None,
    questionnaire_file: Optional[str] = None,
    derived: Optional[dict] = None,
) -> SaeQuestionnaireResponse:
    if not answers:
        raise AuditContractError("Questionnaire answers are required")
    participation = _participation(participation_id)
    study_run = ensure_study_run(participation.id)
    approach_run = None
    if approach_index is not None:
        approach_run = ensure_approach_run(
            participation.id, approach_index=int(approach_index), conf=_conf(participation)
        )
    response = SaeQuestionnaireResponse(
        study_run_id=study_run.id,
        approach_run_id=approach_run.id if approach_run else None,
        participation_id=participation.id,
        response_type=response_type,
        approach_index=approach_run.approach_index if approach_run else None,
        approach_name=approach_run.approach_name if approach_run else None,
        questionnaire_file=questionnaire_file,
        answers=answers,
        submitted_at=utcnow(),
        attention_check_passed=attention_checks.evaluate_for_file(
            questionnaire_file, answers
        ),
    )
    db.session.add(response)
    db.session.flush()
    event = record_event(
        f"{response_type}-questionnaire",
        participation_id=participation_id,
        approach_index=response.approach_index,
        modality="questionnaire",
        raw_payload={
            "response_id": response.id,
            "answer_count": len(answers),
            "questionnaire_file": questionnaire_file,
        },
        event_payload={
            "response_id": response.id,
            "answer_count": len(answers),
            "questionnaire_file": questionnaire_file,
            "answers": answers,
            "attention_check_passed": response.attention_check_passed,
            **(derived or {}),
        },
        allow_no_approach=approach_run is None,
    )
    _attach_refs(event, sae_steering_event=event.id, sae_questionnaire_response=response.id)
    return response


@transactional
def record_autosave_snapshot(
    data: dict, *, participation_id: int, iteration: int
) -> SaeSteeringEvent:
    return record_event(
        "autosave",
        participation_id=participation_id,
        iteration=iteration,
        modality="system",
        raw_payload={
            "trigger": data.get("trigger"),
            "liked_movies": data.get("liked_movies", []),
            "feature_adjustments": data.get("feature_adjustments", {}),
            "activity_snapshot": data.get("activity_snapshot", {}),
            "client_timestamp": data.get("timestamp"),
        },
        allow_no_approach=True,
    )


@transactional
def _complete_study_run(participation_id: int) -> None:
    participation = _participation(participation_id)
    run = ensure_study_run(participation_id)
    now = utcnow()
    run.finished_at = now
    run.status = "completed"
    if participation.time_finished is None:
        participation.time_finished = now
    db.session.flush()
    _stage_event(
        "study-complete",
        {"status": "completed", "finished_at": now.isoformat()},
        participation,
    )


def complete_study_run(participation_id: int) -> None:
    """Mark the study run and the participation finished, in one transaction with its event.

    Afterwards the completeness check runs and its verdict is stored and logged; a failing
    check never blocks the participant.
    """
    _complete_study_run(participation_id)
    from . import completeness

    completeness.run_after_participation(participation_id)
