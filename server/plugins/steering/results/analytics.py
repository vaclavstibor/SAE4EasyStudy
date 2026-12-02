"""Results dashboard analytics built from typed SAE audit tables.

Every aggregate is computed from typed columns, never from JSON blobs.
The shape is intentionally generic so adding a new modality, questionnaire,
or chart does not require changing the analytics contract.
"""

from __future__ import annotations

import datetime
import json
from collections import Counter, defaultdict

from sqlalchemy import func, true

from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.platform.shared.common import load_user_study_config_by_guid
from server.plugins.steering.persistence.models import (
    SaeApproachRun,
    SaeExampleSteering,
    SaeFeatureAdjustment,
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

from ..constants import PROLIFIC_BASE_URL
from ..service.study_monitor import excluded_ids
from ..study_config import approach_label, normalize_study_config

# Canonical modality names that the dashboard knows how to render. The order
# determines display order inside each approach card. New modalities only
# need an entry in ``_MODALITY_LABELS`` + a branch in
# ``_modality_metrics_for_approach``; the frontend renders them
# data-drivenly.
_MODALITY_LABELS: dict[str, str] = {
    "sliders": "Slider steering",
    "toggles": "Toggle steering",
    "text": "Text steering",
    "examples": "Example movies",
    "reset": "Reset events",
}

# Placeholder cluster labels written when the steering source could not
# attach a human-readable LLM name (most commonly: features touched by the
# text pipeline). They are filtered out of *cluster*-based aggregates but
# still counted as raw adjustments.
_PLACEHOLDER_CLUSTER_LIKE_PATTERNS = (
    "feature\\_%",
    "cluster\\_%",
    "feature cluster\\_%",
)

# Helpers


def _counted(user_study_id):
    """SQL condition: the study run is not of a test or withdrawn participation."""
    from ..service.study_monitor import excluded_ids

    ids = excluded_ids(user_study_id)
    return SaeStudyRun.participation_id.notin_(ids) if ids else true()


def safe_parse_json(raw):
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return {}


def build_prolific_block(extra_data, study_config=None):
    extra = safe_parse_json(extra_data) if not isinstance(extra_data, dict) else extra_data
    pid = (extra or {}).get("PROLIFIC_PID")
    study_id = (extra or {}).get("PROLIFIC_STUDY_ID")
    session_id = (extra or {}).get("PROLIFIC_SESSION_ID")
    completion_code = (
        (study_config or {}).get("prolific_code") if isinstance(study_config, dict) else None
    )
    completion_url = f"{PROLIFIC_BASE_URL}?cc={completion_code}" if completion_code else None
    return {
        "pid": pid,
        "study_id": study_id,
        "session_id": session_id,
        "completion_code": completion_code,
        "completion_url": completion_url,
    }


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values):
    cleaned = [v for v in values if v is not None]
    if not cleaned:
        return None
    return sum(cleaned) / len(cleaned)


def _round(value, digits=3):
    if value is None:
        return None
    return round(value, digits)


# Modality observations


def _selected_rank_distribution(user_study_id: int, config_models: list[dict]) -> dict:
    """Histogram of rank for liked movies, grouped by approach identity.

    Cross-participant aggregations MUST group by ``SaeApproachRun.approach_id``
    (stable identity from the study config), NOT by
    ``SaeMovieFeedback.approach_index`` (per-participant phase position),
    because the approach order is randomized per participant.

    The user_study_id filter keeps the query restricted to the current study.
    Buckets are inclusive ranks (1, 2, 3, ...). Missing ranks (legacy data)
    are dropped to keep the chart honest. The returned dict preserves the
    config-models order (Python dicts are insertion-ordered), so the
    dashboard renders approaches A / B / ... left-to-right consistently.
    """
    rows = (
        db.session.query(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeMovieFeedback.rank,
            func.count(SaeMovieFeedback.id),
        )
        .join(SaeApproachRun, SaeMovieFeedback.approach_run_id == SaeApproachRun.id)
        .join(SaeStudyRun, SaeMovieFeedback.study_run_id == SaeStudyRun.id)
        .filter(
            SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id),
            SaeMovieFeedback.action == "like",
            SaeMovieFeedback.rank.isnot(None),
        )
        .group_by(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeMovieFeedback.rank,
        )
        .all()
    )
    by_approach: dict[str, dict] = {}
    for i, model in enumerate(config_models):
        approach_id = str(model.get("id") or f"approach_{i + 1}")
        by_approach[approach_id] = {
            "label": model.get("name") or approach_label(i),
            "rank_counts": {},
            "total": 0,
        }
    for approach_id, approach_name, rank, cnt in rows:
        bucket = by_approach.setdefault(
            str(approach_id),
            {"label": approach_name, "rank_counts": {}, "total": 0},
        )
        bucket["rank_counts"][str(int(rank))] = int(cnt)
        bucket["total"] += int(cnt)
    return by_approach


def _approach_run_ids_by_approach(user_study_id: int) -> dict[str, list[int]]:
    """Return ``{approach_id: [approach_run.id, ...]}`` for the given study.

    Used as the join key for every per-approach modality aggregate so each
    function gets a single pre-computed scope instead of re-running the
    same join. Returns an empty dict when no approach runs exist.
    """
    rows = (
        db.session.query(SaeApproachRun.approach_id, SaeApproachRun.id)
        .join(SaeStudyRun, SaeApproachRun.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id))
        .all()
    )
    grouped: dict[str, list[int]] = defaultdict(list)
    for approach_id, run_id in rows:
        grouped[str(approach_id)].append(int(run_id))
    return grouped


def _slider_movement_by_position(user_study_id: int, config_models: list[dict]) -> dict:
    """Mean absolute slider delta per cluster label, grouped by approach identity.

    Grouped by ``SaeApproachRun.approach_id`` so that cross-participant
    aggregates remain stable under randomized approach order.

    Only rows whose ``cluster_label`` is a non-empty human-readable cluster
    name pass through — bare ``feature_<n>`` / ``cluster_<n>`` placeholders
    are filtered out at the SQL layer because they are the noisy
    "unnamed-feature" entries that swamp the chart without conveying any
    interpretable signal. The dashboard advertises this as a *cluster*
    movement chart, not a feature movement chart.

    Returns the top 20 most-moved clusters per approach so the chart stays
    legible.
    """
    placeholder_filters = [
        ~SaeFeatureAdjustment.cluster_label.ilike(pattern, escape="\\")
        for pattern in _PLACEHOLDER_CLUSTER_LIKE_PATTERNS
    ]
    rows = (
        db.session.query(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeFeatureAdjustment.cluster_label,
            SaeFeatureAdjustment.feature_id,
            func.avg(func.abs(SaeFeatureAdjustment.delta)).label("mean_abs"),
            func.count(SaeFeatureAdjustment.id).label("n"),
        )
        .join(SaeApproachRun, SaeFeatureAdjustment.approach_run_id == SaeApproachRun.id)
        .join(SaeStudyRun, SaeApproachRun.study_run_id == SaeStudyRun.id)
        .filter(
            SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id),
            SaeFeatureAdjustment.cluster_label.isnot(None),
            SaeFeatureAdjustment.cluster_label != "",
            *placeholder_filters,
        )
        .group_by(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeFeatureAdjustment.cluster_label,
            SaeFeatureAdjustment.feature_id,
        )
        .all()
    )
    by_approach: dict[str, dict] = {}
    for i, model in enumerate(config_models):
        approach_id = str(model.get("id") or f"approach_{i + 1}")
        by_approach[approach_id] = {
            "label": model.get("name") or approach_label(i),
            "clusters": [],
        }
    for approach_id, approach_name, label, feature_id, mean_abs, n in rows:
        bucket = by_approach.setdefault(
            str(approach_id),
            {"label": approach_name, "clusters": []},
        )
        bucket["clusters"].append(
            {
                # a single unit's name may repeat: its row says which unit ("name (unit_n)"); a concept's row is its name
                "cluster_label": "%s (%s)" % (label, feature_id) if str(feature_id).startswith("unit_") else label,
                "mean_abs_delta": _round(_to_float(mean_abs), 4),
                "n": int(n or 0),
            }
        )
    for bucket in by_approach.values():
        bucket["clusters"].sort(key=lambda r: r["mean_abs_delta"] or 0, reverse=True)
        bucket["clusters"] = bucket["clusters"][:20]
    return by_approach


def _approach_modality_breakdown(
    user_study_id: int, config_models: list[dict], conditions: dict | None = None
) -> dict:
    """One card per approach (config order) with what its participants did, in the participant's words.

    The figures come from the event log (``results/activity.py``; 2026-11-28): the typed audit tables miss the click
    condition (no ``sae_example_steering`` rows), the text bridge (no ``sae_text_steering_match`` rows) and, without the
    page's control state, the slider moves. Each card lists the control of the approach (sliders, text or marks) and
    the reset button; a figure that has no meaning for an approach is not listed.

    Shape (unchanged): ``{approach_id: {label, steering_mode, modalities_enabled, participations,
    modalities: {name: {label, metrics: [{key, label, value, fmt}]}}}}``.
    """
    from ..service.study_monitor import excluded_ids
    from . import activity

    if conditions is None:
        conditions = activity.per_condition(user_study_id, config_models, excluded_ids(user_study_id))

    def metric(key: str, label: str, value, fmt: str = "int") -> dict:
        return {"key": key, "label": label, "value": value, "fmt": fmt}

    breakdown: dict[str, dict] = {}
    for i, model in enumerate(config_models):
        approach_id = str(model.get("id") or f"approach_{i + 1}")
        c = conditions.get(approach_id) or {}
        enabled = list(model.get("enabled_modalities") or [])
        mode = str(model.get("steering_mode") or "")
        modalities: dict[str, dict] = {}
        if mode in ("sliders", "toggles", "both", "hybrid") or "sliders" in enabled:
            modalities["sliders"] = {"label": "Sliders", "metrics": [
                metric("sliders_moved", "Slider changes sent (all participants)", c.get("sliders_moved")),
                metric("sliders_moved_per_participant", "Slider changes per participant",
                       c.get("sliders_moved_per_participant"), "decimal"),
                metric("searches", "Concept searches", c.get("searches")),
                metric("search_concepts_moved", "Found concepts moved", c.get("search_concepts_moved")),
            ]}
        if mode in ("text", "both", "hybrid") or "text" in enabled:
            modalities["text"] = {"label": "Text requests", "metrics": [
                metric("text_applied", "Requests applied", c.get("text_applied")),
                metric("text_applied_per_participant", "Requests applied per participant",
                       c.get("text_applied_per_participant"), "decimal"),
                metric("text_found_nothing", "Requests that found nothing", c.get("text_found_nothing")),
                metric("requests_removed", "Requests removed", c.get("requests_removed")),
            ]}
        if mode == "examples" or "examples" in enabled:
            modalities["examples"] = {"label": "Marks (More / Less like this)", "metrics": [
                metric("c_requests", "Requests applied (Get Recommendations)", c.get("c_requests")),
                metric("c_more_per_participant", "\"More like this\" marks per participant",
                       c.get("c_more_per_participant"), "decimal"),
                metric("c_less_per_participant", "\"Less like this\" marks per participant",
                       c.get("c_less_per_participant"), "decimal"),
                metric("c_more_per_round", "\"More like this\" marks per round", c.get("c_more_per_round"), "decimal"),
                metric("c_less_per_round", "\"Less like this\" marks per round", c.get("c_less_per_round"), "decimal"),
                metric("c_without_marks", "Requests without a mark", c.get("c_without_marks")),
                metric("marks_removed", "Marks removed", c.get("marks_removed")),
            ]}
        if "reset" in enabled:
            modalities["reset"] = {"label": "Reset all controls", "metrics": [
                metric("reset_count", "Resets", c.get("resets")),
            ]}
        breakdown[approach_id] = {
            "label": model.get("name") or approach_label(i),
            "steering_mode": model.get("steering_mode"),
            "modalities_enabled": enabled,
            "modalities": modalities,
            "participations": c.get("started", 0),
        }
    return breakdown


def _text_prompt_cluster_mappings(user_study_id: int) -> list[dict]:
    """Return one row per (approach_id, query_text, cluster_label) with aggregate weight.

    The ``approach_id`` is the stable identifier from the study config; the
    dashboard groups the table by approach so participants who only saw a
    text-enabled approach are not mixed with slider-only data.
    """
    rows = (
        db.session.query(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeTextSteeringQuery.query_text,
            SaeTextSteeringMatch.cluster_id,
            SaeTextSteeringMatch.label,
            func.avg(SaeTextSteeringMatch.weight).label("mean_weight"),
            func.count(SaeTextSteeringMatch.id).label("n"),
        )
        .join(
            SaeTextSteeringMatch,
            SaeTextSteeringMatch.query_id == SaeTextSteeringQuery.id,
        )
        .join(SaeApproachRun, SaeTextSteeringQuery.approach_run_id == SaeApproachRun.id)
        .join(SaeStudyRun, SaeTextSteeringQuery.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id))
        .group_by(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeTextSteeringQuery.query_text,
            SaeTextSteeringMatch.cluster_id,
            SaeTextSteeringMatch.label,
        )
        .order_by(func.count(SaeTextSteeringMatch.id).desc())
        .limit(50)
        .all()
    )
    return [
        {
            "approach_id": approach_id,
            "approach_label": approach_name,
            "query_text": query,
            "cluster_id": cluster_id,
            "cluster_label": label,
            "mean_weight": _round(_to_float(mean_w), 3),
            "n": int(n or 0),
        }
        for approach_id, approach_name, query, cluster_id, label, mean_w, n in rows
    ]


# Approach and selection overview


def _approach_overview(user_study_id: int, config_models: list[dict]) -> dict:
    """One row per approach (stable identity) with overview metrics.

    Grouped by ``SaeApproachRun.approach_id`` so randomized per-participant
    approach order does not collapse two approaches into a single phase
    bucket. The result dict is keyed by ``approach_id`` and populated in
    config order so the dashboard renders A / B / ... left-to-right.
    """
    overview: dict[str, dict] = {}
    approach_rows = (
        SaeApproachRun.query.join(SaeStudyRun, SaeApproachRun.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id))
        .all()
    )
    grouped: dict[str, list[SaeApproachRun]] = defaultdict(list)
    for row in approach_rows:
        grouped[str(row.approach_id)].append(row)
    # Seed in config order so the rendering order is deterministic.
    for i, model in enumerate(config_models):
        approach_id = str(model.get("id") or f"approach_{i + 1}")
        rows = grouped.get(approach_id, [])
        if rows:
            mean_abs = (
                db.session.query(func.avg(func.abs(SaeFeatureAdjustment.delta)))
                .filter(SaeFeatureAdjustment.approach_run_id.in_([r.id for r in rows]))
                .scalar()
            )
            nonzero = (
                db.session.query(func.count(SaeFeatureAdjustment.id))
                .filter(SaeFeatureAdjustment.approach_run_id.in_([r.id for r in rows]))
                .scalar()
            ) or 0
            iterations = [r.iterations_used for r in rows if r.iterations_used is not None]
            sliders = [int(r.total_slider_changes or 0) for r in rows]
            overview[approach_id] = {
                "label": model.get("name") or rows[0].approach_name or approach_label(i),
                "participants": len(rows),
                "mean_iterations": _round(_mean(iterations), 3),
                "mean_abs_adjustment": _round(_to_float(mean_abs), 4),
                "mean_nonzero_adjustments": _round(nonzero / len(rows) if rows else None, 3),
                "mean_total_slider_changes": _round(_mean(sliders), 3),
            }
        else:
            overview[approach_id] = {
                "label": model.get("name", approach_label(i)),
                "participants": 0,
                "mean_iterations": None,
                "mean_abs_adjustment": None,
                "mean_nonzero_adjustments": None,
                "mean_total_slider_changes": None,
            }
    # Surface any approach_id we have data for that is no longer in the
    # config (stale data after a settings edit) — at the end, in observed
    # order, so the researcher can still see the rows.
    for approach_id, rows in grouped.items():
        if approach_id in overview:
            continue
        mean_abs = (
            db.session.query(func.avg(func.abs(SaeFeatureAdjustment.delta)))
            .filter(SaeFeatureAdjustment.approach_run_id.in_([r.id for r in rows]))
            .scalar()
        )
        nonzero = (
            db.session.query(func.count(SaeFeatureAdjustment.id))
            .filter(SaeFeatureAdjustment.approach_run_id.in_([r.id for r in rows]))
            .scalar()
        ) or 0
        iterations = [r.iterations_used for r in rows if r.iterations_used is not None]
        sliders = [int(r.total_slider_changes or 0) for r in rows]
        overview[approach_id] = {
            "label": rows[0].approach_name or approach_id,
            "participants": len(rows),
            "mean_iterations": _round(_mean(iterations), 3),
            "mean_abs_adjustment": _round(_to_float(mean_abs), 4),
            "mean_nonzero_adjustments": _round(nonzero / len(rows) if rows else None, 3),
            "mean_total_slider_changes": _round(_mean(sliders), 3),
        }
    return overview


def _selection_dynamics(user_study_id: int, config_models: list[dict]) -> dict:
    """Likes/neutrals per approach (stable identity) for the Selection Dynamics table.

    Grouped by ``SaeApproachRun.approach_id`` so randomized per-participant
    order does not produce two rows for the same approach. Returned in
    config-models order so the table is stable across reloads.
    """
    dynamics: dict[str, dict] = {}
    rows = (
        db.session.query(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeApproachRun.participation_id,
            SaeMovieFeedback.action,
            func.count(SaeMovieFeedback.id),
        )
        .join(SaeStudyRun, SaeApproachRun.study_run_id == SaeStudyRun.id)
        .outerjoin(SaeMovieFeedback, SaeMovieFeedback.approach_run_id == SaeApproachRun.id)
        .filter(SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id))
        .group_by(
            SaeApproachRun.approach_id,
            SaeApproachRun.approach_name,
            SaeApproachRun.participation_id,
            SaeMovieFeedback.action,
        )
        .all()
    )
    grouped: dict[str, dict] = {}
    for i, model in enumerate(config_models):
        approach_id = str(model.get("id") or f"approach_{i + 1}")
        grouped[approach_id] = {
            "label": model.get("name") or approach_label(i),
            "participants_with_feedback": set(),
            "total_like_events": 0,
            "total_neutral_events": 0,
            "_likes_per_participant": defaultdict(int),
        }
    for approach_id, approach_name, participation_id, action, cnt in rows:
        key = str(approach_id)
        bucket = grouped.setdefault(
            key,
            {
                "label": approach_name,
                "participants_with_feedback": set(),
                "total_like_events": 0,
                "total_neutral_events": 0,
                "_likes_per_participant": defaultdict(int),
            },
        )
        if action is None:
            continue
        if action == "like":
            bucket["total_like_events"] += int(cnt)
            bucket["_likes_per_participant"][participation_id] += int(cnt)
            bucket["participants_with_feedback"].add(participation_id)
        elif action == "neutral":
            bucket["total_neutral_events"] += int(cnt)
            bucket["participants_with_feedback"].add(participation_id)
    for key, bucket in grouped.items():
        likes = list(bucket["_likes_per_participant"].values())
        dynamics[key] = {
            "label": bucket["label"],
            "participants_with_feedback": len(bucket["participants_with_feedback"]),
            "total_like_events": bucket["total_like_events"],
            "total_neutral_events": bucket["total_neutral_events"],
            "mean_like_events_per_participant": _round(_mean(likes), 3),
        }
    return dynamics


# Questionnaire monitor


def _infer_field_kind(values: list) -> str:
    """Best-effort field classification: likert, numeric, categorical, text."""
    if not values:
        return "empty"
    floats: list[float] = []
    for v in values:
        try:
            floats.append(float(v))
        except (TypeError, ValueError):
            floats = []
            break
    if floats:
        if all(1 <= x <= 7 and float(x).is_integer() for x in floats):
            return "likert"
        return "numeric"
    unique = {str(v).strip() for v in values}
    if len(unique) <= 12 and all(len(s) <= 64 for s in unique):
        return "categorical"
    return "text"


def _summarize_field(values: list) -> dict:
    """Build a kind-aware summary for one questionnaire field."""
    kind = _infer_field_kind(values)
    if kind == "likert" or kind == "numeric":
        floats = [float(v) for v in values]
        counts: Counter = Counter()
        for v in values:
            counts[str(v)] += 1
        return {
            "kind": kind,
            "n": len(floats),
            "mean": _round(sum(floats) / len(floats), 3) if floats else None,
            "min": min(floats) if floats else None,
            "max": max(floats) if floats else None,
            "counts": dict(counts),
        }
    if kind == "categorical":
        counts = Counter(str(v).strip() for v in values)
        return {"kind": kind, "n": sum(counts.values()), "counts": dict(counts)}
    samples = [str(v).strip() for v in values if str(v).strip()]
    return {
        "kind": "text",
        "n": len(samples),
        "samples": samples[:10],
    }


def _questionnaire_monitor(user_study_id: int, config_models: list[dict] | None = None,
                           ranks: dict | None = None) -> dict:
    """Every questionnaire's answers, summarised per field.

    The after-block questionnaire is grouped by the APPROACH it was about (its id: s, t, c), never by the block's
    position: the order is random per participant, so "the first block" mixes the approaches (2026-11-28). The final
    page is one group; its rankings, answered under each participant's own neutral letters (A, B, C are random per
    participant), are summarised per approach from the ranks the app mapped back (``ranks``, from
    ``activity.rank_summary``); the per-letter fields are left out because a letter means a different approach for
    each participant.
    """
    rows = (
        db.session.query(SaeQuestionnaireResponse, SaeApproachRun.approach_id)
        .join(SaeStudyRun, SaeQuestionnaireResponse.study_run_id == SaeStudyRun.id)
        .outerjoin(SaeApproachRun, SaeQuestionnaireResponse.approach_run_id == SaeApproachRun.id)
        .filter(SaeStudyRun.user_study_id == user_study_id, _counted(user_study_id))
        .order_by(SaeQuestionnaireResponse.id)
        .all()
    )
    names = {str(m.get("id")): m.get("name") for m in (config_models or [])}
    order = {str(m.get("id")): i for i, m in enumerate(config_models or [])}
    rank_fields = set((ranks or {}).keys())
    groups: dict[tuple, dict] = {}
    for row, approach_id in rows:
        answers = row.answers or {}
        if not isinstance(answers, dict):
            continue
        file_label = row.questionnaire_file or f"{row.response_type or 'unknown'} (no file)"
        key = (file_label, str(approach_id) if approach_id is not None else None)
        group = groups.setdefault(key, {
            "questionnaire_file": row.questionnaire_file,
            "response_type": row.response_type,
            "approach_id": key[1],
            "approach_name": names.get(key[1]) or row.approach_name if key[1] is not None else None,
            "approach_index": None,  # the position differs per participant: not a property of the group
            "responses": 0,
            "attention_passed": 0,
            "attention_total": 0,
            "_fields": defaultdict(list),
        })
        group["responses"] += 1
        if row.attention_check_passed is not None:
            group["attention_total"] += 1
            group["attention_passed"] += int(bool(row.attention_check_passed))
        for field, value in answers.items():
            if value is None or value == "":
                continue
            if any(field.startswith(crit + "_") for crit in rank_fields):
                continue  # a ranking under the participant's own letter: summarised per approach below
            group["_fields"][field].append(value)

    def _sort_key(item: tuple) -> tuple:
        (file_label, approach_id), _ = item
        if approach_id is None:
            return (1, 0, file_label)
        return (0, order.get(approach_id, 99), file_label)

    monitor: dict[str, dict] = {}
    for (file_label, approach_id), group in sorted(groups.items(), key=_sort_key):
        fields = group.pop("_fields")
        summary = {name: _summarize_field(values) for name, values in fields.items()}
        if approach_id is None:
            display_key = f"{file_label} · Final"
            for crit, per in sorted((ranks or {}).items()):
                for aid in sorted(per, key=lambda a: order.get(a, 99)):
                    r = per[aid]
                    summary[f"{crit} → {aid} ({names.get(aid) or aid})"] = {
                        "kind": "rank", "n": r["n"], "mean": r["mean_rank"], "ranked_first": r["ranked_first"],
                    }
        else:
            display_key = f"{file_label} · {group['approach_name'] or approach_id}"
        group["fields"] = summary
        monitor[display_key] = group
    return monitor


# Main entry


def build_results_payload(guid):
    user_study = UserStudy.query.filter(UserStudy.guid == guid).first()
    if not user_study:
        return {"error": "Study not found"}, 404

    study_config = normalize_study_config(load_user_study_config_by_guid(guid))
    config_models = list(study_config.get("models", []))
    # test and withdrawn participations are never counted (service/study_monitor.py)
    flagged = set(excluded_ids(user_study.id))
    completed_participations = [
        p for p in Participation.query.filter(
            (Participation.time_finished.isnot(None)) & (Participation.user_study_id == user_study.id)
        ).all() if p.id not in flagged
    ]
    all_participations = [
        p for p in Participation.query.filter(Participation.user_study_id == user_study.id).all()
        if p.id not in flagged
    ]

    from . import activity

    num_iterations = int(study_config.get("num_iterations") or 3)
    # what the participants did in each approach, from the event log (results/activity.py; 2026-11-28)
    conditions = activity.per_condition(user_study.id, config_models, sorted(flagged), num_iterations)
    concepts = activity.concept_tables(user_study.id, sorted(flagged))
    ranks = activity.rank_summary(user_study.id, sorted(flagged))
    approach_overview = _approach_overview(user_study.id, config_models)
    selection_dynamics = _selection_dynamics(user_study.id, config_models)
    rank_distribution = _selected_rank_distribution(user_study.id, config_models)
    slider_movement = _slider_movement_by_position(user_study.id, config_models)
    # the slider chart counts what the server applied (the feature-adjustment events), like the cards: the typed
    # rows exist only when the page sends its control state
    for approach_id, table in concepts.items():
        if table["kind"] == "slider-moves":
            slider_movement.setdefault(approach_id, {"label": approach_id, "clusters": []})["clusters"] = [
                {"cluster_label": r["label"], "mean_abs_delta": r["mean_abs_change"], "n": r["n"]}
                for r in table["rows"]
            ]
    text_mappings = _text_prompt_cluster_mappings(user_study.id)
    modality_breakdown = _approach_modality_breakdown(user_study.id, config_models, conditions)
    questionnaire_monitor = _questionnaire_monitor(user_study.id, config_models, ranks)
    from ..service.assignment import DEFAULT_DROPOUT_TIMEOUT
    from ..service.channel import extra_of

    now = datetime.datetime.utcnow()
    models_by_index = list(config_models)

    modality_rows = (
        db.session.query(SaeSteeringEvent.modality, func.count(SaeSteeringEvent.id))
        .join(SaeStudyRun, SaeSteeringEvent.study_run_id == SaeStudyRun.id)
        .filter(
            SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id),
            SaeSteeringEvent.modality.isnot(None),
        )
        .group_by(SaeSteeringEvent.modality)
        .all()
    )
    modality_counter = Counter()
    for modality, cnt in modality_rows:
        modality_counter[modality] = int(cnt or 0)

    total_resets = (
        db.session.query(func.count(SaeResetAction.id))
        .join(SaeStudyRun, SaeResetAction.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id))
        .scalar()
    ) or 0
    total_text_queries = (
        db.session.query(func.count(SaeTextSteeringQuery.id))
        .join(SaeStudyRun, SaeTextSteeringQuery.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id))
        .scalar()
    ) or 0
    total_example_events = (
        db.session.query(func.count(SaeExampleSteering.id))
        .join(SaeStudyRun, SaeExampleSteering.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id))
        .scalar()
    ) or 0
    total_recommendation_impressions = (
        db.session.query(func.count(SaeRecommendationItem.id))
        .join(
            SaeRecommendationSet,
            SaeRecommendationItem.recommendation_set_id == SaeRecommendationSet.id,
        )
        .join(SaeStudyRun, SaeRecommendationSet.study_run_id == SaeStudyRun.id)
        .filter(SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id))
        .scalar()
    ) or 0
    searched_then_adjusted = (
        db.session.query(func.count(SaeFeatureAdjustment.id))
        .join(SaeStudyRun, SaeFeatureAdjustment.study_run_id == SaeStudyRun.id)
        .filter(
            SaeStudyRun.user_study_id == user_study.id, _counted(user_study.id),
            SaeFeatureAdjustment.applied_via == "search",
        )
        .scalar()
    ) or 0

    participants_table = []
    for participant in all_participations:
        study_run = SaeStudyRun.query.filter(SaeStudyRun.participation_id == participant.id).first()
        duration_sec = None
        if participant.time_joined and participant.time_finished:
            duration_sec = int(
                (participant.time_finished - participant.time_joined).total_seconds()
            )
        questionnaire_count = (
            db.session.query(func.count(SaeQuestionnaireResponse.id))
            .filter(SaeQuestionnaireResponse.study_run_id == study_run.id)
            .scalar()
            if study_run
            else 0
        ) or 0
        # Aggregate attention-check pass/total across every questionnaire this
        # participant submitted that *declared* a spec. Submissions whose
        # questionnaire file ships no spec contribute neither to the pass
        # count nor to the total (``attention_check_passed`` is NULL for
        # those rows).
        attn_passed = 0
        attn_total = 0
        if study_run:
            attn_rows = (
                db.session.query(SaeQuestionnaireResponse.attention_check_passed)
                .filter(SaeQuestionnaireResponse.study_run_id == study_run.id)
                .filter(SaeQuestionnaireResponse.attention_check_passed.isnot(None))
                .all()
            )
            attn_total = len(attn_rows)
            attn_passed = sum(1 for (passed,) in attn_rows if passed)
        # the order the participant met the approaches: the assignment (as the study monitor reads it). The study
        # run's effective_order is NOT used: it is written before the order is known and always says 0, 1, 2
        # (reported 2026-11-28; the export keeps it as it is).
        extra = extra_of(participant)
        raw_order = extra.get("approach_order")
        labels = extra.get("approach_labels") or []
        order_rows = []
        if isinstance(raw_order, list):
            for pos, idx in enumerate(raw_order):
                try:
                    model = models_by_index[int(idx)]
                except (TypeError, ValueError, IndexError):
                    continue
                order_rows.append({
                    "position": pos + 1,
                    "approach_id": str(model.get("id")),
                    "name": model.get("name"),
                    "label": labels[int(idx)] if int(idx) < len(labels) else None,
                })
        if participant.time_finished:
            status = "completed"
        elif participant.time_joined and now - participant.time_joined > DEFAULT_DROPOUT_TIMEOUT:
            status = "abandoned"
        else:
            status = "in_progress"
        participants_table.append(
            {
                "participation_id": participant.id,
                "uuid": participant.uuid,
                "email": participant.participant_email,
                "language": participant.language,
                "status": status,
                "time_joined": (
                    participant.time_joined.isoformat() if participant.time_joined else None
                ),
                "time_finished": (
                    participant.time_finished.isoformat() if participant.time_finished else None
                ),
                "duration_sec": duration_sec,
                "prolific": build_prolific_block(participant.extra_data, study_config),
                "effective_order": [r["name"] for r in order_rows],
                "approach_order": order_rows,
                "questionnaire_responses": int(questionnaire_count),
                "attention_checks": {
                    "passed": attn_passed,
                    "total": attn_total,
                },
            }
        )

    return {
        "study_guid": guid,
        "sample": {
            "participants_total": len(all_participations),
            "participants_completed": len(completed_participations),
            "participants_in_progress": (len(all_participations) - len(completed_participations)),
            "participants_not_finished": (len(all_participations) - len(completed_participations)),
        },
        "approaches": {
            "labels": {
                str(i): model.get("name", approach_label(i))
                for i, model in enumerate(config_models)
            },
            "overview": approach_overview,
            "selection_dynamics": selection_dynamics,
            "rank_distribution": rank_distribution,
            "modality_breakdown": modality_breakdown,
            # per approach, from the event log (results/activity.py; 2026-11-28)
            "conditions": conditions,
            "concepts": concepts,
            "ranks": ranks,
        },
        "modalities": {
            "modality_usage": dict(modality_counter),
            "slider_movement": slider_movement,
            "text_prompt_mappings": text_mappings,
        },
        "structured_events": {
            "reset_count": int(total_resets),
            "text_queries_count": int(total_text_queries),
            "example_event_count": int(total_example_events),
            "recommendation_impressions": int(total_recommendation_impressions),
            "searched_then_adjusted_count": int(searched_then_adjusted),
        },
        "questionnaires": questionnaire_monitor,
        "participants_table": participants_table,
        "prolific": build_prolific_block(None, study_config),
    }, 200
