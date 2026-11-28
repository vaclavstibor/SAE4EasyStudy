"""Steering action endpoints."""

import logging

from flask import jsonify, request, session

from server.platform.eventlog import EventValidationError
from server.platform.shared.common import load_user_study_config

from ...approach_state import set_approach_movie_set
from ...constants import (
    latent_beta,
    DEFAULT_STEERING_MODE,
    DEFAULT_TEXT_COMPOSITION_MODE,
    DEFAULT_TOPK_SAE_MODEL_ID,
    SUPPORTED_TEXT_COMPOSITION_MODES,
    TEXT_STEERING_MAX_QUERY_CHARS,
    is_latent_strategy,
)
from ...modalities.registry import get_modality_strategy
from ...plugin import bp
from ...recommendation.semantic_registry import load_semantic_clusters
from ...service import audit
from ...service.audit import AuditContractError
from ...service.engine import update_elsa_seed_with_likes
from ...service.iteration_controller import apply_feature_adjustment_iteration
from ...study_config import (
    get_active_model_config,
    get_active_sae_model_id,
    get_audit_approach_indices,
    get_reranking_settings,
    normalize_study_config,
    selection_signal_weight_of,
    selections_feed_recommendations,
    slider_pool_of,
)


LOG = logging.getLogger(__name__)


def _audit_error_response(name, exc):
    """Answer a failed audit write loudly: a log entry and a 4xx/5xx, never a fake "ok"."""
    if isinstance(exc, (AuditContractError, EventValidationError)):
        LOG.warning("[%s] rejected: %s", name, exc)
        return jsonify({"status": "error", "message": str(exc)}), 400
    LOG.exception("[%s] audit write failed", name)
    return jsonify({"status": "error", "message": "audit write failed"}), 500


@bp.route("/adjust-features", methods=["POST"])
def adjust_features():
    try:
        data = request.get_json(force=True) or {}
        return jsonify(apply_feature_adjustment_iteration(data))
    except Exception as exc:
        LOG.exception("adjust_features failed")
        return jsonify(
            {
                "status": "error",
                "message": str(exc),
                "recommendations": [],
                "recommendations_a": [],
                "recommendations_b": [],
            }
        ), 200


def _compose_text_adjustments(mode: str, previous: dict, current: dict) -> dict:
    mode = (mode or DEFAULT_TEXT_COMPOSITION_MODE).strip().lower()
    if mode not in SUPPORTED_TEXT_COMPOSITION_MODES:
        mode = DEFAULT_TEXT_COMPOSITION_MODE
    if not previous or mode == "replace":
        return dict(current or {})
    if mode == "intersect":
        keys = set(previous.keys()) & set((current or {}).keys())
        return {key: float(current[key]) for key in keys}
    merged = {key: float(value) for key, value in (previous or {}).items()}
    for key, value in (current or {}).items():
        merged[key] = round(max(-0.95, min(0.95, float(merged.get(key, 0.0)) + float(value))), 2)
    return merged


def _text_steering_scope() -> str:
    """Build the (study_guid, phase) scope key for ``last_text_steering``.

    ``last_text_steering`` lives in the Flask session, which is a single
    long-lived browser cookie shared across studies. Without a scope,
    a participant who finished study A and then joined study B would
    see A's most recent prompt re-displayed in B's UI, and the same
    leak would happen across phases within one multi-approach study.
    Both situations are violations of the per-phase audit contract.

    The scope is "<guid>:<phase>". Reads/writes both go through this
    helper so the rule is enforced in exactly one place.
    """
    guid = str(session.get("user_study_guid") or session.get("user_study_id") or "")
    phase = int(session.get("current_phase", 0) or 0)
    return f"{guid}:{phase}"


def _read_scoped_text_steering() -> dict:
    """Return the stored ``last_text_steering`` payload **only if** its
    scope matches the current (guid, phase). Otherwise return ``{}``.
    """
    raw = session.get("last_text_steering") or {}
    if not isinstance(raw, dict):
        return {}
    return raw if raw.get("scope") == _text_steering_scope() else {}


@bp.route("/parse-text-steering", methods=["POST"])
def parse_text_steering():
    data = request.get_json(force=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify(
            {"status": "error", "message": "Missing query", "features": [], "adjustments": {}}
        ), 200
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    text_cfg = conf.get("text_steering") if isinstance(conf.get("text_steering"), dict) else {}
    max_chars = int(text_cfg.get("max_query_chars") or TEXT_STEERING_MAX_QUERY_CHARS)
    if len(query) > max_chars:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Text query too long (max {max_chars} characters).",
                    "features": [],
                    "adjustments": {},
                    "max_chars": max_chars,
                }
            ),
            400,
        )

    active_model = get_active_model_config(conf)
    resolved = get_modality_strategy("text").apply(data, conf=conf, active_model=active_model)

    composition_mode = (
        active_model.get("text_composition_mode")
        or text_cfg.get("composition_mode")
        or DEFAULT_TEXT_COMPOSITION_MODE
    )
    composition_mode = str(composition_mode).strip().lower()
    if composition_mode not in SUPPORTED_TEXT_COMPOSITION_MODES:
        composition_mode = DEFAULT_TEXT_COMPOSITION_MODE
    # A-19: True when the text was applied by "Get Recommendations" instead of
    # an explicit "Apply Text Preferences" click.
    implicit = data.get("implicit") is True
    trigger = str(data.get("trigger") or ("get-recommendations" if implicit else "button")).strip().lower()
    if trigger not in TEXT_REQUEST_TRIGGERS:
        trigger = "button"
    previous = _read_scoped_text_steering().get("adjustments") or {}
    composed_adjustments = _compose_text_adjustments(
        composition_mode, previous, resolved.adjustments
    )
    meta = resolved.metadata or {}
    matched = int(meta.get("matched", len(resolved.adjustments or {})))

    participation_id = session.get("participation_id")
    if participation_id:
        # Side-by-side studies share one text input across both columns;
        # the same prompt feeds both recommenders, so the audit row is
        # written for each approach run. Helper centralises the rule.
        for ai in get_audit_approach_indices(conf, session.get("current_phase", 0)):
            audit.record_text_steering(
                query,
                resolved,
                participation_id=participation_id,
                approach_index=int(ai),
                active_model=active_model,
                iteration=session.get("iteration", 1),
                composition_mode=composition_mode,
                implicit=implicit,
                trigger=trigger,
                changed=matched > 0,
            )
    if matched > 0:
        # A request that found nothing changes nothing: the request in force stays (app session 2026-11-19).
        session["last_text_steering"] = {
            "scope": _text_steering_scope(),
            "query": query,
            "adjustments": composed_adjustments,
        }
    response = {
        "status": "ok",
        "query": query,
        "features": resolved.features,
        "adjustments": composed_adjustments,
        "raw_adjustments": resolved.adjustments,
        "composition_mode": composition_mode,
        "matched": matched,
        "segments": meta.get("segments", []),
        # Design A: the vector acts, the sliders only show where it moved the concepts.
        "display_only": bool(meta.get("display_only", False)),
        "display_adjustments": meta.get("display_adjustments", {}),
        # Text bridge: the concepts the sentence moved, read-only (the sliders are not touched).
        "text_bridge_shown": meta.get("text_bridge_shown"),
    }
    if matched == 0:
        # NFR-12: ambiguous input degrades gracefully; UI shows a hint, audit row is written.
        response["status"] = "no-match"
        response["adjustments"] = previous
        response["message"] = (
            "Nothing found for \u201c%s\u201d, so nothing changed. Name what you want more or less of, "
            "for example: less violence, more romance." % query
        )
    return jsonify(response)


TEXT_REQUEST_TRIGGERS = ("button", "enter", "undo", "get-recommendations")


@bp.route("/clear-text-steering", methods=["POST"])
def clear_text_steering():
    """Remove the text request in force (its x, or an undo back to no request). Logged as a global-reset
    with scope 'text-request' (the existing event type); the movie selections stay."""
    try:
        data = request.get_json(force=True) or {}
        trigger = str(data.get("trigger") or "remove").strip().lower()
        if trigger not in ("remove", "undo"):
            trigger = "remove"
        conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
        active_model = get_active_model_config(conf)
        participation_id = session.get("participation_id")
        if participation_id:
            for ai in get_audit_approach_indices(conf, session.get("current_phase", 0)):
                audit.record_global_reset(
                    participation_id=participation_id,
                    approach_index=int(ai),
                    iteration=int(session.get("iteration", 1)),
                    trigger=trigger,
                    scope="text-request",
                    active_model=active_model,
                )
        session["last_text_steering"] = {}
        return jsonify({"status": "ok", "trigger": trigger})
    except Exception as exc:
        return _audit_error_response("clear-text-steering", exc)


@bp.route("/steering-suggestions", methods=["POST"])
def steering_suggestions():
    """Personalised steering suggestions for the text box (latent backend:
    latent-share, latent-additive, latent-centroid and latent-encoder).

    Built from the participant's current profile (elicitation + likes): concepts
    to explore (EASE over SAE concepts) and dominant concepts to trim, each kept
    only if it visibly changes the top-N, previewed with the strategy's own
    operator. See docs/equations.md §11.4 and §12."""
    try:
        conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
        if not is_latent_strategy(conf.get("reranking_strategy")):
            return jsonify({"status": "disabled", "suggestions": []})
        seed = session.get("elsa_seed")
        if not seed:
            return jsonify({"status": "no-profile", "suggestions": []})
        from ...recommendation.latent_runtime import get_latent_runtime
        from ...recommendation.sae_recommender import get_sae_recommender

        data = request.get_json(silent=True) or {}
        active_model = get_active_model_config(conf)
        model_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
        strategy, params = get_reranking_settings(conf, active_model)
        runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id)
        exclude = [int(m) for m in session.get("elicitation_selected_movies", [])]
        exclude += [int(m) for m in data.get("liked_movies", []) if m is not None]
        # latent-share keeps its original call; the other operators preview with their own edit.
        operator = {} if strategy == "latent-share" else {"operator": strategy, "beta": latent_beta(strategy, params)}
        rows = runtime.suggest(
            seed, params["latent_share_alpha_max"], exclude_movie_ids=exclude, **operator
        )
        participation_id = session.get("participation_id")
        if participation_id:
            audit.record_event(
                "ui-event",
                participation_id=participation_id,
                approach_index=int(session.get("current_phase", 0)),
                iteration=session.get("iteration", 1),
                modality="text",
                source="steering-suggestions",
                raw_payload={
                    "action": "suggestions-shown",
                    "suggestions": [
                        {key: row[key] for key in ("kind", "cluster_id", "text")} for row in rows
                    ],
                },
            )
        return jsonify({"status": "ok", "suggestions": rows})
    except Exception as exc:
        LOG.exception("[steering-suggestions] failed")
        return jsonify({"status": "error", "message": str(exc), "suggestions": []}), 200


@bp.route("/apply-example-steering", methods=["POST"])
def apply_example_steering():
    data = request.get_json(force=True) or {}
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    active_model = get_active_model_config(conf)
    derived = get_modality_strategy("examples").apply(data, conf=conf, active_model=active_model)
    participation_id = session.get("participation_id")
    if participation_id:
        movies = [{"movie_id": mid} for mid in derived.metadata.get("example_movie_ids", [])]
        for ai in get_audit_approach_indices(conf, session.get("current_phase", 0)):
            audit.record_example_steering(
                participation_id=participation_id,
                approach_index=int(ai),
                iteration=session.get("iteration", 1),
                active_model=active_model,
                movies=movies,
                example_strength=derived.metadata.get("example_strength"),
                example_top_k=derived.metadata.get("example_top_k"),
            )
    session["last_example_steering"] = {
        "example_movie_ids": derived.metadata.get("example_movie_ids", []),
        "adjustments": derived.adjustments,
    }
    return jsonify(
        {
            "status": "ok",
            "features": derived.features,
            "adjustments": derived.adjustments,
            "matched_movie_count": derived.metadata.get("matched_movie_count", 0),
        }
    )


def _on_screen_movies(conf) -> list:
    """The list the participant sees in this block (the last one shown)."""
    from ...approach_state import get_approach_id_map
    from ...service.participation import get_effective_models

    sequential = conf.get("comparison_mode") == "sequential" and len(get_effective_models(conf)) >= 2
    key = str(int(session.get("current_phase", 0) or 0)) if sequential else "0"
    return [int(m) for m in (get_approach_id_map("last_shown_movies_per_phase").get(key) or [])]


@bp.route("/example-mark", methods=["POST"])
def example_mark():
    """Condition C: one "more like this" / "less like this" mark (or its removal) on a movie of the list on screen.
    Logged as example-mark; answers the read-only bars of what would act (the block's committed requests plus this
    request's marks). Nothing acts before Get Recommendations, which sends the marks (example-steering-applied)."""
    from ...modalities.examples import compute_example_step, shown_bars
    from ...recommendation.example_step import clean_marks
    from ...service import example_marks

    try:
        data = request.get_json(force=True) or {}
        conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
        active_model = get_active_model_config(conf)
        if active_model.get("steering_mode") != "examples":
            raise AuditContractError("marks belong to the click condition only")
        on_screen = _on_screen_movies(conf)
        try:
            movie_id, direction = int(data.get("movie_id")), int(data.get("direction"))
            previous = int(data.get("previous") or 0)
        except (TypeError, ValueError):
            raise AuditContractError("a mark needs a movie id and a direction")
        if direction not in (1, -1, 0) or previous not in (1, -1, 0):
            raise AuditContractError("a mark's direction is +1, -1 or 0")
        if movie_id not in on_screen:
            raise AuditContractError("this movie is not in the list on screen")
        trigger = str(data.get("trigger") or "click").strip().lower()
        if trigger not in ("click", "undo"):
            trigger = "click"
        marks = clean_marks(data.get("marks"), allowed=on_screen)
        if {m["movie_id"]: m["direction"] for m in marks}.get(movie_id, 0) != direction:
            raise AuditContractError("the marks sent do not contain this change")
        shown, norm, message = [], None, None
        try:
            preview = compute_example_step(example_marks.rounds() + [marks], conf=conf, active_model=active_model)
            shown, norm = preview.get("shown") or [], float(preview.get("step_norm", 0.0))
        except Exception as exc:  # the mark is logged anyway; the bars say why they are missing
            LOG.exception("[example-mark] preview failed")
            message = "The bars could not be computed: %s" % exc
        participation_id = session.get("participation_id")
        if participation_id:
            rank = data.get("rank")
            audit.record_example_mark(
                participation_id=participation_id,
                approach_index=int(session.get("current_phase", 0)),
                iteration=int(session.get("iteration", 1)),
                movie_id=movie_id,
                direction=direction,
                previous=previous,
                trigger=trigger,
                rank=float(rank) if isinstance(rank, (int, float)) and not isinstance(rank, bool) else None,
                list_id=str(data["list_id"]) if data.get("list_id") else None,
                marks_in_round=len(marks),
                shown=shown,
                pending_step_norm=norm,
            )
        answer = {"status": "ok", "marks": marks, "shown": shown_bars(shown), "pending_step_norm": norm}
        if message:
            answer["message"] = message
        return jsonify(answer)
    except Exception as exc:
        return _audit_error_response("example-mark", exc)


@bp.route("/search-features", methods=["GET"])
def search_features():
    query = request.args.get("q", "").strip().lower()
    if len(query) < 2:
        return jsonify([])
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    active_sae_id = get_active_sae_model_id(conf)
    try:
        semantic_clusters = load_semantic_clusters(active_sae_id)
    except Exception as exc:
        print(f"[search-features] Error: {exc}")
        return jsonify([])

    current_feature_ids = {feature["id"] for feature in session.get("current_features", [])}
    slider_pool = slider_pool_of(conf, get_active_model_config(conf))
    results = []
    for cluster in semantic_clusters["clusters"]:
        if slider_pool is not None and cluster["cluster_id"] not in slider_pool:
            continue
        label = cluster["label"]
        if query in label.lower():
            label_lower = label.lower()
            if label_lower == query:
                match_rank = 0
            elif label_lower.startswith(query):
                match_rank = 1
            elif f" {query}" in label_lower:
                match_rank = 2
            else:
                match_rank = 3
            results.append(
                {
                    "id": cluster["cluster_id"],
                    "label": label,
                    "description": cluster.get("description", ""),
                    "member_ids": cluster["neuron_ids"],
                    "movie_count": cluster.get("support", len(cluster["neuron_ids"])),
                    "already_shown": cluster["cluster_id"] in current_feature_ids,
                    "match_rank": match_rank,
                }
            )
    results.sort(
        key=lambda row: (
            row["already_shown"],
            row["match_rank"],
            -row["movie_count"],
            len(row["label"]),
        )
    )
    participation_id = session.get("participation_id")
    if participation_id:
        active_model = get_active_model_config(conf)
        audit.record_feature_search(
            query,
            results[:20],
            participation_id=participation_id,
            approach_index=int(session.get("current_phase", 0)),
            iteration=session.get("iteration", 1),
            active_model=active_model,
        )
    return jsonify(results[:20])


@bp.route("/approve-preferences", methods=["POST"])
def approve_preferences():
    data = request.get_json(force=True) or {}
    session["iteration_preferences_approved"] = True
    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    active_model = get_active_model_config(conf)
    is_final_confirmation = bool(session.get("iteration_locked_final", False))
    # The block's selection as confirmed now (the page sends every movie selected in the block): the block's summary
    # (approach-complete: final_liked_count, final_liked_movie_ids) reports the LAST confirmation, the final list's
    # included. Before 2026-11-28 only Get Recommendations stored it, so the final list's selections were missing.
    from ...service.participation import get_effective_models

    confirmed = set()
    for movie in data.get("liked_movies", []) or []:
        try:
            confirmed.add(int(movie))
        except (TypeError, ValueError):
            continue
    sequential = conf.get("comparison_mode") == "sequential" and len(get_effective_models(conf)) >= 2
    set_approach_movie_set(
        "persistent_liked_by_phase", int(session.get("current_phase", 0) or 0) if sequential else 0, confirmed
    )
    participation_id = session.get("participation_id")
    if participation_id:
        audit.record_event(
            "preferences-approved",
            participation_id=participation_id,
            approach_index=int(session.get("current_phase", 0)),
            iteration=session.get("iteration", 1),
            steering_mode=active_model.get("steering_mode", DEFAULT_STEERING_MODE),
            modality="approval",
            raw_payload={
                "liked_movies": data.get("liked_movies", []),
                "is_final_confirmation": is_final_confirmation,
            },
        )
    return jsonify({"status": "ok", "approved": True})


@bp.route("/log-movie-feedback", methods=["POST"])
def log_movie_feedback():
    try:
        data = request.get_json(force=True)
        participation_id = session.get("participation_id")
        if participation_id:
            audit.record_movie_feedback(
                data,
                participation_id=participation_id,
                approach_index=int(session.get("current_phase", 0)),
                iteration=int(session.get("iteration", 1)),
            )
        return jsonify({"status": "ok"})
    except Exception as exc:
        return _audit_error_response("log_movie_feedback", exc)


@bp.route("/log-ui-event", methods=["POST"])
def log_ui_event():
    try:
        data = request.get_json(force=True) or {}
        participation_id = session.get("participation_id")
        if not participation_id:
            return jsonify({"status": "skip"}), 200
        event_type = data.pop("event_type", "ui-event")
        allowed = {"ui-event", "slider-adjusted", "slider-restored-from-history"}
        if event_type not in allowed:
            raise AuditContractError(f"Unsupported UI audit event: {event_type}")
        audit.record_event(
            event_type,
            participation_id=participation_id,
            approach_index=int(session.get("current_phase", 0)),
            iteration=session.get("iteration", 1),
            modality="ui",
            source=data.get("source"),
            search_query=data.get("found_via_query"),
            raw_payload=data,
        )
        return jsonify({"status": "ok"})
    except Exception as exc:
        return _audit_error_response("log_ui_event", exc)


@bp.route("/reset", methods=["POST"])
def reset_steering():
    """Dedicated reset endpoint (FR-12).

    Clears the in-session adjustment state AND the in-session liked-movie state
    (the latter so the ELSA seed reverts to the original preference-elicitation
    profile and the UI heart selection is wiped). Writes one SaeResetAction row
    plus one SaeSteeringEvent envelope so the audit timeline records the reset.
    The preference-elicitation pool itself (``elicitation_selected_movies``) is
    never touched.
    """
    try:
        data = request.get_json(force=True) or {}
        scope = str(data.get("scope") or "all-features")
        trigger = str(data.get("trigger") or "manual-ui-reset")
        conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
        active_model = get_active_model_config(conf)
        participation_id = session.get("participation_id")
        if participation_id:
            for ai in get_audit_approach_indices(conf, session.get("current_phase", 0)):
                audit.record_global_reset(
                    participation_id=participation_id,
                    approach_index=int(ai),
                    iteration=int(session.get("iteration", 1)),
                    trigger=trigger,
                    scope=scope,
                    active_model=active_model,
                )
        session["cumulative_adjustments"] = {}
        session["feature_adjustments"] = {}
        session["user_touched_features"] = []
        session["excluded_movies_from_text"] = []
        session["last_text_steering"] = {}
        session["last_example_steering"] = {}
        from ...service import example_marks

        example_marks.clear()  # condition C: the block's marks are steering too
        session["boosted_liked_ids"] = []
        current_phase = int(session.get("current_phase", 0))
        set_approach_movie_set("persistent_liked_by_phase", current_phase, set())
        if selections_feed_recommendations(conf, active_model):
            # weight 0: the selections never entered the seed, so there is nothing to take back
            active_sae_id = active_model.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
            update_elsa_seed_with_likes(
                set(), active_sae_id, like_weight=selection_signal_weight_of(conf, active_model), like_cap=10
            )
        return jsonify({"status": "ok", "scope": scope})
    except Exception as exc:
        return _audit_error_response("reset", exc)


@bp.route("/autosave", methods=["POST"])
def autosave():
    try:
        data = request.get_json(force=True) or {}
        participation_id = session.get("participation_id")
        if not participation_id:
            return jsonify({"status": "skip", "reason": "no participation"}), 200
        audit.record_autosave_snapshot(
            data,
            participation_id=participation_id,
            iteration=int(session.get("iteration", 1)),
        )
        return jsonify({"status": "ok"})
    except Exception as exc:
        return _audit_error_response("autosave", exc)
