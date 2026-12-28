"""Recommendation iteration orchestration for steering requests."""

from __future__ import annotations

from flask import session

from server.platform.shared.common import load_user_study_config
from server.plugins.utils.data_loading import load_ml_dataset

from ..approach_state import (
    get_approach_id_map,
    get_approach_movie_set,
    remember_shown_movies,
    set_approach_movie_set,
)
from ..constants import (
    DEFAULT_STEERING_MODE,
    DEFAULT_TOPK_SAE_MODEL_ID,
    SLIDER_AMPLIFICATION,
    TEXT_BRIDGE_KIND,
    Modalities,
    get_default_models,
)
from ..modalities.registry import get_modality_strategy
from ..modalities.sliders import compute_updated_sliders
from ..recommendation.semantic_registry import expand_feature_adjustments
from ..recommendation.unit_effect import text_acting, without_unit_effect
from ..recommendation.service import (
    generate_steered_recommendations,
    generate_steered_recommendations_for_model,
    unwrap_recommendation_payload,
)
from ..study_config import (
    get_active_model_config,
    get_audit_approach_indices,
    get_reranking_settings,
    get_study_dataset_variant,
    normalize_steering_mode,
    normalize_study_config,
    first_gated_list,
    selection_scope_of,
    selection_signal_weight_of,
    selections_feed_recommendations,
    concept_catalogue_of,
    slider_pool_of,
)
from . import audit, block_finish, example_marks, steering_state, text_requests
from .engine import update_elsa_seed_with_likes
from .participation import get_effective_models


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def preference_confirmation_error():
    return {
        "status": "error",
        "code": "selection_not_confirmed",  # the page opens the select step again on this code (Continue is there to press)
        "message": "Please confirm your movie selections before continuing.",
        "recommendations": [],
        "recommendations_a": [],
        "recommendations_b": [],
    }


def slider_pool_error(cluster_ids):
    return {
        "status": "error",
        "message": "Not offered in this study: %s." % ", ".join(cluster_ids),
        "recommendations": [],
        "recommendations_a": [],
        "recommendations_b": [],
    }


def _outside_slider_pool(raw_adjustments: dict, pool) -> list:
    """The keys of a request that would move a concept outside the study's slider pool (sorted)."""
    return sorted(
        str(key) for key, value in (raw_adjustments or {}).items()
        if abs(float(value)) > 0.001 and str(key) not in pool
    )


def _text_query_for_vector() -> str:
    """The text request of this (study, phase) that is still in force (empty after a reset)."""
    from ..routes.steering.actions import _read_scoped_text_steering

    return str(_read_scoped_text_steering().get("query") or "").strip()


def _with_text_vector(params: dict, conf: dict, model_cfg: dict, query: str, clauses=None) -> dict:
    """Design A (docs/equations.md §16): ``params`` plus the request's vector, recomputed from the
    stored query (the vector is a function of the text, so no state beyond the query is kept) when
    the approach uses ``text-centroid`` as a vector and the text modality is on. Text bridge: ``clauses`` (the block's
    active clauses with their counts, service/text_requests.py) are bridged one by one, their steps added; ``query``
    is then only their readable form."""
    if not query:
        return params
    from ..modalities.text_grounded import text_centroid_acts_as_vector

    if not text_centroid_acts_as_vector(conf, model_cfg):
        return params
    from ..constants import (
        DEFAULT_TEXT_BRIDGE,
        DEFAULT_TEXT_CENTROID,
        TEXT_BRIDGE_KIND,
        latent_beta,
        DEFAULT_TOPK_SAE_MODEL_ID as default_sae,
    )
    from ..recommendation.latent_runtime import get_latent_runtime
    from ..recommendation.sae_recommender import get_sae_recommender

    model_id = model_cfg.get("sae", default_sae)
    runtime = get_latent_runtime(get_sae_recommender(model_id=model_id), model_id, concept_catalogue_of(conf))
    if model_cfg.get("text_evidence") == TEXT_BRIDGE_KIND:
        # §17: the step has a norm of its own; rank() adds beta * text_vector, so hand it step / beta.
        beta = latent_beta(conf.get("reranking_strategy"), params)
        if not beta or beta <= 0:
            raise ValueError("text-bridge needs a step operator with beta > 0 (latent-centroid or latent-encoder)")
        bridge_cfg = model_cfg.get("text_bridge") or DEFAULT_TEXT_BRIDGE
        if params.get("step_per_action"):  # one request = one step (config key step_per_action)
            bridge_cfg = {**bridge_cfg, "step_per_action": True}
        out = runtime.text_bridge(query, bridge_cfg, beta, clauses=clauses)
        try:  # the record is extra: whatever goes wrong, the request goes on without it
            acting = text_acting(out)
        except Exception as exc:  # noqa: BLE001
            print(f"[unit_effect] text code not recorded: {type(exc).__name__}: {exc}")
            acting = None
        return {**params, "text_vector": [float(x) / beta for x in out["step"]], "text_acting": acting}
    out = runtime.text_centroid(query, model_cfg.get("text_centroid") or DEFAULT_TEXT_CENTROID)
    return {**params, "text_vector": [float(x) for x in out["vector"]]}


def _example_vector(out: dict):
    """Condition C: the accumulated step handed to rank() as step / beta (rank adds beta * vector), or None when
    nothing is marked (no edit at all, exactly as without marks)."""
    step = (out or {}).get("step")
    if step is None:
        return None
    values = [float(x) for x in step]
    if not any(abs(x) > 0 for x in values):
        return None
    beta = float(out.get("beta") or 0)
    if beta <= 0:
        raise ValueError("the click condition needs a step operator with beta > 0 (latent-centroid or latent-encoder)")
    return [x / beta for x in values]


def _example_vector_at(rounds, conf: dict, model_cfg: dict):
    """Condition C: the vector of the marks acting at the previous list (``steering_state``'s rounds of
    [movie id, direction] pairs), recomputed from them; None when no mark was acting (also after a reset)."""
    rounds = [[{"movie_id": int(m), "direction": int(d)} for m, d in r] for r in rounds or [] if r]
    if not rounds:
        return None
    from ..modalities.examples import compute_example_step

    return _example_vector(compute_example_step(rounds, conf=conf, active_model=model_cfg))


def _list_ids(rows) -> list:
    return [int(r.get("movie_idx")) for r in rows or [] if r.get("movie_idx") is not None]


def _replaced_share(recommendations, steering_changed, without_step, *, loader, exclusions, model_config, k,
                    suppressed_genres, reranking_strategy, reranking_params, conf) -> dict:
    """``{"replaced_share", "list_without_step"}`` for the list event (R11, study/analysis/fields.py LIST_REPLACED):
    the share of the new list's movies that are not in the list the same request gives without this round's change
    (the slider values, text request and marks acting at the previous list; the same exclusions and candidates; the
    same profile). A round without change: 0.0, and that list is the list itself."""
    shown = _list_ids(recommendations)
    if not steering_changed:
        return {"replaced_share": 0.0, "list_without_step": shown}
    payload = generate_steered_recommendations_for_model(
        loader=loader,
        selected_movies=exclusions,
        feature_adjustments=without_step["adjustments"],
        model_config=model_config,
        k=k,
        suppressed_genres=suppressed_genres,
        reranking_strategy=reranking_strategy,
        reranking_params=_with_example_vector(
            _with_text_vector(reranking_params, conf, model_config, without_step["text"],
                              **({"clauses": without_step["text_clauses"]} if without_step.get("text_clauses") else {})),
            without_step["example_vector"]
        ),
    )
    other = _list_ids(unwrap_recommendation_payload(payload)[0])
    if not shown:
        return {"replaced_share": 0.0, "list_without_step": other}
    keep = set(other)
    return {"replaced_share": round(sum(1 for m in shown if m not in keep) / len(shown), 4), "list_without_step": other}


def _with_example_vector(params: dict, vector) -> dict:
    """``params`` with condition C's vector added to the text vector (the two would add in ELSA space)."""
    if vector is None:
        return params
    text = params.get("text_vector")
    if text is not None:
        vector = [float(a) + float(b) for a, b in zip(text, vector)]
    return {**params, "text_vector": list(vector)}


def _merge_adjustments(base: dict, extra: dict) -> dict:
    merged = dict(base or {})
    for key, value in (extra or {}).items():
        skey = str(key)
        merged[skey] = round(float(merged.get(skey, 0.0)) + float(value), 4)
    return {key: value for key, value in merged.items() if abs(float(value)) > 0.001}


def _record_slider_screen(conf, *, participation_id, phase, iteration, model, final, sources, touched, cumulative,
                          cluster_map, control_state):
    """The exposure record (``sliders-shown``) of the screen that comes with the list just made: the grid the page now
    holds (the session's ``current_features`` without the sliders that act) and the sliders that act, which the page
    keeps in Previous adjustments. On the block's final list the page hides the steering panel: the record then lists
    no control. Additive: it reads the selection, and a failure never stops the request."""
    if not participation_id:
        return
    try:
        kept = audit.acting_controls(touched, cumulative, cluster_map, control_state)
        for approach_index in get_audit_approach_indices(conf, phase):
            audit.record_sliders_shown(
                session.get("current_features", []),
                participation_id=participation_id,
                approach_index=int(approach_index),
                iteration=iteration,
                active_model=model,
                screen="list",
                panel_visible=not final,
                reasons=sources,
                kept=kept,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[adjust-features] could not record the sliders shown: {exc}")


def apply_feature_adjustment_iteration(data: dict) -> dict:
    raw_adjustments = data.get("adjustments", {})
    request_interaction_mode = data.get("interaction_mode", "cumulative")
    excluded_movies_from_text = data.get("excluded_movies", [])
    client_liked = [movie for movie in data.get("liked_movies", []) if movie is not None]
    suppressed_genres = data.get("suppressed_features", data.get("suppressed_genres", []))
    search_context = data.get("search_context", {})
    control_state = data.get("control_state", [])
    session_approved = bool(session.get("iteration_preferences_approved", False))

    cluster_map = session.get("cluster_map", {})
    feature_adjustments = expand_feature_adjustments(
        raw_adjustments=raw_adjustments, cluster_map=cluster_map
    )

    conf = normalize_study_config(load_user_study_config(session.get("user_study_id")))
    if not conf:
        conf = normalize_study_config(
            {
                "enable_comparison": True,
                "models": get_default_models(),
                "interaction_mode": request_interaction_mode,
                "num_iterations": 3,
                "num_recommendations": 20,
            }
        )
    # With selection_scope "every_list" the gate trusts the server's own record (the approve-preferences call of the list
    # on screen) and never the request body: a stale tab or a hand-made post cannot skip the confirmation (the list would
    # lack its preferences-approved event). "legacy" keeps the earlier rule (the body's flag, else the session's).
    if selection_scope_of(conf) == "every_list":
        preferences_approved = session_approved
    else:
        preferences_approved = bool(data.get("preferences_approved", session_approved))
    max_iterations = conf.get("num_iterations", 3)
    enable_comparison = conf.get("enable_comparison", False)
    interaction_mode = conf.get("interaction_mode", request_interaction_mode)
    models = get_effective_models(conf)
    is_sequential_cfg = (
        conf.get("comparison_mode", "side_by_side") == "sequential" and len(models) >= 2
    )
    current_phase = session.get("current_phase", 0)
    if is_sequential_cfg:
        enable_comparison = False

    num_recommendations = max(1, int(conf.get("num_recommendations", 20)))
    active_model_cfg = get_active_model_config(conf)
    active_sae_id = active_model_cfg.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    steering_mode_for_iteration = active_model_cfg.get(
        "steering_mode", conf.get("steering_mode", DEFAULT_STEERING_MODE)
    )
    reranking_strategy, reranking_params = get_reranking_settings(conf, active_model_cfg)

    if block_finish.finished_early():  # the participant ended this block with the list on screen
        return {"status": "error", "message": block_finish.ALREADY_FINAL, "recommendations": [],
                "recommendations_a": [], "recommendations_b": []}
    # The selection on the list on screen must be confirmed before the next list is requested. With selection_scope
    # "every_list" (default) that is every list, the starting list included (it opens with the monitoring selection);
    # with "legacy" the starting list has no selection step, so its request needs no confirmation (from list 2 on it does).
    if not preferences_approved and int(session.get("iteration", 1) or 1) >= first_gated_list(conf):
        # with the list the server is on: the page opens its select step again only if that is the list it shows
        return {**preference_confirmation_error(), "iteration": int(session.get("iteration", 1) or 1)}

    # The study's slider pool: a concept outside it cannot be moved (nor a unit by its raw id). Checked before any
    # state changes, so a refused request leaves the session as it was; the audit's registry check comes too late
    # for that (the cumulative values are already stored). Hybrid is exempt: its text may set any concept.
    slider_pool = slider_pool_of(conf, active_model_cfg)
    if slider_pool is not None and normalize_steering_mode(steering_mode_for_iteration) != Modalities.HYBRID:
        outside = _outside_slider_pool(raw_adjustments, slider_pool)
        if outside:
            print(f"[adjust-features] refused: {outside} not in the slider pool")
            return slider_pool_error(outside)

    shown_map = get_approach_id_map("last_shown_movies_per_phase")
    # the list on screen when the request was made: condition C's marks may only name these movies
    on_screen = list(shown_map.get(str(int(current_phase)) if is_sequential_cfg else "0", []) or [])
    if is_sequential_cfg:
        remember_shown_movies(current_phase, shown_map.get(str(int(current_phase)), []))
    elif enable_comparison and len(models) >= 2:
        remember_shown_movies(0, shown_map.get("0", []))
        remember_shown_movies(1, shown_map.get("1", []))
    else:
        remember_shown_movies(0, shown_map.get("0", []))

    participation_id = session.get("participation_id")
    is_reset_iteration = interaction_mode == "reset"
    previous_adjustments = (
        {} if is_reset_iteration else dict(session.get("cumulative_adjustments", {}))
    )
    user_touched = (
        set() if is_reset_iteration else set(session.get("user_touched_features", []))
    )
    if is_reset_iteration:
        session.pop("last_text_steering", None)
        session.pop("last_example_steering", None)
        text_requests.clear()

    previous_adjustments_before = dict(previous_adjustments)
    for key, val in (raw_adjustments or {}).items():
        if abs(float(val)) > 0.001:
            user_touched.add(str(key))

    for key, val in feature_adjustments.items():
        skey = str(key)
        prev = float(previous_adjustments.get(skey, 0))
        raw_delta = float(val)
        new = raw_delta * SLIDER_AMPLIFICATION
        if abs(raw_delta) > 0.001:
            previous_adjustments[skey] = round(prev + new, 4)
        elif skey in previous_adjustments and abs(prev) < 0.001:
            del previous_adjustments[skey]

    session["cumulative_adjustments"] = previous_adjustments
    session["user_touched_features"] = list(user_touched)
    model_adjustments = {k: v for k, v in previous_adjustments.items() if abs(float(v)) > 0.001}
    feature_adjustments = model_adjustments
    session["feature_adjustments"] = previous_adjustments

    active_phase_for_profile = current_phase if is_sequential_cfg else 0
    current_liked_set = {int(movie) for movie in client_liked if movie is not None}
    set_approach_movie_set("persistent_liked_by_phase", active_phase_for_profile, current_liked_set)
    # Selection weight 0 (the interface study): selections are an outcome only. Every path by which a
    # selection could reach the profile is gated by this one flag: the seed, the seed genres, the
    # selected-movies-as-examples option.
    like_weight = selection_signal_weight_of(conf, active_model_cfg)
    selections_feed = selections_feed_recommendations(conf, active_model_cfg)

    example_adjustments = {}
    example_metadata = {}
    if selections_feed and active_model_cfg.get("use_selected_movies_as_examples") and current_liked_set:
        example_result = get_modality_strategy(Modalities.EXAMPLES).apply(
            {"example_movie_ids": list(current_liked_set)},
            conf=conf,
            active_model=active_model_cfg,
        )
        example_adjustments = expand_feature_adjustments(
            raw_adjustments=example_result.adjustments,
            cluster_map=cluster_map,
        )
        example_metadata = example_result.metadata or {}

    recommendation_adjustments = _merge_adjustments(feature_adjustments, example_adjustments)

    current_liked = set(int(movie) for movie in client_liked)
    already_boosted = set(int(movie) for movie in session.get("boosted_liked_ids", []))
    new_likes = [movie for movie in current_liked if movie not in already_boosted]
    removed_likes = [movie for movie in already_boosted if movie not in current_liked]
    if not selections_feed:
        # The seed stays the elicitation mean set when the page was built: nothing is recomputed.
        session["boosted_liked_ids"] = []
    elif is_reset_iteration:
        # Drop the carried-over like signal so the next iteration recomputes
        # recommendations from the original elicitation-derived ELSA seed only.
        # The audit row below still captures this iteration's liked_movies
        # from the request body.
        update_elsa_seed_with_likes(
            set(), active_sae_id, like_weight=like_weight, like_cap=10
        )
        session["boosted_liked_ids"] = []
    else:
        if new_likes or removed_likes:
            update_elsa_seed_with_likes(
                current_liked, active_sae_id, like_weight=like_weight, like_cap=10
            )
        session["boosted_liked_ids"] = list(current_liked)

    loader = load_ml_dataset(ml_variant=get_study_dataset_variant(conf))
    seed_genres = set()
    for movie_id in session.get("elicitation_selected_movies", []):
        try:
            row = loader.movies_df_indexed.loc[int(movie_id)]
            for genre in str(row.genres).split("|"):
                genre = genre.strip()
                if genre and genre != "(no genres listed)":
                    seed_genres.add(genre)
        except (KeyError, AttributeError):
            pass
    if selections_feed and not is_reset_iteration:
        for movie_id in current_liked:
            try:
                row = loader.movies_df_indexed.loc[int(movie_id)]
                for genre in str(row.genres).split("|"):
                    genre = genre.strip()
                    if genre and genre != "(no genres listed)":
                        seed_genres.add(genre)
            except (KeyError, AttributeError):
                pass
    session["seed_genres"] = list(seed_genres)

    text_query = _text_query_for_vector()  # after the reset above: a reset drops the request
    # Text bridge (condition T): this round's draft joins the block's active clauses; they act as a sum of steps.
    text_clauses, text_draft = None, []
    if active_model_cfg.get("text_evidence") == TEXT_BRIDGE_KIND:
        text_draft = text_requests.draft_state()["clauses"]
        text_clauses = text_requests.commit_draft()
        text_query = text_requests.canonical(text_clauses)
    text_kw = {} if text_clauses is None else {"clauses": text_clauses}

    # Condition C ("clicks"): this request's marks join the block's; the accumulated step acts as a vector.
    example_out, example_marks_now, example_rounds, example_vector = None, [], [], None
    if steering_mode_for_iteration == Modalities.EXAMPLES:
        from ..modalities.examples import compute_example_step
        from ..recommendation.example_step import clean_marks

        if is_reset_iteration:
            example_marks.clear()
        example_marks_now = clean_marks(data.get("example_marks"), allowed=on_screen)
        example_rounds = example_marks.commit(int(session.get("iteration", 1)), example_marks_now)
        example_out = compute_example_step(example_rounds, conf=conf, active_model=active_model_cfg)
        example_vector = _example_vector(example_out)

    # A round that changed nothing: the page says why the list changed little (the list itself skips every
    # movie already shown in the block, as every list does).
    state_now = steering_state.steering_state(model_adjustments, text_query, example_rounds, text_clauses)
    state_before = steering_state.state_at_last_list()
    steering_changed = state_now != state_before
    steering_state.remember(state_now)

    current_iteration = session.get("iteration", 1)
    if participation_id:
        active_phase = session.get("current_phase", 0)
        # Side-by-side: one slider grid drives both columns, so the
        # same adjustment row gets written for each approach run. The
        # helper centralises the fan-out rule (see study_config.py).
        for ai in get_audit_approach_indices(conf, active_phase):
            audit.record_feature_adjustment(
                participation_id=participation_id,
                approach_index=int(ai),
                raw_adjustments=raw_adjustments,
                recommendation_adjustments=recommendation_adjustments,
                previous_adjustments=previous_adjustments_before,
                resulting_adjustments=previous_adjustments,
                active_model=active_model_cfg,
                iteration=current_iteration,
                modality=normalize_steering_mode(steering_mode_for_iteration),
                search_context=search_context,
                control_state=control_state,
                liked_movies=client_liked,
                example_adjustments=example_adjustments,
                example_metadata=example_metadata,
                cluster_map=cluster_map,
                steering_changed=steering_changed,
                text_requests_acted=(
                    {"acted": text_requests.logged(text_clauses), "acted_text": text_query,
                     "draft_committed": text_requests.logged(text_draft)}
                    if text_clauses is not None else None),
            )
        if example_out is not None:
            audit.record_example_step(
                example_out,
                example_marks_now,
                participation_id=participation_id,
                approach_index=int(active_phase),
                iteration=current_iteration,
                active_model=active_model_cfg,
            )

    selected_movies = session.get("elicitation_selected_movies", [])
    if is_reset_iteration:
        excluded_movie_ids = []
        session.pop("excluded_movies_from_text", None)
    else:
        excluded_movie_ids = list(set(excluded_movies_from_text or []))
        if selection_scope_of(conf) == "every_list":
            # A monitoring selection never excludes a movie (the earlier page listed the selected ids here):
            # whatever the page sends, the selected ids are not part of the exclusions.
            excluded_movie_ids = [m for m in excluded_movie_ids if _as_int(m) not in current_liked_set]
        if excluded_movie_ids:
            session["excluded_movies_from_text"] = excluded_movie_ids

    is_sequential = conf.get("comparison_mode", "side_by_side") == "sequential" and len(models) >= 2
    total_phases = len(models) if is_sequential else 1
    is_final_iteration_in_phase = (current_iteration + 1) > max_iterations
    is_final_of_study = is_final_iteration_in_phase and (
        (current_phase + 1) >= total_phases if is_sequential else True
    )

    response_data = {
        "status": "success",
        "iteration": current_iteration + 1,
        "max_iterations": max_iterations,
        "is_final_iteration": is_final_iteration_in_phase,
        "is_final_of_study": is_final_of_study,
        "is_sequential": is_sequential,
        "current_phase": current_phase,
        "total_phases": total_phases,
        "interaction_mode": interaction_mode,
        "reranking_strategy": reranking_strategy,
        "steering_changed": steering_changed,
    }
    if not steering_changed:
        response_data["no_change_message"] = steering_state.NO_CHANGE_MESSAGE
    debug_insights = {}

    # R11: the list this request would give without this round's change (the steering acting at the previous
    # list, the same exclusions, the same candidates); replaced_share = the share of the new list not in it.
    without_step = {
        "adjustments": _merge_adjustments(
            {k: v for k, v in previous_adjustments_before.items() if abs(float(v)) > 0.001}, example_adjustments
        ),
        "text": str(state_before.get("text") or ""),
        "text_clauses": state_before.get("clauses"),
        "example_vector": _example_vector_at(state_before.get("examples"), conf, active_model_cfg),
    }

    if is_sequential:
        active_model = session.get("active_model_config", models[current_phase])
        seen_in_phase = get_approach_movie_set("seen_movies_per_phase", current_phase)
        exclusions = list(set(selected_movies + excluded_movie_ids + list(seen_in_phase)))
        payload = generate_steered_recommendations_for_model(
            loader=loader,
            selected_movies=exclusions,
            feature_adjustments=recommendation_adjustments,
            model_config=active_model,
            k=num_recommendations,
            suppressed_genres=suppressed_genres,
            reranking_strategy=reranking_strategy,
            reranking_params=_with_example_vector(
                _with_text_vector(reranking_params, conf, active_model, text_query, **text_kw), example_vector
            ),
        )
        recommendations, debug_insights = unwrap_recommendation_payload(payload)
        response_data["recommendations"] = recommendations
        replaced = _replaced_share(
            recommendations, steering_changed, without_step, loader=loader, exclusions=exclusions,
            model_config=active_model, k=num_recommendations, suppressed_genres=suppressed_genres,
            reranking_strategy=reranking_strategy, reranking_params=reranking_params, conf=conf,
        )
        if participation_id:
            audit.record_recommendation_set(
                recommendations,
                participation_id=participation_id,
                approach_index=current_phase,
                iteration=current_iteration,
                list_id="recs-single",
                steering_mode=steering_mode_for_iteration,
                debug_payload=debug_insights,
                no_steering=not steering_changed,
                **replaced,
            )
        shown_map = get_approach_id_map("last_shown_movies_per_phase")
        shown_map[str(int(current_phase))] = [
            int(row.get("movie_idx")) for row in recommendations if row.get("movie_idx") is not None
        ]
        session["last_shown_movies_per_phase"] = shown_map
    elif enable_comparison and len(models) >= 2:
        payload_a = generate_steered_recommendations_for_model(
            loader=loader,
            selected_movies=list(
                set(
                    selected_movies
                    + excluded_movie_ids
                    + list(get_approach_movie_set("seen_movies_per_phase", 0))
                )
            ),
            feature_adjustments=recommendation_adjustments,
            model_config=models[0],
            k=num_recommendations,
            suppressed_genres=suppressed_genres,
            reranking_strategy=reranking_strategy,
            reranking_params=_with_text_vector(reranking_params, conf, models[0], text_query, **text_kw),
        )
        payload_b = generate_steered_recommendations_for_model(
            loader=loader,
            selected_movies=list(
                set(
                    selected_movies
                    + excluded_movie_ids
                    + list(get_approach_movie_set("seen_movies_per_phase", 1))
                )
            ),
            feature_adjustments=recommendation_adjustments,
            model_config=models[1],
            k=num_recommendations,
            suppressed_genres=suppressed_genres,
            reranking_strategy=reranking_strategy,
            reranking_params=_with_text_vector(reranking_params, conf, models[1], text_query, **text_kw),
        )
        recommendations_a, debug_a = unwrap_recommendation_payload(payload_a)
        recommendations_b, debug_b = unwrap_recommendation_payload(payload_b)
        debug_insights = {"model_a": debug_a, "model_b": debug_b}
        response_data["recommendations_a"] = recommendations_a
        response_data["recommendations_b"] = recommendations_b
        response_data["recommendations"] = recommendations_a
        if participation_id:
            audit.record_recommendation_set(
                recommendations_a,
                participation_id=participation_id,
                approach_index=0,
                iteration=current_iteration,
                list_id="recs-model-a",
                steering_mode=models[0].get("steering_mode", steering_mode_for_iteration),
                debug_payload=debug_a,
            )
            audit.record_recommendation_set(
                recommendations_b,
                participation_id=participation_id,
                approach_index=1,
                iteration=current_iteration,
                list_id="recs-model-b",
                steering_mode=models[1].get("steering_mode", steering_mode_for_iteration),
                debug_payload=debug_b,
            )
        shown_map = get_approach_id_map("last_shown_movies_per_phase")
        shown_map["0"] = [
            int(row.get("movie_idx"))
            for row in recommendations_a
            if row.get("movie_idx") is not None
        ]
        shown_map["1"] = [
            int(row.get("movie_idx"))
            for row in recommendations_b
            if row.get("movie_idx") is not None
        ]
        session["last_shown_movies_per_phase"] = shown_map
    else:
        seen_single = get_approach_movie_set("seen_movies_per_phase", 0)
        exclusions = list(set(selected_movies + excluded_movie_ids + list(seen_single)))
        replaced = {}
        if models:
            recommendations_payload = generate_steered_recommendations_for_model(
                loader=loader,
                selected_movies=exclusions,
                feature_adjustments=recommendation_adjustments,
                model_config=models[0],
                k=num_recommendations,
                suppressed_genres=suppressed_genres,
                reranking_strategy=reranking_strategy,
                reranking_params=_with_example_vector(
                    _with_text_vector(reranking_params, conf, models[0], text_query, **text_kw), example_vector
                ),
            )
            recommendations, debug_insights = unwrap_recommendation_payload(recommendations_payload)
            replaced = _replaced_share(
                recommendations, steering_changed, without_step, loader=loader, exclusions=exclusions,
                model_config=models[0], k=num_recommendations, suppressed_genres=suppressed_genres,
                reranking_strategy=reranking_strategy, reranking_params=reranking_params, conf=conf,
            )
        else:
            recommendations = generate_steered_recommendations(
                loader=loader,
                selected_movies=list(set(selected_movies + excluded_movie_ids + list(seen_single))),
                feature_adjustments=recommendation_adjustments,
                k=num_recommendations,
            )
        response_data["recommendations"] = recommendations
        if participation_id:
            audit.record_recommendation_set(
                recommendations,
                participation_id=participation_id,
                approach_index=0,
                iteration=current_iteration,
                list_id="recs-single",
                steering_mode=steering_mode_for_iteration,
                debug_payload=debug_insights,
                no_steering=not steering_changed,
                **replaced,
            )
        shown_map = get_approach_id_map("last_shown_movies_per_phase")
        shown_map["0"] = [
            int(row.get("movie_idx")) for row in recommendations if row.get("movie_idx") is not None
        ]
        session["last_shown_movies_per_phase"] = shown_map

    if example_out is not None:
        from ..modalities.examples import shown_bars

        response_data["example_shown"] = shown_bars(example_out.get("shown"))
        response_data["example_step_norm"] = float(example_out.get("step_norm", 0.0))
    if text_clauses is not None:
        response_data["text_requests"] = text_requests.page_state()
    if steering_mode_for_iteration in (Modalities.TEXT, Modalities.EXAMPLES):
        response_data["updated_features"] = []
    elif steering_mode_for_iteration in (Modalities.SLIDERS, Modalities.HYBRID, Modalities.TOGGLES):
        slider_sources = {}  # why each slider of the new grid is there (written by the selection, read by the log only)
        updated_features = compute_updated_sliders(
            current_features=session.get("current_features", []),
            cumulative_adjustments={cid: 1.0 for cid in user_touched if cid.startswith(("cluster_", "feature_"))},
            liked_movie_ids=list(current_liked_set),
            model_id=active_sae_id,
            num_sliders=conf.get("num_sliders", 16),
            phase_idx=active_phase_for_profile,
            pool=slider_pool,
            catalogue=concept_catalogue_of(conf),
            sources=slider_sources,
        )
        if updated_features and updated_features != session.get("current_features", []):
            session["current_features"] = updated_features
            response_data["updated_features"] = updated_features
        _record_slider_screen(
            conf,
            participation_id=participation_id,
            phase=session.get("current_phase", 0),
            iteration=current_iteration,
            model=active_model_cfg,
            final=is_final_iteration_in_phase,
            sources=slider_sources,
            touched=user_touched,
            cumulative=previous_adjustments,
            cluster_map=cluster_map,
            control_state=control_state,
        )

    # the browser gets the debug without the unit-effect record; the audit has stored its own (untouched) copy above
    response_data["debug_insights"] = without_unit_effect(debug_insights) or {}
    session["iteration"] = current_iteration + 1
    session["iteration_preferences_approved"] = False
    session["iteration_locked_final"] = bool(is_final_iteration_in_phase)
    return response_data
