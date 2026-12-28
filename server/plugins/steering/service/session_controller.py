"""Steering page state assembly and iteration orchestration."""

from __future__ import annotations

import traceback

from flask import session

from server.platform.shared.common import get_tr, load_user_study_config

from ..approach_state import (
    get_approach_id_map,
    get_approach_movie_set,
    get_approach_token_set,
    set_approach_token_set,
)
from ..constants import (
    DEFAULT_STEERING_MODE,
    DEFAULT_TOPK_SAE_MODEL_ID,
    TEXT_STEERING_MAX_QUERY_CHARS,
    get_default_models,
    is_latent_strategy,
)
from ..plugin import get_lang, languages
from ..recommendation.features import select_slider_features
from ..recommendation.semantic_registry import evidence_fields, has_limited_evidence, load_semantic_clusters
from ..recommendation.service import (
    generate_steered_recommendations,
    generate_steered_recommendations_for_model,
    unwrap_recommendation_payload,
)
from ..study_config import (
    SLIDER_OFFERING_MODES,
    UI_VERSION,
    get_active_model_config,
    get_audit_approach_indices,
    get_reranking_settings,
    get_steering_guidance,
    get_steering_subtitle,
    get_study_dataset_variant,
    model_page_control,
    grid_columns_of,
    grid_rows_of,
    normalize_feature_selection_algorithm,
    normalize_steering_mode,
    normalize_study_config,
    selection_scope_of,
    concept_catalogue_of,
    slider_pool_of,
    step_state_of,
)
from . import audit, block_finish, click_history, example_marks, goals, selections, steering_state, text_requests
from .participation import get_effective_models, phase_display_name, phase_letter, phase_name_in_sentence


def _default_config(interaction_mode="cumulative"):
    return normalize_study_config(
        {
            "enable_comparison": True,
            "models": get_default_models(),
            "interaction_mode": interaction_mode,
            "num_iterations": 3,
            "num_recommendations": 20,
            "steering_mode": DEFAULT_STEERING_MODE,
        }
    )


def _reranking_kwargs(conf, model_cfg):
    """Initial (unsteered) lists must come from the same strategy as the
    steered ones, so the participant's starting point is that strategy's
    baseline (for latent-share and latent-additive: pure ELSA, no genre bonus)."""
    strategy, params = get_reranking_settings(conf, model_cfg)
    return {"reranking_strategy": strategy, "reranking_params": params}


def _record_slider_screen(conf, features, model, steering_mode, current_phase, max_iterations):
    """The exposure record (``sliders-shown``) of the page being built: the sliders it offers with its list, moved or
    not. Only for an approach that offers sliders by hand. On the block's final list the page hides the steering panel,
    so the record says that no slider is on screen. Additive: it reads the selection, and a failure never stops the page."""
    participation_id = session.get("participation_id")
    if not participation_id or normalize_steering_mode(steering_mode) not in SLIDER_OFFERING_MODES:
        return
    try:
        iteration = int(session.get("iteration", 1) or 1)
        final = (bool(session.get("iteration_locked_final")) or block_finish.finished_early()
                 or iteration > int(max_iterations or 0))
        for approach_index in get_audit_approach_indices(conf, current_phase):
            audit.record_sliders_shown(
                features,
                participation_id=participation_id,
                approach_index=int(approach_index),
                iteration=iteration,
                active_model=model,
                screen="page",  # the audit names it block-start or reload from the lists the block already has
                panel_visible=not final,
                reason="first-screen",
                selection_rule=normalize_feature_selection_algorithm(
                    (model or {}).get("feature_selection_algorithm", conf.get("feature_selection_algorithm"))
                ),
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[steering] Could not record the sliders shown: {exc}")
        traceback.print_exc()


def _prefill_starting_selection(conf, current_phase, initial_recs, active_model) -> None:
    """From the second block on, the starting list opens with the selection the participant confirmed on the starting
    list of an earlier block (service/selections.py; study option prefill_starting_selection, selection_scope
    every_list). Once per block; logged (selection-prefilled and one movie-feedback per movie). Never fails the page."""
    if not conf.get("prefill_starting_selection") or selection_scope_of(conf) != "every_list":
        return
    if session.get("iteration_locked_final") or not initial_recs:
        return
    participation_id = session.get("participation_id")
    if not participation_id:
        return
    try:
        ranks = {}
        for position, row in enumerate(initial_recs, start=1):
            if row.get("movie_idx") is not None:
                ranks.setdefault(int(row["movie_idx"]), position)
        filled = selections.prefill_starting_list(participation_id, current_phase, list(ranks))
        if not filled:
            return
        audit.record_selection_prefilled(
            participation_id=participation_id,
            approach_index=current_phase,
            iteration=int(session.get("iteration", 1) or 1),
            source_approach_index=filled["source"],
            movies=[{"movie_id": m, "rank": ranks[m]} for m in filled["ids"]],
            not_on_list=filled["not_on_list"],
        )
    except Exception as exc:  # noqa: BLE001  (a convenience: without it the participant selects as in the first block)
        print(f"[steering] Could not pre-fill the starting selection: {exc}")
        traceback.print_exc()
        session.pop(selections.PREFILL_KEY, None)
        session.pop(selections.SESSION_KEY, None)


def build_steering_page_context(get_min_resolution_settings, phase_questionnaire_exists):
    conf = (
        normalize_study_config(load_user_study_config(session.get("user_study_id")))
        or _default_config()
    )
    min_resolution_width, min_resolution_height, min_resolution_error = get_min_resolution_settings(
        conf
    )
    tr = get_tr(languages, get_lang())
    selected_movies = session.get("elicitation_selected_movies", [])

    current_phase_tmp = session.get("current_phase", 0)
    active_model_cfg = get_active_model_config(conf, current_phase_tmp)
    active_sae_model_id = active_model_cfg.get("sae", DEFAULT_TOPK_SAE_MODEL_ID)

    num_sliders = conf.get("num_sliders", 16)
    features = select_slider_features(
        selected_movies=selected_movies,
        conf=conf,
        active_model_cfg=active_model_cfg,
        num_sliders=num_sliders,
    )[:num_sliders]

    semantic_clusters = load_semantic_clusters(active_sae_model_id, concept_catalogue_of(conf))
    cluster_map = semantic_clusters["cluster_map"]
    # what the concept search finds (templates/steering_interface.html, clientSideSearch): the slider pool only
    slider_pool = slider_pool_of(conf, active_model_cfg)
    all_clusters_catalog = []
    for cluster in semantic_clusters["clusters"]:
        if slider_pool is not None and cluster["cluster_id"] not in slider_pool:
            continue
        row = {"id": cluster["cluster_id"], "label": cluster["label"]}
        if "name" in cluster:
            # the text the search matches: the name itself, without the example movie that tells apart two features
            # of the same name (the intervention-aware catalogues only; the merged catalogues have no such cue)
            row["name"] = cluster["name"]
        row.update(
            description=cluster.get("description", ""),
            member_ids=cluster["neuron_ids"],
            movie_count=cluster.get("support", len(cluster["neuron_ids"])),
        )
        row.update(evidence_fields(cluster))  # "evidence": "limited" for a name with limited evidence, else nothing
        all_clusters_catalog.append(row)

    session["current_features"] = features
    session["cluster_map"] = cluster_map
    shown_phase = (
        current_phase_tmp
        if (
            conf.get("comparison_mode", "side_by_side") == "sequential"
            and len(get_effective_models(conf)) >= 2
        )
        else 0
    )
    shown_ids = get_approach_token_set("shown_sliders_per_phase", shown_phase)
    shown_ids.update(
        {str(feature.get("id")) for feature in features if feature.get("id") is not None}
    )
    set_approach_token_set("shown_sliders_per_phase", shown_phase, shown_ids)

    max_iterations = conf.get("num_iterations", 3)
    comparison_mode = conf.get("comparison_mode", "side_by_side")
    enable_comparison = conf.get("enable_comparison", False)
    interaction_mode = conf.get("interaction_mode", "reset")
    models = get_effective_models(conf)
    num_recommendations = max(1, int(conf.get("num_recommendations", 20)))

    is_sequential = comparison_mode == "sequential" and len(models) >= 2
    current_phase = session.get("current_phase", 0)
    total_phases = len(models) if is_sequential else 1

    active_model = active_model_cfg
    if is_sequential:
        enable_comparison = False
        active_model = models[current_phase] if current_phase < len(models) else models[0]
        session["active_model_config"] = active_model
    next_phase_name = ""
    if is_sequential and current_phase + 1 < len(models):
        next_phase_name = phase_name_in_sentence(  # read in "Continue to ..."
            conf,
            current_phase + 1,
            fallback=models[current_phase + 1].get("name", f"Model {chr(66 + current_phase)}"),
        )
    has_phase_questionnaire_for_current_phase = bool(
        is_sequential and phase_questionnaire_exists(conf, current_phase)
    )

    initial_recs_a = []
    initial_recs_b = []
    initial_recs = []
    try:
        import numpy as np
        import torch as _torch_init

        from server.plugins.utils.data_loading import load_ml_dataset

        from ..recommendation.sae_recommender import get_sae_recommender

        loader = load_ml_dataset(ml_variant=get_study_dataset_variant(conf))
        elsa_seed = None
        seed_genres = set()
        if selected_movies:
            try:
                recommender = get_sae_recommender(model_id=active_sae_model_id)
                recommender.load()
                if recommender.item_embeddings is not None and recommender.item_ids is not None:
                    id_to_idx = {int(mid): i for i, mid in enumerate(recommender.item_ids)}
                    embeddings = []
                    for mid in selected_movies:
                        idx = id_to_idx.get(int(mid))
                        if idx is not None:
                            emb = recommender.item_embeddings[idx]
                            if isinstance(emb, _torch_init.Tensor):
                                emb = emb.cpu().numpy()
                            embeddings.append(emb)
                        try:
                            row = loader.movies_df_indexed.loc[int(mid)]
                            for genre in str(row.genres).split("|"):
                                genre = genre.strip()
                                if genre and genre != "(no genres listed)":
                                    seed_genres.add(genre)
                        except (KeyError, AttributeError):
                            pass
                    if embeddings:
                        elsa_seed = np.mean(embeddings, axis=0).astype(np.float32)
            except Exception as exc:
                print(f"[steering] Could not compute ELSA seed: {exc}")
                traceback.print_exc()

        session["elsa_seed"] = elsa_seed.tolist() if elsa_seed is not None else None
        session["elsa_seed_movie_count"] = len(selected_movies) if elsa_seed is not None else 0
        session["seed_genres"] = list(seed_genres)
        session["cumulative_adjustments"] = {}
        session["feature_adjustments"] = {}
        # This list is built without any steering: it is the baseline the next request is compared with. Whatever
        # steered the block before the page was built again is dropped in every interface alike: the slider values
        # (above), condition C's marks and condition T's requests. A request kept here would show its chip beside a
        # list it did not make and would act again in the next round, which a slider or a mark does not.
        example_marks.clear()
        text_requests.clear()
        steering_state.remember(steering_state.steering_state())

        empty_adj = {}
        if is_sequential:
            seen_for_phase = get_approach_movie_set("seen_movies_per_phase", current_phase)
            payload = generate_steered_recommendations_for_model(
                loader=loader,
                selected_movies=list(set(selected_movies + list(seen_for_phase))),
                feature_adjustments=empty_adj,
                model_config=active_model,
                k=num_recommendations,
                **_reranking_kwargs(conf, active_model),
            )
            initial_recs, initial_debug = unwrap_recommendation_payload(payload)
            participation_id = session.get("participation_id")
            if participation_id:
                audit.record_recommendation_set(
                    initial_recs,
                    participation_id=participation_id,
                    approach_index=current_phase,
                    iteration=session.get("iteration", 1),
                    list_id="recs-single",
                    steering_mode=active_model.get("steering_mode", DEFAULT_STEERING_MODE),
                    debug_payload=initial_debug,
                    no_steering=False,  # the first list of a block follows no round
                )
        elif enable_comparison and len(models) >= 2:
            seen_a = get_approach_movie_set("seen_movies_per_phase", 0)
            seen_b = get_approach_movie_set("seen_movies_per_phase", 1)
            payload_a = generate_steered_recommendations_for_model(
                loader=loader,
                selected_movies=list(set(selected_movies + list(seen_a))),
                feature_adjustments=empty_adj,
                model_config=models[0],
                k=num_recommendations,
                **_reranking_kwargs(conf, models[0]),
            )
            payload_b = generate_steered_recommendations_for_model(
                loader=loader,
                selected_movies=list(set(selected_movies + list(seen_b))),
                feature_adjustments=empty_adj,
                model_config=models[1],
                k=num_recommendations,
                **_reranking_kwargs(conf, models[1]),
            )
            initial_recs_a, initial_debug_a = unwrap_recommendation_payload(payload_a)
            initial_recs_b, initial_debug_b = unwrap_recommendation_payload(payload_b)
            participation_id = session.get("participation_id")
            if participation_id:
                audit.record_recommendation_set(
                    initial_recs_a,
                    participation_id=participation_id,
                    approach_index=0,
                    iteration=session.get("iteration", 1),
                    list_id="recs-model-a",
                    steering_mode=models[0].get("steering_mode", DEFAULT_STEERING_MODE),
                    debug_payload=initial_debug_a,
                    no_steering=False,  # the first list of a block follows no round
                )
                audit.record_recommendation_set(
                    initial_recs_b,
                    participation_id=participation_id,
                    approach_index=1,
                    iteration=session.get("iteration", 1),
                    list_id="recs-model-b",
                    steering_mode=models[1].get("steering_mode", DEFAULT_STEERING_MODE),
                    debug_payload=initial_debug_b,
                    no_steering=False,  # the first list of a block follows no round
                )
        else:
            if models:
                seen_single = get_approach_movie_set("seen_movies_per_phase", 0)
                payload = generate_steered_recommendations_for_model(
                    loader=loader,
                    selected_movies=list(set(selected_movies + list(seen_single))),
                    feature_adjustments=empty_adj,
                    model_config=models[0],
                    k=num_recommendations,
                    **_reranking_kwargs(conf, models[0]),
                )
                initial_recs, initial_debug = unwrap_recommendation_payload(payload)
                participation_id = session.get("participation_id")
                if participation_id:
                    audit.record_recommendation_set(
                        initial_recs,
                        participation_id=participation_id,
                        approach_index=0,
                        iteration=session.get("iteration", 1),
                        list_id="recs-single",
                        steering_mode=models[0].get("steering_mode", DEFAULT_STEERING_MODE),
                        debug_payload=initial_debug,
                        no_steering=False,  # the first list of a block follows no round
                    )
            else:
                initial_recs = generate_steered_recommendations(
                    loader=loader,
                    selected_movies=selected_movies,
                    feature_adjustments=empty_adj,
                    k=num_recommendations,
                )

        shown_map = get_approach_id_map("last_shown_movies_per_phase")
        if is_sequential:
            shown_map[str(int(current_phase))] = [
                int(row.get("movie_idx"))
                for row in initial_recs
                if row.get("movie_idx") is not None
            ]
        elif enable_comparison and len(models) >= 2:
            shown_map["0"] = [
                int(row.get("movie_idx"))
                for row in initial_recs_a
                if row.get("movie_idx") is not None
            ]
            shown_map["1"] = [
                int(row.get("movie_idx"))
                for row in initial_recs_b
                if row.get("movie_idx") is not None
            ]
        else:
            shown_map["0"] = [
                int(row.get("movie_idx"))
                for row in initial_recs
                if row.get("movie_idx") is not None
            ]
        session["last_shown_movies_per_phase"] = shown_map
    except Exception as exc:
        print(f"[steering] Could not generate initial recs: {exc}")
        traceback.print_exc()

    if is_sequential:
        _prefill_starting_selection(conf, int(current_phase or 0), initial_recs, active_model)

    steering_mode, page_modalities = model_page_control(
        conf, active_model if is_sequential else active_model_cfg
    )
    _record_slider_screen(
        conf, features, active_model if is_sequential else active_model_cfg, steering_mode, current_phase, max_iterations
    )

    text_cfg = conf.get("text_steering") if isinstance(conf.get("text_steering"), dict) else {}
    # ``last_text_steering`` is namespaced by ``<guid>:<phase>`` (set by
    # /parse-text-steering). A stale entry from a different study or a
    # previous phase MUST NOT surface here — otherwise the participant
    # sees another study's last prompt in the "You said before" banner.
    last_text_steering = session.get("last_text_steering") or {}
    expected_scope = f"{session.get('user_study_guid') or session.get('user_study_id') or ''}:{int(current_phase or 0)}"
    if last_text_steering.get("scope") != expected_scope:
        last_text_steering = {}
    previous_text_query = str(last_text_steering.get("query") or "").strip()

    return {
        "title": (
            phase_display_name(
                conf, current_phase, fallback=active_model_cfg.get("name", tr("sae_steering_title"))
            )
            if is_sequential
            else active_model_cfg.get("name", tr("sae_steering_title"))
        ),
        # the participant's letter of this block (the key of its answers on the final page); never shown, carried as an
        # attribute of the title so that a study that shows names can still be followed by letter
        "approach_letter": (phase_letter(conf, current_phase) or "") if is_sequential else "",
        "features": features,
        "iteration": session.get("iteration", 1),
        "max_iterations": max_iterations,
        "steering_mode": steering_mode,
        "enabled_modalities": page_modalities if is_sequential else active_model_cfg.get(
            "enabled_modalities", conf.get("enabled_modalities", [])
        ),
        "submit": tr("get_recommendations"),
        "enable_comparison": enable_comparison,
        "interaction_mode": interaction_mode,
        "initial_recs_a": initial_recs_a,
        "initial_recs_b": initial_recs_b,
        "initial_recs": initial_recs,
        "is_sequential": is_sequential,
        "current_phase": current_phase,
        "total_phases": total_phases,
        "next_phase_name": next_phase_name,
        "has_phase_questionnaire_for_current_phase": has_phase_questionnaire_for_current_phase,
        "seed_adjustments": {},
        "cluster_map": cluster_map,
        "all_clusters_catalog": all_clusters_catalog,
        # the controls whose name gets the mark on the page (limited naming evidence; none in the study catalogue)
        "limited_name_ids": [row["id"] for row in all_clusters_catalog if has_limited_evidence(row)],
        "feature_selection_algorithm": active_model_cfg.get(
            "feature_selection_algorithm", conf.get("feature_selection_algorithm")
        ),
        "preferences_approved": bool(session.get("iteration_preferences_approved", False)),
        "iteration_locked_final": bool(session.get("iteration_locked_final", False)),
        # the study page of 2026-12-11 (contract.md): the grid, the selection step, the flags, the one goal
        "ui_version": UI_VERSION,
        "grid_rows": grid_rows_of(conf),
        "grid_columns": grid_columns_of(conf),
        "selection_scope": selection_scope_of(conf),
        "step_state": step_state_of(
            conf,
            iteration=int(session.get("iteration", 1) or 1),
            approved=bool(session.get("iteration_preferences_approved", False)),
            locked_final=bool(session.get("iteration_locked_final", False)),
        ),
        "list_number": int(session.get("iteration", 1) or 1),
        "is_starting_list": int(session.get("iteration", 1) or 1) == 1,
        "selection_state": selections.page_state(),
        # the movies filled in on this starting list from an earlier block's selection (empty: none)
        "prefilled_selection": selections.prefilled_ids(),
        # the block's selections made on EARLIER lists (the page keeps the selection cumulative and sends it on approve; a
        # reload must not drop them, or final_liked_* would depend on whether the participant reloaded)
        "earlier_selection": sorted(
            get_approach_movie_set("persistent_liked_by_phase", int(current_phase or 0) if is_sequential else 0)
            - set(selections.current_ids())
        ),
        "allow_finish_early": bool(conf.get("allow_finish_early")),
        "click_history_editable": bool(conf.get("click_history_editable")),
        "click_history": (
            click_history.entries(conf) if active_model_cfg.get("steering_mode") == "examples" else []
        ),
        "goal_scope": goals.scope_of(conf),
        "require_goal": goals.goal_required(conf),
        "study_goal": goals.goal_for_block(conf, int(current_phase or 0) if is_sequential else 0),
        # the participant ended this block with the list on screen (round 2 on): the page is the final-list page
        "finished_early": block_finish.finished_early(),
        "num_recommendations": num_recommendations,
        "header_subtitle": get_steering_subtitle(steering_mode),
        "header_guidance": get_steering_guidance(steering_mode),
        "min_resolution_width": min_resolution_width,
        "min_resolution_height": min_resolution_height,
        "min_resolution_error": min_resolution_error,
        "toggle_default_weight": active_model_cfg.get(
            "toggle_default_weight", conf.get("toggle_default_weight", 0.65)
        ),
        "text_steering_composition_mode": (
            active_model_cfg.get("text_composition_mode")
            or text_cfg.get("composition_mode")
            or "replace"
        ),
        "text_steering_max_chars": int(
            text_cfg.get("max_query_chars") or TEXT_STEERING_MAX_QUERY_CHARS
        ),
        "previous_text_query": previous_text_query,
        # Text bridge (condition T): the block's requests add up (service/text_requests.py). A page built again starts
        # without them, as it starts without slider values and marks (see above). None for the other text modes.
        "text_requests_state": text_requests.page_state()
        if (active_model if is_sequential else active_model_cfg).get("text_evidence") == "text-bridge" else None,
        # Grounded text + steering suggestions belong to the latent backend; an approach can switch the
        # personalised suggestion chips off (text_suggestions: false; off in the interface study, where every
        # participant sees the same static example instead).
        "text_suggestions_enabled": is_latent_strategy(conf.get("reranking_strategy"))
        and (active_model if is_sequential else active_model_cfg).get("text_suggestions", True) is not False,
        # The text bridge sets no slider: its page has no slider grid (preregistration section 3).
        "text_bridge_mode": (active_model if is_sequential else active_model_cfg).get("text_evidence") == "text-bridge",
        # The same goal reminder in every condition (the goal written before the block).
        "block_goal": goals.goal_for_block(conf, int(current_phase or 0) if is_sequential else 0),
        "reranking_strategy": conf.get("reranking_strategy", "feature-conditioned"),
    }
