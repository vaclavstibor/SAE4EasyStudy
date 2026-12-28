"""Which steering tables the versioned export contains, which columns are free text, and which study settings
the manifest records."""

from server.platform.eventlog.export import register_export_table, register_manifest_section, register_manifest_setting

# How the study page was shown (author 2026-12-05, reworked 2026-12-11): the anonymised export has to say it on its own,
# because the study's settings do not travel with it. Normalised exactly as the page reads them (study_config.py): an
# absent or unknown value is the default. The look (steering_theme) and the example requests of T (text_examples) are no
# longer settings of the page.
from ..study_config import (  # noqa: E402
    FINAL_COMPARISON_FORMATS,
    approach_naming_of,
    candidate_movies_of,
    grid_rows_of,
    normalize_slider_pool,
    selection_scope_of,
)
from .goals import scope_of as _goal_scope_of  # noqa: E402

register_manifest_setting(
    "selection_scope", lambda value: selection_scope_of({"selection_scope": value}),
    "`every_list`: every list, the starting list too, opens with a monitoring selection (weight 0); `legacy`: no selection "
    "on the starting list.",
)
register_manifest_setting(
    "allow_finish_early", lambda value: bool(value),
    "Whether the participant could end a block with 'Finish with this list' (default false).",
)
register_manifest_setting(
    "goal_scope", lambda value: _goal_scope_of({"goal_scope": value}),
    "`study`: one goal for the whole study; `block`: one goal before each block. Read it only when `require_goal` is true.",
)
register_manifest_setting(
    "require_goal", lambda value: bool(value),
    "Whether participants were asked to state a goal (default false). False: no goal page, no goal line, no item "
    "g1_goal_met in the questionnaire after a block, no goal event. Added 2026-12-13.",
)
register_manifest_setting(
    "slider_pool", normalize_slider_pool,
    "The slider catalogue of the study: `intervention_aware` (456 SAE features, one per slider), "
    "`intervention_aware_all` (all 1,023 named features), `not_mixed` (224 grouped concepts) or `all` (668 grouped "
    "concepts). The catalogue file and its SHA-256 are in the events study-started and approach-started. Added 2026-12-13.",
)
def _candidate_movies(value):
    try:
        return candidate_movies_of({"candidate_movies": value})
    except ValueError:  # the export must not fail on it; such a study has no list (every list request raised)
        return "invalid"


register_manifest_setting(
    "candidate_movies", _candidate_movies,
    "Which movies a list could recommend, the same in every approach: `all` (the whole catalogue; also every export "
    "before 2026-12-25, where the setting did not exist) or `reviewed` (only the movies that have reviews, the movies "
    "of the text-bridge artefact); `invalid` marks a mistyped setting, with which no list was built. Each list event "
    "repeats it with the counts in debug.candidates (setting, catalogue, allowed). Added 2026-12-25.",
)
register_manifest_setting(
    "final_comparison_format",
    lambda value: (str(value).strip().lower() if str(value or "").strip().lower() in FINAL_COMPARISON_FORMATS
                   else FINAL_COMPARISON_FORMATS[0]),
    "`best_worst`: the final comparison asks best and worst per criterion; `ranking`: the ranking grid.",
)
register_manifest_setting(
    "approach_naming", lambda value: approach_naming_of({"approach_naming": value}),
    "How participants were told which approach a block is: `letters` (Approach A, B, C by a random mapping per "
    "participant; also every export before 2026-12-28, where the setting did not exist) or `names` (each approach under "
    "its configured name, the model_names of the event approach-order-assigned). In both, approach_labels gives the "
    "participant's letter of every approach: the key of its answers on the final page and the order of the options "
    "there. Added 2026-12-28.",
)
register_manifest_setting(
    "grid_rows", lambda value: grid_rows_of({"grid_rows": value}),
    "Rows of the recommendation list on a desktop screen (columns = list size / rows).",
)
register_manifest_setting(
    "click_history_editable", lambda value: True if value is None else bool(value),
    "Whether earlier marks of the click condition could be taken out in Previous adjustments (default true).",
)
register_manifest_setting(
    "prefill_starting_selection", lambda value: True if value is None else bool(value),
    "Whether the starting list of the second and later blocks opened with the selection the participant had confirmed "
    "on the starting list of an earlier block (default true; absent in exports before 2026-12-17, where no list was "
    "filled in). The events selection-prefilled, movie-feedback (prefilled) and preferences-approved (prefilled_movie_ids, "
    "prefill_removed, prefill_added) say what was filled in and what the participant changed. Added 2026-12-17.",
)


def _app_identity():
    from ..recommendation.artifact_identity import manifest_identity

    return manifest_identity()


register_manifest_section(
    "app_identity", _app_identity,
    "What produced the numbers: the application's commit, and per model file name, resolved name, size and SHA-256 "
    "(checkpoint, item embeddings, item SAE features, concept labels, concept map, slider pools, text-bridge artefact), "
    "the sentence encoder's name (no revision is pinned) and library versions. Hashed by the process that wrote the "
    "export; each list carries the identity of the serving process in debug.unit_effect.identity.",
)

# tables with a participation_id column
register_export_table("sae_study_run")
register_export_table("sae_approach_run")
# the legacy envelope duplicates the event log (and its raw_payload carries free text)
register_export_table("sae_steering_event", free_text=("search_query",), drop=("raw_payload",))
register_export_table("sae_recommendation_set")
register_export_table("sae_movie_feedback")
register_export_table("sae_questionnaire_response", free_text=("answers",))
register_export_table("sae_feature_adjustment", free_text=("search_query",))
register_export_table("sae_feature_search", free_text=("query_text",))
register_export_table("sae_text_steering_query", free_text=("query_text",))
register_export_table("sae_example_steering")
register_export_table("sae_reset_action")
register_export_table("sae_elicitation_pick")
register_export_table("sae_order_slot")
# child tables, selected through their parent
register_export_table("sae_recommendation_item", parent=("recommendation_set_id", "sae_recommendation_set"))
register_export_table("sae_feature_search_hit", parent=("search_id", "sae_feature_search"))
register_export_table("sae_text_steering_match", parent=("query_id", "sae_text_steering_query"))
register_export_table("sae_example_steering_movie", parent=("example_id", "sae_example_steering"))
