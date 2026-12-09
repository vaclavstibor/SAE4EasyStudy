"""Which steering tables the versioned export contains, which columns are free text, and which study settings
the manifest records."""

from server.platform.eventlog.export import register_export_table, register_manifest_section, register_manifest_setting

# How the steering page was shown (author 2026-12-05): the anonymised export has to say it on its own, because the
# study's settings do not travel with it. Normalised exactly as the page reads them (session_controller.py).
register_manifest_setting(
    "steering_theme", lambda value: "dark" if value == "dark" else "light",
    "The look of the steering page: `light` or `dark` (a study setting; participants cannot switch it).",
)
register_manifest_setting(
    "text_examples", lambda value: value is not False,
    "Whether the text condition showed its three example requests under the box.",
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
