"""Which steering tables the versioned export contains, and which columns are free text."""

from server.platform.eventlog.export import register_export_table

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
