"""Event types of the steering study and the schema of each payload.

This module is the single source of the event vocabulary; ``docs/data-dictionary.md`` is
generated from it (``python -m server.scripts.eventlog dictionary``). Importing it
registers the types. It must stay free of heavy imports (no torch, pandas, models).
"""

from server.platform.eventlog.schema import F, register

SCHEMA_VERSION = 1

# --- study flow (server) -------------------------------------------------------------------

register(
    "study-started",
    [
        F("approach_order", "list", doc="Raw order of the approach indices for this participant."),
        F("effective_order", "list", doc="Approach names in the order they are shown."),
        F("channel", "str", required=False,
          doc="Entry path: 'prolific' (the link carried a Prolific ID) or 'direct' (own recruitment); exploratory covariate."),
        F("ui_version", "str", required=False,
          doc="The study page the participant met (e.g. 'study-ui-2026-12-11'); absent in earlier data. Added 2026-12-11."),
        F("sae_model_id", "str", required=False, doc="The SAE of the study's first approach. Added 2026-12-13 (feature trace)."),
        F("slider_pool", "str", required=False,
          doc="The study option slider_pool (intervention_aware = the study catalogue). Added 2026-12-13 (feature trace)."),
        F("catalogue", "str", required=False,
          doc="The names catalogue the study used: intervention_aware, intervention_aware_all or merged. Added 2026-12-13."),
        F("catalogue_file", "str", required=False, doc="The catalogue's file name. Added 2026-12-13."),
        F("catalogue_sha256", "str", required=False,
          doc="SHA-256 of that file (None when the file was not found by the process that wrote the event). Added 2026-12-13."),
        F("catalogue_controls", "int", required=False,
          doc="Features the catalogue offers as controls (456 for the study catalogue). Added 2026-12-13."),
        F("named_features", "int", required=False,
          doc="Features that have a name in the file: the controls and the other named features, which carry limited "
          "naming evidence (1,023 for TopKSAE-1024). Added 2026-12-13."),
    ],
    description="The study run was created (first server-side event of a participation).",
    group="flow",
)
register(
    "approach-order-assigned",
    [
        F("approach_order", "list", doc="Raw order (indices into the configured approaches)."),
        F("model_names", "list", doc="Configured approach names."),
        F("effective_order", "list", doc="Approach names in the order shown."),
        F("approach_labels", "list", required=False, doc="Neutral label (A, B, ...) per approach index."),
        F("assignment_slot", "int", required=False, doc="Counterbalancing slot claimed atomically."),
    ],
    description="Counterbalanced order and neutral labels were fixed for the participant.",
    group="flow",
)
register(
    "approach-started",
    [
        F("approach_index", "int"),
        F("approach_name", "str"),
        F("steering_mode", "str"),
        F("enabled_modalities", "list"),
        F("sae_model_id", "str"),
        F("base_model_id", "str"),
        F("composition_mode", "str", required=False),
        F("reranking_strategy", "str", required=False),
        F("slider_pool", "str", required=False, doc="As in study-started. Added 2026-12-13 (feature trace)."),
        F("catalogue", "str", required=False, doc="As in study-started. Added 2026-12-13."),
        F("catalogue_file", "str", required=False, doc="As in study-started. Added 2026-12-13."),
        F("catalogue_sha256", "str", required=False, doc="As in study-started. Added 2026-12-13."),
        F("catalogue_controls", "int", required=False, doc="As in study-started. Added 2026-12-13."),
        F("named_features", "int", required=False, doc="As in study-started. Added 2026-12-13."),
    ],
    description="The participant reached an approach (first record of its run).",
    group="flow",
)
register(
    "approach-complete",
    [
        F("approach_name", "str", required=False),
        F("iterations_used", "int", required=False),
        F("finished_early", "bool", required=False,
          doc="True when the participant finished the block before its last round (block-finished-early). Added 2026-12-01."),
        F("rounds_used", "int", required=False,
          doc="List requests sent in the block (iterations_used - 1; num_iterations when the block ran to its final list)."),
        F("final_liked_count", "int", required=False,
          doc="Movies selected in the block as confirmed at its last confirmation, the final list's included (the "
          "set of the block's last preferences-approved; before 2026-11-28 the final list's selections were missing)."),
        F("final_liked_movie_ids", "list", required=False, doc="Those movies (ids, sorted)."),
        F("starting_liked_count", "int", required=False,
          doc="Movies selected on the block's starting list as confirmed there (monitoring selection, selection_scope "
          "every_list; zero is allowed; absent in earlier data). Added 2026-12-11."),
        F("starting_liked_movie_ids", "list", required=False, doc="Those movies (ids, sorted)."),
        F("total_slider_changes", "int", required=False),
    ],
    description="The participant finished an approach (summary of the run).",
    allow_extra=True,
    group="flow",
)
register(
    "study-complete",
    [F("status", "str"), F("finished_at", "str")],
    description="The participant finished the study.",
    group="flow",
)
register(
    "completeness-checked",
    [
        F("complete", "bool"),
        F("missing", "list", doc="What the check expected but did not find."),
        F("counts", "dict", doc="Counts per event type seen."),
        F("rules_version", "int"),
    ],
    description="Result of the automatic completeness check after the participation ended.",
    group="flow",
)

# --- elicitation (server) --------------------------------------------------------------------

register(
    "elicitation-search",
    [
        F("query", "str", free_text=True, doc="Title search typed by the participant."),
        F("result_count", "int"),
        F("results", "list", doc="First results shown (movie ids and titles)."),
    ],
    description="The participant searched for a movie while stating initial preferences.",
    group="elicitation",
)
register(
    "elicitation-pick",
    [
        F("movie_id", "int"),
        F("action", "str", doc="select or deselect"),
        # added 2026-11-28 (step-by-step record): logged on every pick and un-pick of the movie-picking page
        F("selected_count", "int", required=False, doc="Movies picked after this change."),
        F("movie_index", "int", required=False, doc="The page's catalogue index of the movie (movie_id is the id)."),
    ],
    description="The participant picked or dropped a movie in the elicitation step (each pick and un-pick, in order).",
    group="elicitation",
)
register(
    "consent-given",
    [F("page", "str", required=False, doc="The page that logged it (the movie picking, reached only by the consent button).")],
    description="The participant gave consent on the intro page: logged once, when the page behind the consent button "
    "(the movie picking) loads its movies. Added 2026-11-28.",
    group="flow",
)
register(
    "elicitation-completed",
    [F("selected_movies", "list", doc="Movies chosen (id, title, genres).")],
    description="Elicitation ended; these movies seed the profile.",
    group="elicitation",
)

# --- steering actions (server) ---------------------------------------------------------------

register(
    "text-steering-parsed",
    [
        F("query", "str", free_text=True, doc="The participant's text request."),
        F("segments", "list", free_text_keys=("text", "terms", "words"),
          doc="Clauses the parser split the text into, with matches. Each clause's text, its words (terms) and the "
          "tag words it was read as (words) are the participant's words: withheld in an anonymised export (N-32); "
          "direction, kind, negated, intensity, clusters and evidence stay."),
        F("cluster_adjustments", "dict", doc="Parsed adjustment per concept (values acting)."),
        F("composition_mode", "str"),
        F("implicit", "bool", doc="True when applied by Get Recommendations, not by the apply click."),
        F("trigger", "str", required=False,
          doc="How the request was applied: button, enter, undo (re-applying the previous request) or get-recommendations."),
        F("changed", "bool", required=False,
          doc="False when nothing was found (no clause left after parsing): the request in force stays as it was."),
        F("text_evidence", "any", required=False, doc="The text map that grounded the match."),
        F(
            "text_centroid",
            "any",
            required=False,
            free_text_keys=("query",),
            doc="Design A (text-centroid) only: source, k, weights, whether the read-back values act "
            "(snap_to_sliders), the read-back values, its fidelity and per phrase the coefficient and evidence movie ids.",
        ),
        F(
            "text_bridge",
            "any",
            required=False,
            free_text_keys=("query",),
            doc="Text-bridge only: form, beta, k, nonneg, dictionary, atom kind, conditional_pool (exploratory switch, off in the "
            "study), per clause the query, sign, residual, code (atom id, label, coefficient) and pool ('all', or 'clause 1' "
            "when it attended within the first clause's pool), the relative residual (the part of the request vector the code "
            "cannot express), the realised norm of the summed step (step_norm) and the per-clause step norm (step_norm_clause), "
            "and the latency in ms of embedding, bridge and OMP.",
        ),
        F("features", "list", required=False, doc="Matched concepts: id, label, weight, match_score."),
        F("shown", "list", required=False,
          doc="Text bridge: the read-only bars the page showed after this request (id, label, coef, atoms = the SAE "
          "units merged into the bar); the units and weights behind them are in text_bridge.code. Added 2026-11-28. "
          "From 2026-12-01 the bars are those of the whole acting state (the block's active clauses and this draft)."),
        F("requests", "any", required=False, free_text_keys=("phrase", "query", "acting_text"),
          doc="Text bridge, from 2026-12-01 (the block's requests add up): active_before = the block's active clauses "
          "before this apply, draft = the clauses of the request just typed (it replaces the round's earlier draft), "
          "acting_after = the state that will act with the next list (active merged with the draft; each clause "
          "{phrase, query, sign, count}) and acting_text, its readable form. In this event text_bridge.clauses, "
          "text_bridge.code and segments are the draft's own (one request = one count of 'a request holds the "
          "concept'); text_bridge.step_norm and acting_step_norm are the norm of the whole acting step."),
    ],
    description="A text request was parsed into concept adjustments (text bridge: into this round's draft).",
    group="steering",
)
register(
    "text-clause-removed",
    [
        F("removed", "list", free_text_keys=("phrase", "query"),
          doc="The clause removed with the chip's x (phrase, query, sign, count); every count of it leaves the block's "
          "active clauses and this round's draft."),
        F("requests", "any", free_text_keys=("phrase", "query", "acting_text"),
          doc="The state after the removal: active_before (before it), draft, acting_after, acting_text. The removal "
          "acts with the next Get Recommendations."),
        F("trigger", "str", required=False),
        F("shown", "list", required=False,
          doc="The read-only bars of the acting state after the removal (id, label, coef, atoms, and the feature trace: "
          "feature, name, name_status, evidence). Added 2026-12-13."),
        F("code", "list", required=False,
          doc="Every feature of the acting state after the removal, as the rows of text_bridge.code of a text request "
          "(atom_id, label, coef, coef_raw and the feature trace). Empty when no clause is left. Added 2026-12-13."),
    ],
    description="Condition T (text bridge): the participant removed a clause chip. Added 2026-12-01.",
    group="steering",
)
register(
    "feature-search",
    [
        F("query", "str", free_text=True, doc="Concept search typed by the participant."),
        F("result_count", "int"),
        F("hits", "list", required=False,
          doc="Ranked hits (rank, id, label, score; with the intervention-aware catalogues also feature = the SAE feature "
          "number, name = the plain name, name_status). Feature trace added 2026-12-13."),
        F("visible", "int", required=False,
          doc="Exposure (added 2026-12-13): how many of the hits the page showed as result cards right after the search "
          "(the first 8; the rest appear after a click on Show more, a ui.click on search-show-more-btn)."),
        F("origin", "str", required=False,
          doc="'page' when the event states what the participant's page found and displayed (the search runs in the "
          "page; hits are the result cards in display order). Absent for the server's own search route. Added 2026-12-13."),
    ],
    description="The participant searched the concept catalogue. From 2026-12-13 the steering page reports every search "
    "it runs (before that a search made in the page left only search_context in the next feature-adjustment). The hits "
    "are the sliders offered by the search, as opposed to those offered by the screen (sliders-shown).",
    group="steering",
)
register(
    "example-steering-applied",
    [
        F("movie_ids", "list", doc="The example movies (condition C: every movie marked in this request)."),
        F("example_strength", "num", required=False),
        F("example_top_k", "int", required=False),
        F("movies", "list", required=False),
        # condition C ("clicks"), one event per request (also when nothing was marked): recommendation/example_step.py
        F("more_movie_ids", "list", required=False, doc="C: movies marked \"more like this\" that act in this request."),
        F("less_movie_ids", "list", required=False, doc="C: movies marked \"less like this\" that act in this request."),
        F("kind", "str", required=False,
          doc="C: the difference taken: more-minus-less, more-minus-all, all-minus-less, or none (nothing marked)."),
        F("rounds", "int", required=False, doc="C: requests of the block so far, this one included."),
        F("direction_norm", "num", required=False, doc="C: |d| before scaling (d = the difference of means)."),
        F("residual", "num", required=False, doc="C: the part of d the SAE code cannot express (||d - Da|| / ||d||)."),
        F("code", "list", required=False,
          doc="C: the sparse code of d (atom_id, label = the name as shown, coef = weight in the applied unit step, coef_raw = "
          "OMP coefficient; with the intervention-aware catalogues also feature = the SAE feature number, name = the plain "
          "name, name_status). Feature trace added 2026-12-13."),
        F("step", "list", required=False, doc="C: this request's step in ELSA space (6 decimals): step_norm_group * unit(d)."),
        F("step_norm", "num", required=False, doc="C: norm of this request's step (0 or one full slider step)."),
        F("step_norm_group", "num", required=False, doc="C: one full slider step (the text bridge's per-clause norm)."),
        F("total_step_norm", "num", required=False, doc="C: norm of the block's accumulated step (what acts)."),
        F("shown", "list", required=False, doc="C: the read-only bars of the accumulated step: id, label, coef, atoms."),
        F("act", "str", required=False, doc="C: dense (d acts) or coded (the code's direction acts)."),
        F("k", "int", required=False, doc="C: OMP atoms of the code."),
        F("nonneg", "bool", required=False),
        F("atom_kind", "str", required=False, doc="C: the text-bridge artifact's atoms the code uses (decoder)."),
        F("beta", "num", required=False, doc="C: the operator's beta; the ranking gets the step as vector / beta."),
        F("centre", "str", required=False, doc="C: what 'the mean of all movies' is."),
        F("step_basis", "str", required=False,
          doc="C: direct-latent (act dense: the step is the direct latent step from the marked movies' item embeddings, "
          "no SAE feature builds it) or feature-code (act coded). Added 2026-12-13."),
        F("step_built_from_features", "bool", required=False,
          doc="C: False when the step is the direct latent step: the bars (shown) and the code only explain it. Added 2026-12-13."),
    ],
    description="Steering from example movies was applied. Condition C (clicks): one event per Get Recommendations "
    "(also with no mark); the marks of a block add up like slider values.",
    group="steering",
)
register(
    "example-mark",
    [
        F("movie_id", "int", doc="The marked movie (in the list on screen)."),
        F("direction", "int", doc="+1 more like this, -1 less like this, 0 the mark was removed."),
        F("previous", "int", doc="The movie's mark before this change (+1, -1 or 0)."),
        F("trigger", "str", doc="click (a mark button), undo, or history (a mark of an earlier request removed in the "
          "collapsed history; direction 0)."),
        F("round", "int", required=False,
          doc="history removals only: the request (list) the removed mark was made on. Added 2026-12-11."),
        F("rank", "num", required=False, doc="Position of the movie in the list (1-based)."),
        F("list_id", "str", required=False),
        F("marks_in_round", "int", doc="Marks of this request after the change."),
        F("shown", "list", required=False,
          doc="The read-only bars after the change (the block's committed requests plus these marks): id, label, "
          "coef, atoms."),
        F("pending_step_norm", "num", required=False, doc="Norm of the accumulated step the bars now show."),
    ],
    description="Condition C (clicks): the participant marked a movie more like this / less like this, or removed "
    "a mark. The marks act when Get Recommendations is clicked (example-steering-applied).",
    group="steering",
)
register(
    "global-reset",
    [F("trigger", "str", required=False), F("scope", "str")],
    description="The participant reset the steering state.",
    group="steering",
)
register(
    "feature-adjustment",
    [
        F("raw_cluster_adjustments", "dict", doc="Values sent by the controls (per concept)."),
        F("previous_neuron_adjustments", "dict", required=False),
        F("resulting_neuron_adjustments", "dict", doc="Cumulative values acting after the step."),
        F("recommendation_neuron_adjustments", "dict", required=False, doc="Values used for ranking."),
        F("selected_movie_example_neuron_adjustments", "dict", required=False),
        F("selected_movie_example_metadata", "dict", required=False),
        F("cluster_details", "list", required=False, doc="Concept ids, labels, members."),
        F("liked_movie_ids", "list", required=False),
        F("search_context", "dict", required=False, free_text_keys=("query", "search_history"),
          doc="The concept search of the round; the typed queries are withheld in an anonymised export."),
        F("control_state", "list", required=False, free_text_keys=("search_query",),
          doc="Per control: id, label, before, after, delta, source (the search query is withheld anonymised)."),
        F("strategy", "str", required=False, doc="Reranking strategy of the approach."),
        F("modality", "str", required=False, doc="Control that produced the step (sliders, text, examples, ...)."),
        F("source", "str", required=False, doc="Where the values came from (e.g. slider, text, suggestion)."),
        F("steering_changed", "bool", required=False,
          doc="False when nothing that acts changed since the previous list (slider values, the text request in "
          "force, the example marks). The page shows no note with such a list; since 2026-12-29 it asks before the "
          "request instead (ui-event, action no-change-asked)."),
        F("features", "list", required=False,
          doc="Feature trace (intervention-aware catalogues, added 2026-12-13): one row per SAE feature of a slider moved in "
          "this action: feature (the decoder row), control_id, label (as shown), name (plain), name_status "
          "(study_catalogue, limited_evidence, unnamed), coef (the value sent), before and after (when the page sent its "
          "control state)."),
        F("acting_features", "list", required=False,
          doc="Feature trace: one row per SAE feature that acts after this action (the values used for ranking: sliders "
          "accumulated, and the selected-movie examples when used): feature, label, name, name_status, coef."),
        F("text_requests", "any", required=False, free_text_keys=("phrase", "query", "acted_text"),
          doc="Text bridge, from 2026-12-01: acted = the block's active clauses ({phrase, query, sign, count}) that "
          "acted on this list (after this round's draft was committed), acted_text their readable form and "
          "draft_committed the draft clauses merged in by this request."),
    ],
    description="A steering step was applied (sliders, toggles, text, examples).",
    group="steering",
)
register(
    "block-finished-early",
    [
        F("round", "int", doc="The round (list number) on screen when the participant finished: 2 .. num_iterations."),
        F("rounds_used", "int", doc="List requests sent in the block (round - 1)."),
        F("max_rounds", "int", required=False, doc="num_iterations of the study (the block's planned list requests)."),
        F("pending_changes", "bool", doc="True when changes not yet sent with Get Recommendations were waiting and "
          "were discarded (slider values, text typed or applied this round, chip removals, marks)."),
        F("pending_count", "int", required=False, doc="How many changes the footer counted as waiting."),
        F("discarded_text_clauses", "list", required=False, free_text_keys=("phrase", "query"),
          doc="Text bridge: this round's draft clauses that were discarded."),
        F("recommendation_set_id", "int", required=False,
          doc="The list on screen (the block's final list): its recommendation set."),
    ],
    description="The participant finished a block early, with the list on screen as its final list (its already "
    "confirmed selection is the final selection; no new list is fetched). Added 2026-12-01.",
    group="steering",
)
register(
    "preferences-approved",
    [
        F("liked_movies", "list"),
        F("is_final_confirmation", "bool"),
        F("list_number", "int", required=False,
          doc="The list the selection was made on (1 = the starting list, num_iterations + 1 = the final list). Added 2026-12-11."),
        F("selection_scope", "str", required=False,
          doc="'starting' (the confirmation on the starting list) or 'monitoring' (on a later list). A monitoring selection "
          "has exactly zero steering weight. Added 2026-12-11."),
        F("n_selected", "int", required=False, doc="Movies selected at the confirmation."),
        F("prefilled_movie_ids", "list", required=False,
          doc="Starting list of a second or later block: the movies the page had filled in (selection-prefilled). Absent "
          "when nothing was filled in. Added 2026-12-17."),
        F("prefill_source_approach_index", "int", required=False,
          doc="The earlier block whose confirmed starting selection was filled in. Added 2026-12-17."),
        F("prefill_removed", "list", required=False,
          doc="Filled-in movies the participant unselected before confirming. Added 2026-12-17."),
        F("prefill_added", "list", required=False,
          doc="Movies confirmed that were not filled in (the participant added them). Added 2026-12-17."),
    ],
    description="The participant approved the current selection.",
    group="steering",
)

# --- lists and feedback (server) ----------------------------------------------------------------

register(
    "recommendations-shown",
    [
        F("recommendation_set_id", "int"),
        F("movie_count", "int"),
        F("list_id", "str"),
        F("steering_mode", "str", required=False),
        F("items", "list", doc="Shown list in rank order: rank, movie_id, title, genres, scores."),
        F("no_steering", "bool", required=False,
          doc="True when this list followed a round without any change (slider values, text in force, marks): it "
          "then continues from the same settings, skips the movies already shown, and the page says so. False for "
          "the first list of a block and after a change."),
        F("replaced_share", "num", required=False,
          doc="R11: the share of this list's movies that are not in list_without_step, the list the same request gives "
          "without this round's change (the slider values, text request and marks acting at the previous list; the "
          "same exclusions, candidates and profile). 0.0 when no_steering is true; absent on the first list of a block."),
        F("list_without_step", "list", required=False,
          doc="R11: the movie ids of that list without this round's change, in rank order (the list itself when "
          "no_steering is true)."),
        F("debug", "dict", required=False, doc="Strategy, beta, matcher and other run details; for the latent operators the "
          "record `unit_effect` (what the step did to the participant's SAE reading, see the section on it above), "
          "from 2026-12-09."),
        F("list_number", "int", required=False,
          doc="Which list of the block this is (1 = the first list; the number of rounds + 1 = the final list). The "
          "event's iteration is the round of the request that produced the list (the first list and the list after "
          "round 1 both have iteration 1). Added 2026-11-28."),
    ],
    description="A recommendation list was shown to the participant.",
    group="lists",
)
register(
    "sliders-shown",
    [
        F("screen", "str",
          doc="Which screen: 'block-start' (the block's page built for the first time), 'reload' (the page built again: "
          "the sliders are again those of the first screen, at 0) or 'list' (the screen after Get Recommendations)."),
        F("list_number", "int",
          doc="The list this screen is shown with (recommendations-shown.list_number of the same block; 1 = the first "
          "list, the number of rounds + 1 = the final list). The event's iteration is that list's."),
        F("recommendation_set_id", "int", required=False, doc="The recommendation set of that list."),
        F("panel_visible", "bool",
          doc="False for the block's final list: its page hides the steering panel, so no slider is on screen and "
          "controls is empty. True otherwise."),
        F("n_controls", "int", doc="Number of slider controls on screen (the rows of controls)."),
        F("n_grid", "int", doc="How many of them are in the slider grid (the others are in Previous adjustments)."),
        F("controls", "list",
          doc="One row per slider control on screen, moved or not: position (1-based display order within its place; "
          "the grid has two columns that fill top to bottom), place ('grid' or 'previous-adjustments': a slider that "
          "acts is kept in that section, which opens on a click, and can still be changed or removed there), control_id, "
          "features (the SAE decoder rows behind "
          "the control: one for the intervention-aware catalogues, the member features of a grouped concept), label "
          "(exactly as shown), name (plain), and for the intervention-aware catalogues feature (the decoder row as an "
          "integer) and name_status (study_catalogue, limited_evidence, unnamed); reason (why it is on screen: "
          "'first-screen' = chosen by selection_rule, 'profile' = ranked by the movies of the list shown before, "
          "'global-fill' = taken from the global list, 'kept-moved' = it acts; absent when the server did not learn "
          "it); for a kept slider added_from ('search' when it was moved from the search results, else 'displayed') "
          "and value (its position, when the page sent its control state)."),
        F("num_sliders", "int", required=False, doc="The grid size the study asks for (num_sliders)."),
        F("selection_rule", "str", required=False,
          doc="First screen and reload: the study's rule for the first sliders (feature_selection_algorithm)."),
        F("sae_model_id", "str", required=False, doc="The SAE of the approach."),
        F("slider_pool", "str", required=False, doc="The study option slider_pool (as in study-started)."),
        F("catalogue", "str", required=False, doc="The names catalogue (as in study-started)."),
        F("catalogue_file", "str", required=False, doc="The catalogue's file name."),
        F("catalogue_sha256", "str", required=False, doc="SHA-256 of that file: the catalogue version."),
        F("catalogue_controls", "int", required=False, doc="Features the catalogue offers as controls."),
        F("named_features", "int", required=False, doc="Features that have a name in the file."),
    ],
    description="Exposure record (added 2026-12-13): the slider controls on screen with one list of a block, whether "
    "the participant moved them or not. One per list of an approach that offers sliders (sliders, toggles, hybrid), "
    "written right after that list's recommendations-shown; a reset of the controls (global-reset) puts the kept "
    "sliders back into the grid and offers nothing new. A slider that was never in a sliders-shown record of the block "
    "nor among the hits of a feature-search was never offered there.",
    group="lists",
)
register(
    "movie-feedback",
    [
        F("movie_id", "int"),
        F("action", "str", doc="like or neutral"),
        F("rank", "num", required=False, doc="Position in the list (1-based)."),
        F("list_id", "str"),
        F("recommendation_set_id", "int"),
        F("list_number", "int", required=False,
          doc="The list the click was made on (1 = the starting list ... num_iterations + 1 = the final list). Added 2026-12-11."),
        F("selection_scope", "str", required=False,
          doc="'starting' (starting list) or 'monitoring' (later list): a selection never changes the recommender. Added 2026-12-11."),
        F("prefilled", "bool", required=False,
          doc="True when the page filled the selection in (the starting list of a second or later block, from the "
          "selection confirmed on an earlier block's starting list): not a click of the participant. Absent for a click. "
          "Added 2026-12-17."),
    ],
    description="The participant selected or unselected a movie (or, with prefilled, the page filled a selection in).",
    group="lists",
)
register(
    "selection-prefilled",
    [
        F("list_number", "int", doc="Always 1: only a starting list is filled in."),
        F("selection_scope", "str", doc="Always 'starting'."),
        F("source_approach_index", "int",
          doc="The earlier block (position in the participant's order) whose confirmed starting selection was used: the "
          "latest one that confirmed its starting list."),
        F("movie_ids", "list", doc="The movies filled in, in the order of the list on screen."),
        F("n_prefilled", "int"),
        F("not_on_list", "list", required=False,
          doc="Movies of the earlier selection that are not on this list (not filled in; normally empty: the starting "
          "list is the same in every block)."),
        F("recommendation_set_id", "int", required=False),
    ],
    description="The starting list of a second or later block opened with an earlier starting selection filled in "
    "(study option prefill_starting_selection). The participant can change it before confirming; each filled-in movie "
    "also has a movie-feedback event with prefilled true. Added 2026-12-17.",
    group="lists",
)

# --- questionnaires and autosave (server) -----------------------------------------------------------

for _name in ("approach-questionnaire", "final-questionnaire"):
    register(
        _name,
        [
            F("response_id", "int"),
            F("answer_count", "int"),
            F("questionnaire_file", "str", required=False),
            F("answers", "dict", free_text=True, doc="Answers; may contain free-text comments."),
            F("attention_check_passed", "bool", required=False),
            F("forced_choice_conditions", "dict", required=False,
              doc="Final page: each forced choice (A/B) mapped back to the condition id (e.g. s, t)."),
            F("label_to_condition", "dict", required=False,
              doc="Final page: the participant's neutral label of each condition."),
            F("rank_conditions", "dict", required=False,
              doc="Three-way final page: per criterion (r1_preference, r2_better_recs, r3_more_control, r4_easier) "
              "the rank of each condition (1 = best), mapped back from the A/B/C answers <criterion>_<label>."),
            F("comparison_format", "str", required=False,
              doc="Three-way final page: 'best_worst' (two single-choice questions per criterion; rank_conditions is the "
              "order rebuilt from them) or 'ranking' (the ranking grid). Added 2026-12-11."),
            F("best_worst_conditions", "dict", required=False,
              doc="best_worst format: per criterion {best: condition id, worst: condition id}, mapped back from the A/B/C answers."),
            F("rank_pairwise", "dict", required=False,
              doc="Three-way final page: per criterion and pair of conditions (s_vs_t, s_vs_c, t_vs_c) the one "
              "ranked higher."),
        ],
        description="Questionnaire answers were submitted.",
        group="questionnaire",
    )
register(
    "autosave",
    [
        F("trigger", "str", required=False),
        F("liked_movies", "list", required=False),
        F("feature_adjustments", "dict", required=False),
        F("activity_snapshot", "dict", required=False),
        F("client_timestamp", "str", required=False),
    ],
    description="Periodic snapshot of the client state.",
    source="both",
    group="system",
)

# --- browser events (client) ---------------------------------------------------------------------------

_UI_OPEN = dict(allow_extra=True, source="both", group="ui")
register(
    "ui-event",
    [
        F("action", "str", required=False,
          doc="What happened on the page: slider-change, slider-info, undo, remove-request, suggestion-click, and "
          "no-change-asked (2026-12-29): Update recommendations was pressed with nothing waiting to be applied; the "
          "page fetched nothing, said so and its button read 'Update anyway'. A second press updates (that list's "
          "request says steering_changed false); a change made instead ends the question. `source` is then the "
          "interface (sliders, text, examples) and `trigger` says which sentence was shown: untouched (nothing was "
          "moved, written or marked in the round) or taken-back (a change was made and taken back, or a text request "
          "found nothing). A request with steering_changed false is not always preceded by this event: the page and "
          "the server can differ on a change that ends in the same state (e.g. a reset followed by the same values)."),
        F("source", "str", required=False),
        F("found_via_query", "str", required=False, free_text=True),
        F("suggestions", "list", required=False),
        # named 2026-11-28 so an anonymised export keeps the concept a slider change names (an unnamed extra string is
        # withheld); before / after stay free text: a text undo carries the participant's requests
        F("feature_id", "any", required=False,
          doc="slider-change / undo: the concept id moved (or, for a mark, the movie id). slider-info (2026-12-17): the "
          "concept whose description panel (the (i) after a slider's name) was opened."),
        F("label", "str", required=False, doc="slider-change / slider-info: the concept's label on screen."),
        F("trigger", "str", required=False,
          doc="slider-change: how the slider moved: change (drag or keys), dblclick (set back to 0), toggle, remove "
          "(the Remove button of a concept in Previous adjustments: back to 0). no-change-asked: untouched or "
          "taken-back (see action)."),
        F("place", "str", required=False,
          doc="slider-change: where the slider was: grid (the concept grid) or history (Previous adjustments, "
          "2026-12-11); absent in earlier exports. slider-info: grid, history or search (the search results)."),
        F("before", "any", required=False, free_text=True,
          doc="slider-change / undo: the value before (a number for a slider or a mark; a text undo's request is "
          "free text)."),
        F("after", "any", required=False, free_text=True, doc="slider-change / undo: the value after."),
    ],
    description="Open-ended interface event (extra fields allowed, e.g. suggestion clicks).",
    **_UI_OPEN
)
register(
    "slider-adjusted",
    [F("feature_id", "any", required=False), F("label", "str", required=False), F("value", "num", required=False)],
    description="A slider was moved.",
    **_UI_OPEN
)
register(
    "slider-restored-from-history",
    [F("feature_id", "any", required=False), F("label", "str", required=False), F("value", "num", required=False)],
    description="A slider was restored from the activity history.",
    **_UI_OPEN
)
register(
    "ui.click",
    [
        F("control", "str", doc="Control kind, e.g. slider, text-apply, suggestion-chip, search, reset, like."),
        F("element_id", "str", required=False, doc="DOM id of the control."),
        F("label", "str", required=False, doc="Visible label of the control (not user input)."),
        F("value", "any", required=False, doc="Value at click time (slider position, toggle state)."),
        F("details", "dict", required=False),
    ],
    description="Every click on a control.",
    source="client",
    group="ui",
)
register(
    "net.request",
    [
        F("request_id", "str", doc="Joins the request to its net.response."),
        F("method", "str"),
        F("path", "str", doc="URL path; the query string is dropped."),
        F("query_length", "int", required=False, doc="Length of the dropped query string."),
        F("attempt", "int", required=False),
    ],
    description="The page sent a request to the server.",
    source="client",
    group="network",
)
register(
    "net.response",
    [
        F("request_id", "str"),
        F("status", "int", required=False),
        F("ok", "bool"),
        F("duration_ms", "num"),
        F("error", "str", required=False),
    ],
    description="The answer (or failure) of a request.",
    source="client",
    group="network",
)
register(
    "page.lifecycle",
    [
        F("state", "str", doc="load, visible, hidden, pagehide, online, offline"),
        F("path", "str"),
    ],
    description="Page became visible, hidden, was left, or the network changed.",
    source="client",
    group="ui",
)
register(
    "page.viewport",
    [
        F("reason", "str", doc="load (the page opened) or resize (the window changed size)."),
        F("width", "int", doc="window.innerWidth (CSS px)."),
        F("height", "int", doc="window.innerHeight (CSS px)."),
        F("screen_width", "int", required=False),
        F("screen_height", "int", required=False),
        F("device_pixel_ratio", "num", required=False),
        F("path", "str", required=False),
    ],
    description="The window size when a page opens and after it is resized. Added 2026-11-28.",
    source="client",
    group="ui",
)
register(
    "client.error",
    [
        F("message", "str"),
        F("source", "str", required=False),
        F("line", "int", required=False),
        F("col", "int", required=False),
    ],
    description="A JavaScript error in the page.",
    source="client",
    group="ui",
)
register(
    "client.queue-overflow",
    [F("dropped", "int", doc="Events dropped because the offline queue was full.")],
    description="The browser queue was full; oldest events were dropped.",
    source="client",
    group="ui",
)
register(
    "goal-text",
    [F("text", "str", free_text=True, doc="Goal the participant stated."), F("field", "str", required=False)],
    description="Free-text goal (at most 200 characters) the participant stated before a block; "
    "written by the server when the goal page is submitted.",
    source="both",
    group="flow",
)

register(
    "study-goal",
    [
        F("text", "str", free_text=True, doc="The one goal the participant stated for the whole study."),
        F("field", "str", required=False),
        F("scope", "str", required=False, doc="'study'."),
    ],
    description="Free-text goal (at most 200 characters) the participant stated once, before the first block "
    "(goal_scope 'study'); written by the server when the goal page is submitted. Replaces the per-block goal-text. "
    "Added 2026-12-11.",
    group="flow",
)

REQUIRED_PER_APPROACH = ("recommendations-shown",)
