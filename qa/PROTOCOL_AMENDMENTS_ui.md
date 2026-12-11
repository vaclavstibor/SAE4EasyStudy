# Protocol amendments for the study page of 2026-12-11

PROPOSED, NOT APPROVED. Nothing here is part of the pre-registration. The draft (study/preregistration_threeway_draft.md,
read-only here) and the analysis code (study/analysis/, read-only here) are NOT edited by this branch. Every entry names the
lines to change, so the author can accept, change or refuse it. Line numbers are those of the draft of 2026-12-11 (503 lines).
Approver of every entry: the author (the supervisor's feedback is the reason for U1 to U9). No participant has been recruited.

Each change is a study key (default, and what the alternative keeps). With the legacy keys set, the app behaves as before:
`qa/configs/study_s_t_c_legacy_ui.json` is a copy of the earlier study config with the six keys set to the earlier values.

**Deploy note (pinning).** A stored study that lacks the six keys gets the NEW defaults when this code is deployed (for example a
configured selection weight of 0.5 becomes exactly 0, the final page asks best and worst, the goal is asked once). The shipped
`study_s_t_c.json` and `study_s_t_c_feature.json` carry the six keys explicitly (new defaults); `study_s_vs_t.json`,
`study_s_t0_t2.json` and `demo_hybrid.json` are pinned to the earlier values; `study_s_t_c_legacy_ui.json` is the pinned form of the
frozen three-way study. Before deploying, every stored study must carry the six keys (the researcher form saves them); a study that
already holds data must be pinned to the legacy values, never left to the defaults.

| Key | Default (new) | Alternative |
| --- | --- | --- |
| selection_scope | every_list | legacy: no selection on list 1; selection weight as configured |
| allow_finish_early | false | true: "Finish with this list" from iteration 2 |
| goal_scope | study | block: one goal before each block |
| final_comparison_format | best_worst | ranking: the pre-registered ranking grid |
| grid_rows | 2 (20 movies: 2 x 10) | 1 to 4 rows; the count must be a multiple of the rows |
| click_history_editable | true | false: earlier marks are not changeable |

## U1. A selection on every list, including the starting list
- Change: the participant selects the movies they would watch on list 1 as well and confirms the selection before steering.
  The selection is logged on every list (`movie-feedback` and `preferences-approved` with `list_number` and `selection_scope`
  "starting" on list 1, "monitoring" later). The step "select" comes before "steer" on every list; the server refuses
  `/adjust-features` until the list on screen has a confirmed selection. Zero selected movies can be confirmed.
- Selections stay a monitoring outcome: under every_list the selection weight is exactly 0 in code, whatever the config says,
  and the selection adds no exclusion (every movie shown is excluded from later lists anyway, as seen). Equal logging in S, T
  and C is tested.
- The starting list is the same in all three blocks (it follows no steering), so the list-1 selection and the "Round 1" items of
  the recall aid say nothing about the interface; they are a baseline of taste, not a result.
- The gate reads the server's own record: with every_list `/adjust-features` is refused unless `/approve-preferences` was called
  for the list on screen; the flag in the request body is ignored (a stale second tab cannot skip the confirmation).
- Draft lines: :142-143 (kept, now enforced in code), :159-161 and :272-277 (iteration 1 had no selection step; confirmation only
  in rounds 2 and 3), :331-332 (selections counted after iteration 1 and on the final list), :178 ("what is logged is unchanged").
- Analysis code: `load.py` reads the final selection (`final_liked_count`, fields.py:53, unchanged meaning: the last confirmation,
  but now the confirmation of the block's cumulative selection, so the value INCLUDES the list-1 picks and every earlier list; it
  is larger than before for the same behaviour). Consequences for the draft: exclusion 5 (:418, "zero selected movies in all
  three blocks") fires less, and the descriptive count of :331-332 changes its meaning. State both in the draft.
  Counting selections per list needs `movie-feedback.list_number` (new, additive). The descriptive measure of :331-332 must be
  rewritten to "on every list".
- Data effect: one more confirmed selection per block (list 1). `approach-complete` gains `starting_liked_count` and
  `starting_liked_movie_ids`. Completeness rules version 4 owe `preferences-approved` on every list.
- Alternative legacy keeps: list 1 without selection, selection weight as configured (0 in the shipped study configs).

## U2. Finishing a list early is off
- Change: allow_finish_early false. The route `/finish-block-early` answers 403 and writes nothing; the button is not on the page.
- Draft lines: :278-282 (finish from iteration 2), :331 and :332-334 (share of blocks finished early; the sensitivity analysis on
  participants who used all three iterations), :161 (the button in the console).
- Analysis code: none breaks. Blocks finished early are zero by design, so the sensitivity analysis equals the main analysis.
  "A block has one to three steering requests" (:282) becomes "exactly three".
- Alternative true keeps the pre-registered behaviour.

## U3. One goal for the whole study
- Change: goal_scope study. The goal is asked once before the first block (event `study-goal`, text, field, scope "study",
  no approach index) and shown in every block questionnaire and once on the final page. `goal-text` is not written.
  The page says "Your goal". The free text is withheld in the anonymised export, as `goal-text` is.
- Draft lines: :272 (goal before each block), :399 (goal coding per block), :418 (exclusion 5: empty goals in all three blocks),
  :383-386 (goal reuse as the text request, per block), :301 and G1 (the item "the goal I stated" refers to the one goal).
- Analysis code: `load.py:194-197` reads only `goal-text` per block, so with `study-goal` every block goal is None. Then
  `threeway.py:79-81` (exclusion 5, empty goals) can never fire and `threeway.py:367-386` (`goal_reuse`) returns early, silently.
  The loader must read `study-goal` and give the same goal to all three blocks. This is a needed code change before any analysis.
- Alternative block keeps the pre-registered goal per block.

## U4. Best and worst replace the ranking on the final page
- Change: final_comparison_format best_worst. Per criterion (R1 to R4) two single-choice questions: the approach chosen most,
  then the approach chosen least among the other two (the page shows only those two). The server refuses best equal to worst
  and missing answers, writes the raw answers (`<criterion>_best`, `<criterion>_worst`, `best_worst_conditions`,
  `comparison_format`) and the derived order into the fields the ranking wrote (`rank_conditions`, `rank_pairwise`,
  rank answers per label). Best = 1, middle = 2, worst = 3, no ties. A test shows that for all six orders the derived fields
  equal what a ranking of that order writes.
- Draft lines: :265 (ranks mapped to conditions), :312-320 (the four rankings, "each rank used once"), :340-348 and :363-370
  (pairwise choices read from the ranks, transitive by construction), :351 (the ranking is primary), :391, :412 (complete case:
  all four rankings present, without ties). The question wording changes (":177-178 ranking questions are unchanged" no longer holds).
- Analysis code: `load.py:218` `read_ranks` reads `rank_conditions` first and works unchanged; `threeway.py` `valid_ranking`
  and the sign tests run unchanged. `fields.py:16-24` unchanged. The word "ranking" in the report text becomes "best/worst order".
- Power: `power_threeway.py` part C simulates a ranking from latent utilities. With three approaches, best and worst fix the
  whole order, and every pair of approaches contains the best or the worst one, so each pairwise choice is read from an answer
  directly. What differs is the act: an order built from two choices, not one ranking. Whether part C holds is not re-simulated
  here (the script is in the thesis repository, read-only). Open for the author: rerun part C with a best/worst generator
  before the freeze, or state the assumption.
- Alternative ranking keeps the pre-registered grid and its power simulation.

## U5. The recall aid shows the movies the participant selected
- Change: with selection_scope every_list the final page shows, per block, the movies selected in it with the round
  ("Round 2", "Final list"), and the one goal once. The final recommendation list is not shown. A block without a selection says so.
- Draft lines: :283-285 (recall aid: each block's label, goal, last list; the neutral steering line), :174 and :178.
- Analysis code: none (the recall aid is display only). Exposure before the comparison changes: the participant sees their own
  selections, not the lists.
- Alternative legacy keeps the thumbnails of the last list and the goal per block.

## U6. Grid of the lists
- Change: columns are derived from the count: `grid_columns(count, rows)`. Default 2 rows (12 gives 6, 14 gives 7, 20 gives 10).
  The server refuses a count that is not a multiple of the rows; an even count is the old rule for 2 rows.
- Draft lines: :154 and :163-171 (two rows of ten, S grid of 16 concepts). Unchanged for the shipped configs (20 movies, 2 rows).
- Analysis code: none. The page description of :150-178 (console, zones, buttons) belongs to the page agent's work; this branch
  does not describe it. The slider display is not covered here either.
- Alternative: other rows are possible but are not used in the study.

## U7. Earlier marks of the click condition can be taken out
- Change: click_history_editable true. A new route (`/sae_steering/remove-example-mark`) removes one mark of an earlier round;
  the step is recomputed from the marks that remain with the existing mechanism (no new mathematics). It writes
  `example-mark` with direction 0, `trigger` "history" and `round`. Only in C, only the marks of the block, only in the steer step
  (refused in the select step, on the final list and after "finish early").
- This is not the same as taking a request out (as the x of a text chip does in T): removing one mark changes that request's
  direction, and the request keeps a full step (one step per request, `step_per_action`). In T the x removes the whole request.
- Draft lines: :242 ("Marks of earlier lists cannot be changed one by one"), :174 (history), :328 (marks "more" and "less" counted).
- Analysis code: any count of marks must skip rows with `trigger == "history"`, or count the net marks. No code reads `trigger` now.
- Alternative false keeps :242.

## U8. New event fields, new event, completeness
- Also additive: `ui-event` slider-change gains `place` ("grid" | "history": an edit made in Previous adjustments is told from a
  move in the grid) and the trigger value `remove` (the Remove button of a concept in the history). `preferences-approved.n_selected`
  counts the movies ticked on that list, not the block's total.
- A click on a poster made on another list (a stale second tab) is refused with status 409 and nothing is logged.
- Additive and optional: `study-started.ui_version` ("study-ui-2026-12-11"), `approach-complete.starting_liked_*`,
  `preferences-approved.list_number/selection_scope/n_selected`, `movie-feedback.list_number/selection_scope`,
  `example-mark.round`, `final-questionnaire.comparison_format/best_worst_conditions`, the event `study-goal`. No existing event
  changes meaning. docs/data-dictionary.md lists them.
- Completeness rules version 4 (draft :417, exclusion 4): the rule owes `study-goal` once (goal_scope study) and a confirmed
  selection on every list. A participation that is complete under version 3 may fail version 4 on the starting list.
- Analysis code: `load.py` ignores unknown events and fields. `complete_flag` follows the event `completeness-checked`.

## U9. Intro wording and time
- Change: the study intro says: one goal, select on every list, choose best and worst. The consent text is unchanged.
  Fewer words about finishing early, none about ranking.
- Draft lines: :268 ("about 30 to 35 min"), :288-290 (simulated about 29 min), :177-178.
- Time: the config keeps "about 30 to 35 minutes". Estimated change by the item times used in qa/estimate_session_time.py: one
  goal instead of three (about -90 s), best/worst instead of a ranking (about -24 s), one more selection on list 1 (not measured,
  adds time). Net about -2 min before the added selections. The pilot decides.

## U10. The page changes that the draft describes (lines :150-178 and :242)
These are display changes of the page. No step, state, mathematics, slider value or event meaning changes. The draft's description
of the console must be replaced by the description below before data collection.
- Frame: one frame in S, T and C (top bar with the approach, the part and the round; one instruction sentence; the 20 movies in
  two rows of ten; the control; a foot with the one main button). Only the control differs. Replaces the three-zone console of
  :150-178 (steps list, number of selected, "Get Recommendations", "Undo last change" and "Reset all controls" on the right).
  The page scrolls when the window is small; it is not fixed-size. The light/dark look (`steering_theme`) and the study setting
  `text_examples` no longer exist on the page; the manifest records the six interface keys instead.
- T hint removed: the text box has no general hint ("Not sure what to write? ...", draft :176-178) and no example requests.
- S sliders: the numbers are hidden; a qualitative word (A little / More / Much more, less likewise, No change) is shown instead
  (display only; values and steps unchanged). The scale "Much less / No change / Much more" is printed once per column.
- S concepts that were moved are listed in Previous adjustments, not in the grid. After round 1 fewer than 16 concepts are in
  view; the viewport report of :165-168 ("how many participants had fewer than 16 concepts in view") must say that the 16 are
  the grid at the start of each round minus the concepts moved earlier.
- Editable history in S and T (draft :174-175 says "No history panel in any condition"): S can move or Remove an earlier concept,
  T can remove an earlier request (its x); C is U7. A change waits for the next list; the events are those of the controls themselves
  (slider-change with `trigger` "remove" and `place` "history", `remove-request`).
- Plot on hover (a popover; a clamp under the title without a hover); no (i) icon; a monitoring selection on every list; the
  steering control is dimmed and inert while the selection is open and the selection is closed while steering.
- A reload rebuilds the starting list (as before: `session_controller` resets the steering state at every page build), so
  Previous adjustments of S and C are empty after a reload while T restores its requests. This unequal restore is old behaviour; the
  author decides whether T should also start empty after a reload (open question in qa/SUPERVISOR_PACKAGE_study_ui.md).

## Not covered here
The screenshots, the Mac run, and the edit of the draft itself (:150-178). Not done: any edit of the draft or of study/analysis.
The needed loader change (U3) and the power question (U4) are the two items that touch the analysis.
