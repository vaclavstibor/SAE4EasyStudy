# Study page redesign: package for the supervisor and the author (2026-12-11)

PROPOSED, NOT APPROVED. Nothing is deployed, nobody has been contacted, no participant exists. The branch is `study-ui-2026-12-11`
(from commit 466c9dd). The step, the state, the SAE, the concept catalogue, the data files and the slider values are unchanged.

## 1. The supervisor's comments, one line each

| # | Comment (translated) | What was done and where to see it |
| --- | --- | --- |
| 1 | 6 items per row, small items, plot on hover, no (i) icon; or 14/12; configurable | Not applied as 6 per row: the author decided (Addendum 17) two complete rows, 20 movies = 2 x 10, from `grid_rows` and `num_recommendations` (12 gives 2 x 6, 14 gives 2 x 7; 5 per row below 900 px, 4 below 640 px). The plot is a popover on hover and on keyboard focus; no (i) icon. See any steering page. |
| 2 | Selection already in the first step; monitoring in the study | Every list, the starting list too, opens with a select step; the selection is logged and has weight 0 in code. Amendment U1. |
| 3 | Simpler, leads step by step; study colours far from the rest | One frame, one sentence, one main button, one control; the colours and type are the tokens of the other pages (`server/static/study.css`). Any steering page. |
| 4 | First step: pick what you like; then the select buttons go | After Continue the posters no longer select; the control opens and the page says so. Select step, then steer step. |
| 5 | Remove "finish this list" or switch it off by default | `allow_finish_early`, default false; the server refuses the route when off. Amendment U2. |
| 6 | One overall goal, not per approach, not "in this part" | `goal_scope` study: asked once, shown as "Your goal". Amendment U3 (the analysis loader must change: see section 3). |
| 7 | Sliders: too much, more space, minimalism | Two columns of slim rows (name, track, five ticks), no numbers; S concepts that were moved go into Previous adjustments. S page. |
| 8 | Show more/less as a scale under the value; low, medium, high matters more than the number | Partly: the scale "Much less / No change / Much more" is printed once per column, not under each slider; a word (A little more, More, Much more, and the same for less) appears in the tile when a slider moves. Values and steps are unchanged. S page. |
| 9 | Send the questionnaire with the link or a ping to the deployment | Not applied: nothing is sent by the build (no contact). The questionnaire is in `qa/questionnaire_review.md` (generated, every word and item) for the author to send. |
| 10 | Same monitoring in the same places; instruction top left or under the items; lead the user; grey out what is not needed | Identical frame in S, T and C (checked by a diff of the markup); the instruction is under the top bar; the control is dimmed and inert in the select step, the posters are closed in the steer step. |
| 11 | Hide applied sliders under a collapsed history and allow changing them | "Previous adjustments", collapsed, in S, T and C: S move or Remove a concept, T remove a request, C remove a mark. Amendments U7 and U10. |
| 12 | Questionnaire: the movies selected during the interaction; one choice of three instead of the 3 x 3 grid | The final page shows the movies selected per block and round (not the final list); best and worst replace the grid (the author chose best and worst: Addendum 17). Amendments U4, U5. |

## 2. Changes that need the author's approval (from `qa/PROTOCOL_AMENDMENTS_ui.md`)

Each is a study key, so the earlier behaviour stays available: `qa/configs/study_s_t_c_legacy_ui.json` has all six at the earlier values.

| Key | Default (new) | Alternative |
| --- | --- | --- |
| `selection_scope` (U1) | every_list: select on every list, weight 0 | legacy: no selection on list 1, weight as configured |
| `allow_finish_early` (U2) | false | true: "Finish with this list" from round 2 |
| `goal_scope` (U3) | study: one goal | block: one goal per approach |
| `final_comparison_format` (U4) | best_worst: two single-choice questions per criterion | ranking: the pre-registered 3 x 3 grid |
| `grid_rows` (U6) | 2 (20 movies = 2 x 10) | 1 to 4 rows; the count must be a multiple of the rows |
| `click_history_editable` (U7) | true | false: earlier marks cannot be changed |

Not configurable, listed for approval: U5 (the recall aid shows the selected movies), U8 (new event fields, completeness rules version 4), U9
(intro wording and time), U10 (the page description of draft lines :150-178: frame, hint removed, slider numbers hidden, editable history in S and T).
Three consequences the author should read before approving: (1) `final_liked_*` keeps its meaning (the last confirmation) but now includes the list-1
picks, so exclusion 5 fires less; (2) the starting list is the same in all blocks, so list-1 picks and the "Round 1" recall items say nothing about the
interface; (3) removing one mark in C changes that request's direction and keeps a full step, it is not the same as taking a request out in T.
Deploy note: a stored study without the six keys gets the new defaults; pin any study that already holds data to the legacy values.

## 3. Where to look

- Questionnaire (every word and item, both comparison formats): `qa/questionnaire_review.md` (regenerate: `python qa/export_questionnaire.py`).
- Screenshots: `qa/screenshots/study_ui/` (git-ignored; taken by hand on the Mac, names in `qa/MAC_COMMANDS_study_ui.md`, section 5). Not yet taken.
- Walk-through, browser-only checks, preview, what must not be done: `qa/MAC_COMMANDS_study_ui.md`.
- Analysis code that must change before any analysis (not done here, read-only): the loader reads `goal-text` per block, so with the one study goal the
  goal exclusion and the goal-reuse measure silently never fire; counts of marks must skip `trigger` "history"; power part C assumes a ranking, not two choices.

## 4. Test results

Container (no torch, no browser): 1004 passed, 10 failed, 10 skipped. Baseline at 466c9dd: 896 passed, 12 failed, 10 skipped. All 10 failures also failed
at the baseline (they need torch or cinemagoer); no new failure; 2 baseline failures pass now (`qa/ui_redesign_container_tests.txt`). `node --check` passes on
every inline script of 54 rendered pages; jsdom flows of S, T and C pass (12 checks). Not run: Mac tests, the real simulation, any browser.

## 5. Remaining blockers and open points

- Nothing was rendered in a browser. Heights, the grid at 10, 12 and 14 columns, tick alignment, focus order, dimming and the popover are unverified
  (`qa/MAC_COMMANDS_study_ui.md`, section 6).
- `qa/simulate_study.py` and `qa/walkthrough.py` still follow the earlier protocol (approval from list 2, one goal per block, ranking answers). They run
  only with the legacy config; they must be adapted to the redesign before they can check it.
- A reload rebuilds the starting list and resets S and C (history empty, steering state cleared) while T keeps its requests. This is the earlier
  behaviour (the page build resets the state); it is an unequal restore for one edge case. Author's decision, see the report.
- The top bar shows the approach name; the mock-up shows the study title. Author's decision.
- 20 tab stops (S, T) or 60 (C) before the control in the select step; the skip link ("Skip to the next action") covers it. A roving tab index was not built.
- The researcher form still offers "Example requests" and "History panel"; both are labelled as having no effect since 2026-12-11.
- No cross-browser check; the screenshots are not taken; the analysis loader and power run are not changed (section 3).
