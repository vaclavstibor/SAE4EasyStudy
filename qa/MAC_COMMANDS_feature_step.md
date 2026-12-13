# SAE feature step: the one acceptance file for the author's Mac (rewritten 2026-12-10)

Branch `feature-step-2026-12-10`. Study config: `qa/configs/study_s_t_c_feature.json` (approved by the author on 2026-12-10:
SAE feature step for sliders, one common step length 0.1322625, one step from the state; not frozen: this Mac test, the dates,
recruitment and ethics are open). Nothing here touches a study database. Every block starts with a `cd` to the application, because the Mac shell (zsh) does not treat `#` as a comment: never paste a comment after a command.
Logs go to `qa/*.log` and pictures to `qa/screenshots/` (git-ignored, readable from the container).
Power plus `caffeinate -s` in a spare terminal.

Notation: u = 0.1322625, the step of one slider at position 1, of one clause, of one click request. A slider at position p
gives a step of length p u. In the logs: `norms.delta_h` of the `debug.unit_effect` record is the step length,
`step_zero: true` means no step; the "Steps" page of a participant (administration, "Results", "Steps") shows `step norm`
for text and clicks and `replaced_share` for every list.

## (i) Checkout and environment

Sections (i) to (viii) are the acceptance of 2026-12-10 on the branch `feature-step-2026-12-10`. For the newest state (branch `preview-2026-12-12`) use `git fetch origin` and `git checkout --detach origin/preview-2026-12-12` instead of the checkout below (section 0 of `qa/RAILWAY_PREVIEW.md`).

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
git status --short --untracked-files=no
git checkout --detach feature-step-2026-12-10
git log -1 --format='%h %s' | tee qa/feature_step_commit.log
./server/.venv39/bin/python -c "import torch, numpy; print('torch', torch.__version__)"
```

## (ii) Full test suite

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
./scripts/test.sh -q 2>&1 | tee qa/pytest_feature_step.log
tail -1 qa/pytest_feature_step.log
```

Expected: `0 failed`, no error, about 922 passed (the container's 896, the 12 below, the 14 of `test_blending.py`), at most 10 skipped
(6 in `test_slider_pool.py` when the registry data files are absent, 3 that need the thesis repo's `bench-taste` beside the app,
1 in `test_unit_effect.py` that needs torch and so should NOT skip here). Any failure is a stop: send the log.

The 12 tests that fail in the container (no torch, no database file); all are in
`tests/plugins/steering/test_steering_actions_and_security.py`, and all must pass here:

| # | test | what it checks | cause in the container |
|---|------|----------------|------------------------|
| 1 | `test_reset_writes_one_audit_row_and_clears_session` | the reset route writes one audit row and clears the session | torch (`engine.py` imports it): 500 |
| 2 | `test_reset_without_participation_returns_ok_and_writes_no_rows` | reset with no participation answers ok, no rows | torch: 500 |
| 3 | `test_record_movie_feedback_routes_column_b_to_approach_1` | a like on column B lands in approach run 1 | NOT torch: `IMDbDataAccessError ... 'cinemagoer.db'` |
| 4 | `test_parse_text_steering_no_match_returns_graceful_message` | text with no concept does not crash | torch (`text_grounded` imports `sae_recommender`): 500 |
| 5 | `test_steering_suggestions_come_from_the_participants_profile` | suggestions follow the profile (legacy strategies) | torch: ImportError at monkeypatch |
| 6 | `test_parse_text_steering_grounds_text_on_concept_sliders_for_latent_share` | text grounding, legacy strategy | torch |
| 7-9 | `test_steering_suggestions_preview_with_the_additive_edit[None-None-3.7]`, `[4.2-None-4.2]`, `[4.2-5.0-5.0]` | preview of the additive edit, legacy strategy | torch |
| 10 | `test_parse_text_steering_grounds_text_for_latent_additive` | text grounding, legacy strategy | torch |
| 11-12 | `test_parse_text_steering_grounds_with_the_approachs_text_evidence[0-t2]`, `[1-t1]` | text evidence of the approach, legacy strategies | torch |

How to tell which cause on the Mac: `grep -B2 -A12 "<test name>" qa/pytest_feature_step.log`. A traceback that ends in
`No module named 'torch'` means the wrong Python (use `./server/.venv39/bin/python`, which `scripts/test.sh` does).
A traceback that ends in `SQLite database does not exist ... 'cinemagoer.db'` is test 3: cinemagoer needs its local database
file in the folder pytest runs from (`qa/README.md`: cinemagoer leaves a `cinemagoer.db` in the working folder). What to do if
one fails: tests 1, 2, 4: a real failure of the reset or text route, stop and send the log. Test 3: run
`ls cinemagoer.db`; if the file is missing, run the one test from a folder that has it (`cd qa/scratch && ../../server/.venv39/bin/python -m pytest ../../tests/plugins/steering/test_steering_actions_and_security.py::test_record_movie_feedback_routes_column_b_to_approach_1 -q`, `qa/scratch` created by hand) and send both logs; it is not about steering. Tests 5 to 12 test the legacy strategies
(latent-share, latent-additive, latent-centroid), not the study's strategy; they never ran on this branch, so a failure there is
news: send the log.

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
./server/.venv39/bin/python -m pytest tests/plugins/steering/test_blending.py -q 2>&1 | tee qa/pytest_blending_feature_step.log
```

Expected: 14 passed (the file imports torch, so it never runs in the container).
The stale-lock test `tests/platform/test_file_db_flow.py::test_stale_lock_on_sessions_fails_fast_and_visibly` had a bound with no
margin (3 s for a request that costs about 3 s); the bound is now 8 s (16 busy timeouts of 0.5 s). If it fails here the
request really hung: stop.

## (iii) The new three-round tests

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
./server/.venv39/bin/python -m pytest -q tests/plugins/steering/test_three_rounds.py tests/plugins/steering/test_feature_step.py \
  tests/platform/test_eventlog_tabs_and_stale_work_file.py 2>&1 | tee qa/pytest_three_rounds.log
```

Expected: 14 + 28 + 4 = 46 passed. `test_three_rounds.py` drives the real step functions over three rounds for S, T and C
(length, order of moves, back to zero, less, several controls, repeated clause, reset of the requests and marks, same state same step).

## (iv) Hand test: three rounds in S, T and C

Start the server and take the join link from step (v) (its log prints `[qa] created study id=... join=<link>`): run step (v)
first, then open that link in a normal browser window as three participants P1, P2, P3 (the same five elicitation movies in
each; selection weight is 0, so the picks fix the user vector and only the steering changes the lists). The order of the
approaches is random: do the block that shows sliders as S, the text box as T, the poster buttons as C.
Read the step of each round from the server log:
`grep unit_effect qa/server_feature_step.log | tail -3` (field `norms.delta_h`), or from the participant's "Steps" page.

Same state, same step: the state is the slider positions, the clauses in force with their counts and the click requests in force. The same state gives the same step vector and the same ranking, however it was reached; only the movies already shown (which every list leaves out) differ, and they cut the page without changing the order of the movies that remain.

Fact from the code: every list leaves out every movie already shown in the block. So "back to zero" does NOT bring the first list
back: it gives the unsteered ranking without the movies shown before, with `step_zero: true` and `replaced_share 0.0`.
The first list itself is only restored by the step being zero, not by the movies.

| who | round 1 (press, then Get Recommendations) | round 2 | round 3 | must be seen |
|-----|-------------------------------------------|---------|---------|--------------|
| P1 S | slider A to +0.25 | slider A to +0.50, slider B to -0.50 | A to 0 and B to 0 | `delta_h` 0.0331 (u/4), then 0.0661 (u/2: the strongest part, A at 0.5, not the sum); R3: `step_zero: true`, `replaced_share 0.0`, no concept raised |
| P1 T | "more slow science fiction" | "less romance" (two chips) | remove both chips with their x, Get | `step norm` 0.1323, 0.1323 (two clauses, ONE step); R3: no step, `replaced_share 0.0` |
| P1 C | plus on movie M1 | plus on M2, minus on M3 | mark M4, press the same mark again to take it back (a mark button toggles; if it does not, skip this cell), Get | `step norm` 0.1323 in all three rounds, never 0.2646 or 0.3968; R2 log has `action_scale` below 1 |
| P2 S | slider B to -0.50 ("less") | slider A to +0.50 | nothing | R1: `delta_h` 0.0661 and the list moves away from B; R2: `delta_h` 0.0661 and the unit_effect `by_concept` equal to P1's round 2 (same final positions A +0.5, B -0.5 in another order: compare the record, not the list, because shown movies are left out) |
| P2 T | "less slow science fiction" | the same sentence again (chip shows x2) | "more slow science fiction" | `step norm` 0.1323 in all three rounds: R2 the chip shows x2 and the norm stays 0.1323 (a repeated clause is a relative weight, not a longer step); R3 "more" took one count back, the chip shows no count; R1 moves the list away from the genre |
| P2 C | minus on M1, then press it again to remove it, Get | minus on M2 | minus on M3 | R1: no step (`replaced_share 0.0`); R2, R3: `step norm` 0.1323 and the lists move away from the marked movies |
| P3 S | A to +0.50 | press "Reset all controls", Get | nothing | R2: sliders back at 0, `step_zero: true` |
| P3 T | "more slow science fiction" | "Reset all controls", Get | nothing | R2: chips gone, no step |
| P3 C | plus on M1 | "Reset all controls", Get | nothing | R2: marks gone, no step |

Also look at: the slider moved to 0.25 must change the list less than the move to 0.50 (a small move is a small change, not the
full step); P1 S round 2 must read the same `delta_h` as a single full slider at 0.5. Write what you saw in `qa/feature_step_hand.log`
(plain text, one line per cell of the table: seen / not seen, the `delta_h` or `step norm` read).
Any `delta_h` or `step norm` that differs from the table by more than 0.001, or a step in a "no step" cell, is a stop.

## (v) The walkthrough with the event check

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
DATABASE_URL=sqlite:///qa_feature_step.sqlite STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B PORT=5055 \
  ./scripts/run-dev.sh 2>&1 | tee qa/server_feature_step.log
```

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c_feature.json --check-events --two-tabs \
  --out qa/screenshots/feature_step_walk 2>&1 | tee qa/walkthrough_feature_step.log
grep -E "created study|event export check|done:" qa/walkthrough_feature_step.log
```

Expected: `[qa] created study id=... join=...` (the link for step (iv)), `[qa] event export check: OK` (this is the completeness
check: per-type counts, gap-free `seq`, unique `event_id`, nothing replayed, completeness true), and
`[qa] done: {'issues': 0, ...}`. Any issue line is a stop. Then the stored verdict of the study:
`DATABASE_URL=sqlite:///qa_feature_step.sqlite ./server/.venv39/bin/python -m server.scripts.eventlog completeness --guid <guid> --recheck`
prints one line per participation and ends `N participations, 0 incomplete` (the guid is in the study's join link).

## (vi) Event log: outbox replay and two tabs

Two tabs at once: the `--two-tabs` of step (v) already clicks in two tabs together; the export check proves no loss and no
duplicate. By hand once more: open the join link of a new participant in two tabs, press the poster hearts in both tabs quickly
and alternately for 30 seconds, finish, then run the completeness line above: `0 incomplete`.

Outbox replay (a fault on the database while events arrive):

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
DATABASE_URL=sqlite:///qa_feature_step.sqlite ./server/.venv39/bin/python -m server.scripts.eventlog status | tee qa/eventlog_status_before.log
sqlite3 server/instance/qa_feature_step.sqlite "BEGIN IMMEDIATE;" ".shell sleep 25"
```

(the path of the sqlite file is the one `DATABASE_URL` resolves to; `ls server/instance/*.sqlite` shows it.) During the 25 seconds
click hearts in a participant tab, then wait for the command to end. Then:

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
DATABASE_URL=sqlite:///qa_feature_step.sqlite ./server/.venv39/bin/python -m server.scripts.eventlog status | tee qa/eventlog_status_locked.log
DATABASE_URL=sqlite:///qa_feature_step.sqlite ./server/.venv39/bin/python -m server.scripts.eventlog replay | tee qa/eventlog_replay.log
```

Expected: `status` shows a backlog above 0 right after the lock; `replay` prints a line with `"inserted"` equal to that backlog and
`"kept": 0`; a second `replay` prints all zeros; the participant's page never showed an error. If the page showed an error or
the backlog stayed above 0 after the replay: stop. (The same fault is tested without the Mac in
`tests/platform/test_eventlog_core.py` and `test_file_db_flow.py`; the stale work file of a crashed replay and two tabs are
tested in `tests/platform/test_eventlog_tabs_and_stale_work_file.py`.)

## (vii) Screenshots

One window size for all: 1440 x 900, light skin (the study default), the study of step (v). Save under `qa/screenshots/feature_step/`
(Shift-Cmd-4 then Space, click the window; rename the files):

```
start_page.png          the study start page
goal_page.png           the goal page (branch 2026-12-10 only; on preview-2026-12-12 the goal step is off, skip it)
S_r1_start.png          S, round 1, nothing moved
S_r1_changes_waiting.png  S, round 1 with one slider at +0.60 and one at -0.40, before Get Recommendations
S_r2_locked.png         S, round 2, the controls locked while the list loads
S_r2_confirmed_changes_waiting.png  S, round 2 after the first list, new changes waiting
S_final_list.png        S, the final list
T_reading.png           T, the sentence being read
T_chips_counts.png      T, request chips with a count of 2 and a negative chip
T_nomatch.png           T, a sentence with no match ("zzzz qqqq")
C_r2_marks.png          C, round 2 with plus and minus marks
C_ghost_bars.png        C, the read-only bars of the step
finish_early_confirm.png  the "Finish with this list" confirmation
```

## (viii) What to send back

`qa/feature_step_commit.log`, `qa/pytest_feature_step.log`, `qa/pytest_blending_feature_step.log`, `qa/pytest_three_rounds.log`,
`qa/feature_step_hand.log`, `qa/server_feature_step.log`, `qa/walkthrough_feature_step.log`,
`qa/eventlog_status_before.log`, `qa/eventlog_status_locked.log`, `qa/eventlog_replay.log`, the folder
`qa/screenshots/feature_step/`, and the completeness line of step (v). Do not send the sqlite file.

## (ix) Retake of the figure of the three interfaces (2026-12-13)

Why: the layout of the steering page changed (456 feature names, whole movie titles, no goal line), so the three panels of the
thesis figure are taken again. The study configuration is `qa/configs/study_s_t_c_feature.json` (456 features, no goal step).
Nothing in the app is changed; the walk adds one new study and two test participations to the database you start it on.

Requirements: the app checked out at the newest branch state (section 0 of `qa/RAILWAY_PREVIEW.md`), the Playwright
environment of the walkthrough (`qa/README.md`), and the dataset complete (poster count 8328, same section). Use a separate
test database, never a study database.

1. Start the app and leave the terminal running (it needs the real models and the text encoder, so the first text request is slow):

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
DATABASE_URL=sqlite:///qa_figure.sqlite STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B PORT=5055 ./scripts/run-dev.sh
```

2. In a second terminal, one command block makes all screenshots. It creates the study, walks once at a window of
   1440 x 680 (sliders and clicks) and once at 1440 x 900 (text, with the bars in view), through all three approaches. It takes
   some minutes; `QA_SIGNUP=1` creates the walkthrough's administrator account on the first run and is harmless later.

```bash
cd ~/Downloads/diploma-thesis
mkdir -p qa/screenshots/fig_interfaces
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 ./SAE4EasyStudy/server/.venv39/bin/python scripts/write/fig_interfaces_walk.py http://localhost:5055 qa/screenshots/fig_interfaces 2>&1 | tee qa/fig_interfaces_walk.log
```

3. Check the result (the number of issues must be 0, and the two folders must hold the three files below):

```bash
cd ~/Downloads/diploma-thesis
grep -E "done:|join link|picked" qa/fig_interfaces_walk.log
ls qa/screenshots/fig_interfaces/h680/*-it1-sliders_1440.png qa/screenshots/fig_interfaces/h680/*-it1-marks_1440.png qa/screenshots/fig_interfaces/h900/*-it1-text2_1440.png
```

The pictures are written under `qa/screenshots/fig_interfaces/h680/` and `.../h900/` of the thesis repository (the same
folder as `/workspaces/diploma-thesis/qa/screenshots/fig_interfaces/` in the container, so they can be read there). The file
names carry the approach label, so each of the three names above matches one file per approach: the sliders file belongs to
the block that has sliders, the text file to the block with the text box, the marks file to the block with the poster buttons.
If a glob matches more than one file, take the one whose page shows that control. The marks file shows two "More like this" and
one "Less like this" mark; the text file is the second request of the text block.

4. Cutting the panels waits until the author has looked at the screenshots and chosen the crop boxes (the old boxes fit the old
   layout). `scripts/write/fig_interfaces.py` takes the three files and, optionally, a box `--sliders L,T,R,B`, `--text L,T,R,B`,
   `--clicks L,T,R,B` in screenshot pixels; without a box it uses the old values.

If the walk stops with "server not reachable", the app of step 1 is not running on port 5055. If it stops with "admin login
failed", add `QA_SIGNUP=1` (already in the block) or use the account of an earlier run. The study page layout of the experimental
catalogue (the mark after a name) is not part of this figure.
