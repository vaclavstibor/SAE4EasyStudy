# Three-way study (S, T, C): commands for the author's Mac (2026-11-26)

Since 2026-11-28 the three-way config sets `"slider_pool": "not_mixed"` (S offers only the 224 clear sliders): run
`qa/MAC_COMMANDS_pool.md` as well. The simulation check has one criterion more (5h, the slider pool), so the
expected lines below are now 21 of 21 (two-way) and 22 of 22 (three-way).

Branch `study-2026`, run from `SAE4EasyStudy/`. Logs go to `qa/*.log` (gitignored, readable from the container),
the simulations to `qa/sim/` and `qa/sim3/` (gitignored: separate test databases, exports, ID maps), screenshots to
`qa/screenshots/`. Nothing here touches a study database. Send me the logs and the screenshot folders.

What is new since `qa/MAC_COMMANDS_sim.md`: condition C (clicks: "More like this" / "Less like this" under every
poster), selection weight 0 in S, T and C, the note after a round without change, the three-way config
`qa/configs/study_s_t_c.json`, the final page that ranks the three approaches, N-32 (the export without free
text no longer carries the request's clauses), and on every list after a request `replaced_share` (R11: the share
of the list not in `list_without_step`, the list the same request gives without the round's change; one extra list
request per round that changed something).

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
./scripts/test.sh -q 2>&1 | tee qa/pytest_threeway.log
cd .. && ./SAE4EasyStudy/server/.venv39/bin/python -m pytest -q study/analysis/tests 2>&1 | tee SAE4EasyStudy/qa/pytest_analysis_threeway.log && cd SAE4EasyStudy
```

Expected: everything passes, except possibly the old `test_blending.py` failures of 11-18 (they predate this work).
In the container (no torch) 448 pass; the 12 that fail there need torch and must pass here.

## 2. Simulations (no server; the stubbed ones take about 1 min each, the real ones 10 to 40 min)

The stubbed runs (`--fake-recommender`) passed in the container: two-way 20 of 20, three-way 21 of 21 criteria.
Run them here too (the Mac's Python 3.9), then the real ones (torch, the models, Qwen3 for T and for C's bars).

```bash
cd SAE4EasyStudy
# two-way (regression: the approved S vs T study still works)
./server/.venv39/bin/python qa/simulate_study.py --fake-recommender 2>&1 | tee qa/sim_run_fake.log
./server/.venv39/bin/python qa/check_simulation.py 2>&1 | tee qa/sim_check_fake.log
# three-way, stubbed
./server/.venv39/bin/python qa/simulate_study.py --fake-recommender --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run_fake.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_fake.log
# three-way, real (the C step and its bars use the text-bridge artifact, so Qwen3 must be the encoder)
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check.log
# session length from the step counts (both studies, the same assumed seconds per step)
./server/.venv39/bin/python qa/estimate_session_time.py qa/sim qa/sim3 2>&1 | tee qa/session_time.log
```

Expected last lines: `SIMULATION CHECK: PASS (21 of 21 criteria passed)` (two-way) and
`SIMULATION CHECK: PASS (22 of 22 criteria passed)` (three-way; both with 5h since 11-28). The three-way check also runs the analysis
agent's loader (`study/analysis/threeway.py`) on the export; if that file changed since 11-26 and criterion 6 fails,
send the log (it is then a naming question between app and analysis, see `study/analysis/FIELDS_threeway.md`).
`qa/session_time.log`: in the container the three-way session came out at about 29 min (band 22-38), the two-way
at about 21 min under the same assumptions. The intro and the consent page say "about 30 to 35 minutes"
(orchestrator 11-27).

## 3. Walkthrough of the three conditions with screenshots (about 15 min)

Terminal 1 (a separate test database):

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa_walk3.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server_threeway.log
```

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`:

```bash
cd SAE4EasyStudy
# direct entry
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c.json --check-events --out qa/screenshots/threeway_direct 2>&1 | tee qa/walkthrough_threeway_direct.log
# Prolific entry (the redirect with the completion code at the end)
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c.json --check-events --out qa/screenshots/threeway_prolific \
  --prolific-pid 5a9d64f5f6dfdd0001eaa73d --prolific-code WALKC0DE 2>&1 | tee qa/walkthrough_threeway_prolific.log
```

Each walk ends with `[qa] done: {...}`; `issues` should be 0 and the log should say `event export check: OK`.
What the walk checks now, beyond the two-way walk:
- C (the block whose page has the bars `#example-bars`): the mark buttons are disabled until "I'm done with the
  selection"; every card has both buttons; instructions name the marks and the bars; no slider, text box or search;
  2 x "More like this" + 1 x "Less like this": three cards show a mark, the selection did not change, the bars equal
  the server's answer (label and sign), the count line reads `2 “more like this”, 1 “less like this”`; the same
  button again removes a mark and undo brings it back; after Get Recommendations no card is marked and the bars stay.
- Every block: round 1 changes something, so no note; round 2 changes nothing, so the note `Nothing was changed in
  this round ...` shows; no new list repeats a movie of the block.
- Final page: the recall aid shows 3 blocks; the ranking rows are in the fixed order A, B, C (not the block order); a tie (1st
  twice) is cleared by the page; the rankings are submitted and the export maps them back (`rank_conditions`,
  `rank_pairwise`, `label_to_condition`); `example-mark` / `example-steering-applied` / `no_steering` counts match, and every list after a request
  carries `replaced_share` (R11), equal to the share of the list not in its `list_without_step`.

Screenshots to look at first (per width): `*_it1_marks_*`, `*_it1_undo_mark_*`, `*_no_change_*`,
`*final_ranking_tie_cleared_*`, `*final_ranking_*`, and the C block's `*_it1_initial_*` (the two buttons under each
poster at 1280 and 1920).

## 4. Two minutes by hand

With the server of step 3 running: open the study's join link (from `/administration`), go to the C block (or use
"Preview ..." for the C approach on the results page) and try: mark a movie "More like this", click the same button
again (the mark goes), click the poster (it is selected, the mark is not), press Get Recommendations without any mark
in round 2 (the note appears). Screenshot to `qa/screenshots/manual_c_<what>.png`.

## 5. Before the pilot

```bash
cd SAE4EasyStudy
rm -rf qa/sim qa/sim3
rm -f server/instance/qa_walk3.sqlite*
```
