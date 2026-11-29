# UI fix and slider pool: the one check on the author's Mac (2026-11-28)

This sheet replaces `qa/MAC_COMMANDS_pool.md` (its checks are included here). Branch `ui-fix-2026-11-28` = `study-2026`
plus three commits (51c313e, 5a4fc97, 4bba4b8); the working folder is already on it. Run from `SAE4EasyStudy/`.
Logs go to `qa/*.log` (git-ignored, readable from the container). Nothing here touches a study database.
Before you start: power plus `caffeinate -s` in a spare terminal.

What the container has already shown (stubbed recommender, no torch): 492 tests pass; the stubbed three-way simulation
passes 22 of 22; 727 layout checks; the walkthrough passes on both entry channels with `event export check: OK`; the
logged events are the same as before the fix. What only the Mac can show is listed in section 4.

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
git branch --show-current          # ui-fix-2026-11-28
./scripts/test.sh -q 2>&1 | tee qa/pytest_ui.log
```

Expected: everything passes, apart from the old `test_blending.py` failures of 11-18 if they are still there.

## 2. Real three-way simulation (10 to 40 min, no server)

```bash
cd SAE4EasyStudy
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py \
  --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run_ui.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_ui.log
grep -c "refused" qa/sim3_run_ui.log   # must print 0
```

Expected last line: `SIMULATION CHECK: PASS (24 of 24 criteria passed)` (since the export fixes of 2026-11-28: criterion 9a,
every block's `final_liked_count` is the selection confirmed last, the final list's included, and 9b, the order stored
at the start is the participant's order; the two-way check passes 23 of 23). Criterion 5h must read
`outside the not_mixed pool of 224: shown 0, moved 0`, with far more than 16 distinct sliders shown.

## 3. The app, and the walkthrough on both entry channels (about 15 min)

Terminal 1 (a separate test database). **Leave it running afterwards**: I then look at the real pages from the
container and take the screenshots for the thesis.

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa_walk3.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server_ui.log
```

`run-dev.sh` sets `EASYSTUDY_ALLOW_SIGNUP=1` (since 2026-11-28 sign-up is otherwise closed once the database has an
account), so `QA_SIGNUP=1` below still signs up `qa@example.com`. The administration lists only the studies of the
account that is logged in (an administrator sees all): to see the walkthrough's studies log in as `qa@example.com`
(password `qa-walkthrough`), or make your own account an administrator of this database first:
`DATABASE_URL=sqlite:///qa_walk3.sqlite ./server/.venv39/bin/python -m server.scripts.make_admin --list` shows the
accounts, and the same command with your e-mail instead of `--list` makes that account an administrator.

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`:

```bash
cd SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c.json --check-events --out qa/screenshots/ui_direct 2>&1 | tee qa/walkthrough_ui_direct.log
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c.json --check-events --out qa/screenshots/ui_prolific \
  --prolific-pid 5a9d64f5f6dfdd0001eaa73d --prolific-code WALKC0DE 2>&1 | tee qa/walkthrough_ui_prolific.log
grep -E "Slider pool|refused" qa/server_ui.log
```

Expected: each walk ends with `[qa] done: {'issues': 0, ...}` and the log says `event export check: OK`; the server
log has `Slider pool not_mixed: 224 concepts ...` and no `refused`.

## 4. By hand, after the rebuild of 2026-11-28 (the pages now follow the approved mockups)

Restart the server of step 3 first (stop it, start it with the same command): page templates are read once at start.

**Create the study yourself.** Open `http://localhost:5055/administration`, press "Create study" on the SAE steering
row. "Three-way interface study: sliders, text, clicks" is already chosen; type a study name, press "Create Study".
Back on the administration page the study appears under its name; when it says Active, open its participant link.
(The administration and the form work but still have the old look; they are rebuilt next.)

**Walk through it** in a normal window, and once more in a small one (about 1366 x 650). What to look for:
- Every page has the slim top bar; no page has the old coloured header.
- Steering page: all 20 posters fit a normal window (seven per row); "I'm done with the selection" is at the top of
  the list; the right panel holds the control and "Get Recommendations", which stays on screen at every size.
- Sliders: move two, press Get Recommendations. Under the Step 1 heading it says "This list follows" with both
  names; the two sliders head the panel under "Concepts you moved (they act now)". Search `heist`: 3 concepts found;
  `war`: 8, none of them a "heartwarming" one.
- Text: a hint and "Press Enter to apply." under the box, no example requests. Type "less violence, more feel-good
  comedy", press Enter: the bars appear; after Get Recommendations the request is quoted under the Step 1 heading.
- Clicks: mark two movies "More like this" and one "Less like this" (teal and amber; a selected poster has a green
  ring and a tick).
- A round without any change: the list is there, with the note "Nothing was changed in this round ..." above it.
- Last page: each approach says "You steered by ..."; giving "1st" twice in one question clears the earlier one.
- Anything slow, jumping or unclear while a list loads: only you can see this, the container has no model latency.

Screenshots of anything odd to `qa/screenshots/manual_ui_<what>.png`, or just tell me the page and what is wrong.

**The dashboard** (new on 2026-11-28/29). On the administration page press "Results" on the study you walked through:
- the four figures at the top count you as finished (or as in the study right now while you are still in it; open the
  dashboard in a second window during a walk and watch the row "In the study right now" follow you every 15 seconds);
- "Steps" on a row, or on a participant in the Participants tab, opens that participant's page: every step in order
  (each pick, each list, each selection, each slider move with its value, each request with the concepts it moved,
  each mark, each questionnaire). Check that it tells what you really did;
- "Use of the approaches" shows what was done per approach; the Questionnaires tab shows only who answered while the
  study is open. Press "Close study" (it asks once): the answers appear, and the participant link now says the study
  is closed; "Reopen study" brings it back;
- "Downloads" holds the five downloads; "Export anonymised (ZIP)" is the one the analysis reads.
If your account does not see the walkthrough's studies, make it an administrator (step 3 says how).

**One test to re-run** (it needs torch, so it cannot run in the container):

```bash
cd SAE4EasyStudy
./server/.venv39/bin/python -m pytest tests/plugins/steering/test_blending.py -q 2>&1 | tee qa/pytest_blending.log
```

Expected: all pass (the four failures of the earlier run came from a stale test stub, now fixed).

## 5. When all is green

Tell me. I merge the branch into `study-2026` (fast-forward, nothing is pushed) and take the interface screenshots
for the thesis while the server of step 3 is still running. Before the pilot, as before:

```bash
cd SAE4EasyStudy
rm -rf qa/sim qa/sim3
rm -f server/instance/qa_walk3.sqlite*
```
