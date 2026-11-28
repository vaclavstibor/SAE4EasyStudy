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

Expected last line: `SIMULATION CHECK: PASS (22 of 22 criteria passed)`. Criterion 5h must read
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

## 4. Five minutes by hand (what only a person with the real models can judge)

Open the study's join link from `/administration` in a normal browser window, and once more in a small window
(about 1366 x 650). In every condition the button "Get Recommendations" must stay on screen.

- **Sliders.** Move two sliders, press Get Recommendations. The line above the new list names both; the two sliders
  sit at the top of the panel under "Concepts you moved (they act now)", above 16 new ones. Double-click one of them:
  it goes back to 0. Search `heist`: "3 concepts found". Search `war`: "8 concepts found", none of them a
  "heartwarming" one.
- **Text.** Under the box there is a hint and "Press Enter to apply.", and no example requests. Type "less
  violence, more feel-good comedy", press Enter: the bars appear, the footer says one change waits. After Get
  Recommendations the line above the list quotes the request and the bars stay in the panel.
- **Clicks.** Mark two movies "More like this" and one "Less like this": the buttons turn teal and amber, a selected
  poster stays green. After Get Recommendations the line above the list counts the marks.
- **A round without any change** (press Get Recommendations at once): the list is there, full width, under the note
  "Nothing was changed in this round ...".
- **Last page.** Each approach shows "You steered by ..."; the ranking buttons are large; giving "1st" twice in one
  question clears the earlier one.
- Does anything feel slow or jump while the list loads? The container has no model latency, so only you can see this.

Screenshots of anything odd to `qa/screenshots/manual_ui_<what>.png`.

## 5. When all is green

Tell me. I merge the branch into `study-2026` (fast-forward, nothing is pushed) and take the interface screenshots
for the thesis while the server of step 3 is still running. Before the pilot, as before:

```bash
cd SAE4EasyStudy
rm -rf qa/sim qa/sim3
rm -f server/instance/qa_walk3.sqlite*
```
