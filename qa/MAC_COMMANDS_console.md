# The console steering page: what to run on the Mac, and what only a person can judge (2026-12-03)

Branch `console-2026-12-02` (on `ui-items-2026-12-01`: five packages (skeleton and skins, locked and finished states, condition S,
conditions T and C, qa and sheet), two fix rounds after four reviews, and one follow-up: every window wider than 1330 px shows all 16 concepts). Run from `SAE4EasyStudy/` on the branch. Logs go to `qa/*.log` (git-ignored, readable from the
container); pictures to `qa/screenshots/`. Nothing here touches a real study's database. Before you start: power plus
`caffeinate -s` in a spare terminal.

What the container has already shown (stubbed recommender, no torch, Chromium 1.65): the test suite (the 12 torch-only failures of the
baseline are the only ones left; they need this Mac), `ui_inprocess.py --check`, the layout sweep over 40 windows in both skins, the
walkthrough on both entry channels with `event export check: OK`, `--early-finish all`, the stubbed three-way simulation 27 of 27, and
that the logged events are the same as on the page before (see `CLICK_LOG_CHANGES.md` in the container's build folder, which lists the
four controls that are new in the automatic click log). What only the Mac can show is in section 5.

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
git branch --show-current          # console-2026-12-02
./scripts/test.sh -q 2>&1 | tee qa/pytest_console.log
```

Expected: everything passes, including `test_blending.py` and the 12 tests that need torch (the container cannot run those).

## 2. Real three-way simulation (10 to 40 min, no server)

```bash
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py \
  --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run_console.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_console.log
grep -c "refused" qa/sim3_run_console.log   # must print 0
```

Expected last line: `SIMULATION CHECK: PASS (27 of 27 criteria passed)`. The simulation does not open the page; it checks that the
server side (what the page sends and what is stored) is unchanged.

## 3. The page checks on the Mac's own Chromium and fonts (in-process, stubbed lists; 10 to 25 min)

The layout checks run the app inside the script, so they need no server. On the Mac they test macOS font rendering (Inter is served from
the app's static folder, but the Mac's line breaking can differ from the container's).

```bash
cd SAE4EasyStudy
./server/.venv39/bin/python qa/ui_inprocess.py --check --order s,t,c --out qa/screenshots/console_ui 2>&1 | tee qa/ui_console.log
./server/.venv39/bin/python qa/ui_inprocess.py --check --order s,t,c --skin dark --out qa/screenshots/console_ui_dark 2>&1 | tee qa/ui_console_dark.log
./server/.venv39/bin/python qa/console_layout_check.py --out qa/screenshots/console_layout 2>&1 | tee qa/console_layout.log
```

Expected: `[ui] checks: ... 0 failed` twice and `console layout check: ... 0 failed`. (The layout check is a sweep of 40 windows,
both skins, S, T and C, a device-pixel-ratio 2 run, and the windows under the study's minimum; about 35 min on a laptop. `--quick` runs
only the five study windows.) Pictures of the page next to the approved mock-up:

```bash
./server/.venv39/bin/python qa/console_shots.py --cond all --skin light --out qa/screenshots/console_shots_light --probe qa/console_probe.js
./server/.venv39/bin/python qa/compare_console.py --app qa/screenshots/console_shots_light --skin light \
  --mock ../design/stage2 --out qa/screenshots/console_compare     # --mock: the folder of the mock-up (see the container's design/stage2)
```

`console_compare/boxes_light.txt` lists every state where a poster row, the console top or the main button is more than 2 px from
the mock-up; `pairs_light/` has the page above the mock-up's picture.

## 4. The app, and the walkthrough on both entry channels, in both looks (about 20 min)

Terminal 1 (a separate test database); leave it running afterwards:

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa_walk_console.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server_console.log
```

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`:

```bash
cd SAE4EasyStudy
export QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1
for SKIN in light dark; do
  ./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 --config qa/configs/study_s_t_c.json \
    --check-events --skin $SKIN --out qa/screenshots/console_direct_$SKIN 2>&1 | tee qa/walkthrough_console_direct_$SKIN.log
  ./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 --config qa/configs/study_s_t_c.json \
    --check-events --skin $SKIN --out qa/screenshots/console_prolific_$SKIN \
    --prolific-pid 5a9d64f5f6dfdd0001eaa73d --prolific-code WALKC0DE 2>&1 | tee qa/walkthrough_console_prolific_$SKIN.log
done
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 --config qa/configs/study_s_t_c.json \
  --check-events --early-finish all --out qa/screenshots/console_early 2>&1 | tee qa/walkthrough_console_early.log
grep -E "Slider pool|refused" qa/server_console.log
```

Expected: every walk ends with `[qa] done: {'issues': 0, ...}` and `event export check: OK`; the server log has
`Slider pool not_mixed: 224 concepts ...` and no `refused`. The skin is the study setting `steering_theme` ("light" is the default and
what participants get; `--skin dark` writes `"steering_theme": "dark"` into the walk's copy of the config; the create form does not show
it, and nothing on the participant's page can change it).

## 5. By hand (only a person on the real app can judge this)

Create a study from the administration page as before (the look is light unless the config says `steering_theme: dark`). Walk it in
four windows: 1920x950, 1536x730 (a 13-inch MacBook with the default scaling is about 1440x780 minus the browser bars), 1366x650 and
1280x600 (the study's smallest). Look at:

- **Real posters and long titles** at 1920x950, 1536x730, 1440x900, 1366x650, 1280x600: no title cut in the middle of a word, the
  scrim text readable on bright posters, a movie without a poster still a card with its title. Hover a poster in the last column: the plot
  popover stays inside the window.
- **Browser zoom 90 % and 110 %** (cmd minus, cmd plus) on the steering page: no scrollbar of the page, the main button in view, the 20
  movies in two rows.
- **Safari and Firefox**, one walk each (the container tested Chromium only): the layout, the slider tiles (fill from the centre), the
  dashed "waits" tiles, the focus ring when you tab.
- **A retina screen and an external one**: edges of the cards and the thin lines of the tiles.
- **Windows high-contrast / forced colours** if you can borrow a PC: the selected card keeps a visible ring, the lock panel a border.
- **Text approach (T) with the real encoder**: type a request the model knows and one it does not ("qzxv wqpl": one line, "Nothing found for
  ... so nothing changed.", no example request anywhere); seven or more requests in a part: the older ones fold behind "+n earlier"
  and "Show fewer" opens them; remove the oldest one by its x.
- **Clicks approach (C) with real bars**: mark three movies; the bars appear at once in the zone; "Press a mark again to remove it."
- **Sliders approach (S) with the longest real concept names**: two lines, not cut sideways, the whole name in the tooltip; search `war`,
  `heist`, `zzqq` and the way back "Back to the 16 concepts"; at 1280x600 only about 8 of the 16 tiles are complete and the rest scrolls
  inside the zone (a known limit of that window).
- **The light steering page next to the pages before and after it** (intro, goal, the questionnaires, the last page): does the green main
  button and the warm paper ground look like the same study, or does it jar after the blue-and-white pages? (This is decision F2h of the
  plan: one block of tokens changes the accent if the answer is "jars".)
- **One Prolific-entry walk** by hand, all three parts, in light: nothing on the participant's pages says "Sliders", "Text", "Clicks" or "Marks"
  next to "Approach A/B/C".
- **A reload in round 2** (F5 while the selection step is open): the page shows a fresh list, the right step is current, the console says
  "Your earlier steering is already in this list." in the locked view.
- **Anything slow, jumping or unclear while a list loads**: only you can see this; the container has no model latency.

Screenshots of anything odd to `qa/screenshots/manual_console_<what>.png`, or just tell me the page and what is wrong.

## 6. When all is green: send back

Copy `qa/*.log`, `qa/screenshots/console_*` (not the participants' downloads) back into the repository and tell me: (1) the last lines of
`pytest_console.log`, `ui_console.log`, `console_layout.log`, the six walkthrough logs and `sim3_check_console.log`; (2) what you saw in
section 5, one line per bullet (fine / looks wrong: where). Before the pilot, as before:

```bash
rm -rf qa/sim qa/sim3
rm -f server/instance/qa_walk_console.sqlite*
```
