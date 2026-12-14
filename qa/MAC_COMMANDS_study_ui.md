# Study page redesign (2026-12-11): the one acceptance file for the author's Mac

Branch `study-ui-2026-12-11` (from commit 466c9dd). Study config: `qa/configs/study_s_t_c.json` (the preset "Interface study with
three approaches"); the earlier behaviour is `qa/configs/study_s_t_c_legacy_ui.json`. Nothing here touches a study database, and
nothing here recruits or contacts anyone. Run everything from `SAE4EasyStudy/`. Logs go to `qa/*.log` and pictures to
`qa/screenshots/` (both git-ignored, readable from the container). Power plus `caffeinate -s` in a spare terminal.

What the container has shown (no torch, no browser): the Python suite, `node --check` on every inline script of 54 rendered pages,
and jsdom flows of S, T and C (`qa/jsdom/`). What only a real browser shows is section 6. Test numbers: `qa/ui_redesign_container_tests.txt`.

## 0. Checkout (the branch is held by another worktree)

```bash
cd SAE4EasyStudy
git status --short --untracked-files=no          # expected: empty
git checkout --detach study-ui-2026-12-11         # detached: the branch is held by the worktree _wt/app-study-ui
git log -1 --format='%h %s' | tee qa/study_ui_commit.log
./server/.venv39/bin/python -c "import torch, numpy; print('torch', torch.__version__)"   # expected: a version, no error
```

Install nothing new. (`qa/jsdom/` needs jsdom, which is not installed here and not needed on the Mac; skip it.)

## 1. Full tests (about 1 min)

```bash
./scripts/test.sh -q 2>&1 | tee qa/pytest_study_ui.log
tail -1 qa/pytest_study_ui.log
```

Expected: `0 failed`, about 1028 passed (the container's 1004, the 10 that need torch, and the 14 of `test_blending.py`), at most 10
skipped. The 10 tests that failed in the container (all in `test_steering_actions_and_security.py`) must pass here. Any failure is a
stop: send the log.

## 2. Does the earlier behaviour still work? (10 to 30 min, no server)

`qa/simulate_study.py` and `qa/walkthrough.py` were written for the earlier protocol: they approve a selection only from list 2, ask
one goal per block and post ranking answers. They are NOT adapted to the redesign defaults, so run them with the legacy config
(the earlier behaviour behind its keys). This checks that the keys keep the old behaviour; it does not check the new page.

```bash
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py \
  --config qa/configs/study_s_t_c_legacy_ui.json --out qa/sim3 2>&1 | tee qa/sim3_run_study_ui.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_study_ui.log
grep -c "refused" qa/sim3_run_study_ui.log      # expected: 0
tail -1 qa/sim3_check_study_ui.log              # expected: SIMULATION CHECK: PASS (24 of 24 criteria passed)
```

If it fails on the legacy config, say so: it would mean a key does not restore the old behaviour. (Unverified: the container has no
model data, so this run has never been done.)

## 3. Start the app (terminal 1; leave it running)

```bash
DATABASE_URL=sqlite:///qa_study_ui.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server_study_ui.log
```

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`. Create the study with the redesign configuration, in either way:

(a) By the form: `http://localhost:5055/administration`, log in (sign-up is open on a new database), "Create study" on the SAE steering row,
"Interface comparison" is already chosen (this is `qa/configs/study_s_t_c_feature.json`); open "Recruitment and timing", type a name
that says PREVIEW, press "Create study".

(b) From the file, with the keys exactly as in the file (this also works for the legacy file):

```bash
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough \
./server/.venv39/bin/python qa/create_study.py --base-url http://localhost:5055 --signup \
  --config qa/configs/study_s_t_c.json 2>&1 | tee qa/create_study_ui.log
```

It prints the six stored keys and the participant link. Expected stored keys: `selection_scope every_list`, `allow_finish_early false`,
`goal_scope study`, `final_comparison_format best_worst`, `grid_rows 2`, `click_history_editable true`. Activate the study in the
administration page if it says inactive. Open the link in a private window; in the browser console
`document.getElementById('steer-app').dataset` must show `selection: "every_list"` and `uiVersion: "study-ui-2026-12-11"`.

For the narrow windows of section 5 create a second study with `--set min_resolution_width=0` (otherwise the size gate covers the page
below 1280 px). For the old ranking by key, create a third with `--config qa/configs/study_s_t_c_legacy_ui.json`.

## 4. The hand walk-through (about 30 min per participant; one participant sees S, T and C in a random order)

Use a private window per participant. A page shows ONE sentence in the same place (under the top bar), ONE main button at the foot,
and the same frame in S, T and C; only the control under the list differs. Look at all of the following, in each block:

1. Goal page (before the first block only, with the one study goal). The second and third block do not ask for a goal.
2. List 1, select step: the sentence says to select movies; the control is dimmed and cannot be used; the foot says "0 movies selected";
   click three posters: ticks, the count follows; hover a poster: the plot appears after a short delay; Tab to a poster: the plot appears.
   "Continue" with zero selected is allowed. Click Continue once (a double click must send it once).
3. List 1, steer step: the sentence changes, the posters no longer select (a click does nothing; in C the posters have More / Less),
   the control is active. S: move two sliders, the word in the tile says "A little more", "More" or "Much more" (no numbers).
   T: type a request, press Enter or Apply. C: press More on two posters and Less on one. Press "Update recommendations".
4. List 2 select, then steer: open "Previous adjustments". S: the two moved concepts are there with their sliders; move one, press Remove on
   the other (the next list is made without it). T: the request is a chip; press its x. C: the marks are listed with Remove. Press Undo, then
   Reset: S concepts that were in the history are back in the grid at "No change"; the ticked posters stay ticked. Update.
5. List 3, then the final list: select step only, the main button says "Continue to the questionnaire".
6. Reload in each step (press F5): in the select step the ticks of this list and the picks of earlier lists are still there (at the end, the
   participant's page in Results, "Steps", shows `final_liked` with ALL picks); in the steer step the page is the steer step; on the final
   list it is the final list. After a reload the list is the rebuilt starting list and S and C show an empty history (by design: the page
   build resets the steering state; T keeps its requests: an open question, see qa/SUPERVISOR_PACKAGE_study_ui.md).
7. Two tabs: open the participant link in a second tab. In tab 1 press Continue and Update (list 2). In tab 2 (still list 1) click a poster:
   a toast says "This page shows an older list. Please reload the page." and nothing is logged. Press Update in tab 2: it is refused
   ("Please confirm your movie selections"); reload tab 2: it shows list 2.
8. Block questionnaire after each block, then the final page: "Here are the movies you selected in each approach." with the movies per
   round, the one goal once and a line per approach on how it was steered. Best and worst: question 1 offers A, B and C; after an answer
   question 2 offers only the other two; the same approach cannot be both (try with the keyboard only: Tab, arrow keys, Space).
   Send; in Results, "Steps", the `final-questionnaire` event has `rank_conditions`, `rank_pairwise`, `comparison_format best_worst` and the raw
   `*_best`, `*_worst`.
9. The old ranking by key: a study from the legacy file (section 3b): no selection on list 1, "Finish with this list" from round 2, one goal
   per block, the 3 x 3 ranking grid on the final page (a place given twice clears the earlier one).

Expected for every block: no page shows a number next to a slider, an (i) icon, a second main button, or the finish button (default off).

## 5. Screenshots (by hand; the folder is git-ignored)

Make the folder: `mkdir -p qa/screenshots/study_ui`. Browser window sizes: 1280 x 720 and 1440 x 900 (the study's minimum is 1280 x 600), and about 800 px
wide on the study made with `--set min_resolution_width=0`. Full-page screenshot per state (browser developer tools: "Capture full size screenshot").
File name: `<kind>_<state>_<size>.png`, kind `S`, `T`, `C`; size `1280x720`, `1440x900`, `800`.

| state | what is on screen |
| --- | --- |
| `01_list1_select` | starting list, nothing selected |
| `02_list1_selected` | three posters ticked |
| `03_list1_steer` | after Continue |
| `04_list1_control_used` | one slider moved / one request typed / one mark each way, before Update |
| `05_list2_select` | after Update, Previous adjustments closed |
| `06_list2_history_open` | Previous adjustments open |
| `07_list3_steer` | round 3, steer step |
| `08_final_select` | final list, selection open |
| `09_final_done` | final list after "Continue" is possible (reloaded) |

Pictures for the study as a whole (kind-free names): `goal_page_1280x720.png`, `final_questionnaire_recall_1280x720.png`,
`final_best_q1_1280x720.png`, `final_best_q2_1280x720.png`, `final_ranking_legacy_1280x720.png`. That is 27 per size for S, T and C
plus 5. Any odd picture goes to `qa/screenshots/study_ui/odd_<what>.png` and a line in the answer.

## 6. Browser-only checks (the container cannot show these) with the expected outcome

Sizes 1280 x 600, 1280 x 720, 1440 x 900 and about 800 px (study with `min_resolution_width=0`).

1. Height. The top of the control is at about y = 485 at 1280 x 720, so at 600 it is below the fold. Expect: the S control is reachable by
   scrolling and the sticky foot never covers a slider row; scroll to the end: the last rows are above the foot (body padding 68 px).
2. Two complete rows at 10, 12 and 14 columns (set `num_recommendations` 20, 24, 28 with the `grid_rows` 2 in a preview study): even spacing,
   titles aligned, one-line titles with an ellipsis, 5 per row below 900 px and 4 below 640 px.
3. Slider ticks: the five ticks sit under the thumb's centres at -1, -0.5, 0, 0.5, 1 in Chrome, Safari and Firefox; the fill starts at the centre.
4. The sticky scale row sits under the sticky header (top 52 px) without overlap; the word in the tile corner shows only after a move.
5. Plot popover: appears after about 300 ms of hover; appears on keyboard focus of a poster (and of C's More / Less buttons); flips above
   near the bottom; with a touch device (hover: none) the plot is a two-line clamp under the title.
6. `inert`: Tab order skips the dimmed control in the select step; after Continue the focus is on the control; after Update it is on the first
   poster of the new list; the skip link ("Skip to the next action", first Tab stop) goes to Continue in the select step and to the control in
   the steer step.
7. Dimming: the dimmed control (opacity .45) and the dimmed history (.6) are readable; hovering them shows no hover state; the cursor is not a hand.
8. Focus ring is visible on a poster, on a slider thumb and on the summary of Previous adjustments.
9. Sticky foot over the last rows: nothing is hidden behind it at any size.
10. The summary of Previous adjustments: a count pill and a chevron; it opens and closes with the keyboard; Undo and Reset are inside it.
11. C: the mark buttons are in the same place before and after Continue (no 62 px jump: the room is kept); ticks and the slider track are visible
    (contrast about 3:1 now); the "less" chip is amber on a light amber background and readable.
12. Reload in each step with real server state (section 4, item 6).
13. Labels with an ampersand ("War & Historical Drama") read normally in the grid, in the history and in the log of a slider change
    (Results, "Steps": the label has "&", not "&amp;").
14. The study title: the top bar shows the approach name (the mock-up shows the study title): the author's call.

## 7. A local preview for the supervisor, and what must NOT be done

The preview is the section 3 server on the Mac, a study named PREVIEW, on its own database (`qa_study_ui.sqlite`). The supervisor can open it on
the same network at `http://<the Mac's address>:5055/sae_steering/join?guid=<guid>` (the link printed in section 3), or watch the author's
screen share. Send him `qa/SUPERVISOR_PACKAGE_study_ui.md` and `qa/questionnaire_review.md` with it.

Must NOT be done: no recruitment, no link to any participant (the study stays a preview; close it after the supervisor has looked); no Prolific
code in the preview; no replacement of the production study or its database; no deployment from this branch; no tunnel or port that is open to the
internet; no participant data in git (the preview database stays untracked); the branch is not merged before the author has read the amendments
(`qa/PROTOCOL_AMENDMENTS_ui.md`).

## 8. When all is green

Tell me. Before the pilot, as before: `rm -rf qa/sim3` and `rm -f server/instance/qa_study_ui.sqlite*`.
