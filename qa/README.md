# UI QA walkthrough (Playwright)

**Current version (since 2026-12-13): the branch `main`.** The local test, the Railway preview and the thesis refer to
`main`; update with `git checkout main` and `git pull`. The guide to follow is `qa/RAILWAY_PREVIEW.md` (local test,
deployment, acceptance list) and section (ix) of `qa/MAC_COMMANDS_feature_step.md` (screenshots for the thesis figure).
The other `qa/MAC_COMMANDS_*.md` files are records of earlier acceptance runs; the branches they name are part of `main`
now and need not be checked out.

`walkthrough.py` drives one participant through the real study flow in a headless
Chromium and saves full-page screenshots at several widths, so the UI can be judged
from the images. It also logs browser console errors, page errors, failed requests and
the key API answers (text evidence, suggestions, recommendation updates).

Run it on the Mac: the app needs torch and the sentence encoder.

## 1. Install (once)

From the repository root (`SAE4EasyStudy/`), into the app venv:

```bash
uv pip install --python ./server/.venv39/bin/python playwright   # the venv is uv-made and has no pip
./server/.venv39/bin/python -m playwright install chromium
```

## 2. Start the app (terminal 1)

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa.sqlite \
STEERING_TEXT_ENCODER=BAAI/bge-small-en-v1.5 \
PORT=5055 \
./scripts/run-dev.sh
```

- `PORT=5055`: macOS uses port 5000 for the AirPlay receiver.
- `DATABASE_URL=sqlite:///qa.sqlite` keeps the QA studies and participants in
  `server/instance/qa.sqlite` (gitignored), apart from the dev database. Drop it to use
  the dev database.
- `STEERING_TEXT_MAP` (default `fusion`) can be set as usual; see `docs/tech-docs.md` §9.5.
- Check it is up: `curl -s http://localhost:5055/healthz` prints `ok`.
- The first steering page and the first text request are slow (model load, encoder
  download on a fresh cache); the script waits up to `--timeout` seconds for them.

## 3. Run the walkthrough (terminal 2)

**Create a new study from the QA config and walk it** (the account is created on the
first run with `QA_SIGNUP=1`; the password needs at least 6 characters; the server must allow sign-up, which
`scripts/run-dev.sh` does with `EASYSTUDY_ALLOW_SIGNUP=1`, and `--inprocess` sets it itself; the walk reads the event
export as the study's creator):

```bash
cd SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py \
  --base-url http://localhost:5055 \
  --config qa/configs/study_s_vs_t.json
```

**Reuse an existing study**: copy its join link from `/administration`
(`http://localhost:5055/sae_steering/join?guid=...`) and pass it:

```bash
./server/.venv39/bin/python qa/walkthrough.py \
  --base-url http://localhost:5055 \
  --join-url 'http://localhost:5055/sae_steering/join?guid=<GUID>'
```

Each run joins as a new participant (fresh browser context).

Useful options:

| Option | Meaning |
| --- | --- |
| `--widths 375,768,1280,1920` | Screenshot widths (default). Heights: 812, 1024, 800, 1080. |
| `--headed --slow-mo 300` | Watch the browser while it clicks. |
| `--approaches 1` | Stop after the first approach (quick check of the steering page). |
| `--movies 5` | Movies picked in the elicitation (the page asks for at least 5). |
| `--show-resolution-gate` | Keep the "minimum screen resolution" overlay in narrow shots. |
| `--timeout 300` | Seconds for slow server steps (model load, first recommendations). |
| `--early-finish all` | Every block ends in round 2 with "Finish with this list" (default `none`: every block runs to its final list). |
| `--skin light\|dark` | The steering page's look, written as the study setting `steering_theme` through the create route (default `light`, what participants get; `dark` is the study setting for the dark look; `ui_inprocess.py` has the same flag). |

## Check the event log (full walk)

`--check-events` downloads the anonymised event export after the walk (admin login from
`QA_ADMIN_EMAIL` / `QA_ADMIN_PASSWORD`) and asserts per-type counts: one `study-started`,
`approach-started`/`approach-complete`/questionnaires/`goal-text` per approach, a `recommendations-shown` per
approach x iteration, `ui.click`, `net.request` ~ `net.response`, `page.lifecycle`, no
`client.error`, a gap-free `seq`, unique `event_id`, nothing replayed, completeness `true`.
`--two-tabs` opens a second tab on the first steering page and clicks in both at once. Problems
show up as issues in `console.json`. Use it on a full walk (not with `--approaches 1`):

```bash
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_vs_t.json --check-events --two-tabs
```

## In-process, without a server (the container; any UI change)

`--inprocess` runs the same walk with the app answering inside the walkthrough's process (Flask's test client behind
Playwright's request routing; no server, no port, no torch) and the stubbed recommender of `qa/ui_inprocess.py`
(real catalogue and posters; lists that do not follow the steering; stand-in text bars). It covers everything the
live walk does: the admin sign-up and login, the study created from the config, both entry channels, every page, and
`--check-events` on the event export, which it also saves as `event_export.zip` in `--out`. It removes the throwaway
study's questionnaire copy from `server/cache/sae_steering/` at the end. Use the uv venv of `qa/ui_inprocess.py`
(Playwright 1.65.2 and the light app dependencies, listed in its header), from a scratch folder (cinemagoer leaves a
`cinemagoer.db` in the working directory):

```bash
export QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1
python qa/walkthrough.py --inprocess --config qa/configs/study_s_t_c.json --check-events \
  --out qa/screenshots/walk_inprocess_direct
python qa/walkthrough.py --inprocess --config qa/configs/study_s_t_c.json --check-events \
  --out qa/screenshots/walk_inprocess_prolific --prolific-pid 5a9d64f5f6dfdd0001eaa73d --prolific-code WALKC0DE
# the page geometry (frame, list width with the no-change note, buttons in view, ranking cells, ...)
python qa/ui_inprocess.py --check --out qa/screenshots/2026-11-28-after
# the logging before and after a change: walk the old commit the same way (a detached git worktree), then
python qa/compare_event_exports.py OLD/event_export.zip NEW/event_export.zip
```

Since the rebuild to the approved mockups (2026-11-28; `docs/plan-2026-11-26/ui_mockups/`), `--check` also requires all
20 posters of a list inside a 1440x900 window in S and T, the list spanning its column with the no-change note, at most
one primary (filled) button on screen on every page (the app's blue, or the console's `--sk-accent` on the steering page), 6 complete slider rows at 1440x900 (4 at 1366x650, 3 at
1280x600) and ranking buttons at least 38 px high. The mockup and the real page in the same state, side by side
(`--order s,t,c` makes S part 1, T part 2, C part 3, as in the mockups):

```bash
python qa/ui_inprocess.py --check --order s,t,c --out /tmp/shots
python qa/compare_mockups.py --shots /tmp/shots --out qa/screenshots/2026-11-28-rebuild
```

### The console page (2026-12-02): pictures, layout sweep, comparison

The steering page is one window with three zones (the console; plan in the build folder). Its checks and pictures, all in-process
(stubbed recommender, no torch), from a scratch folder, one at a time on a small machine:

```bash
# the page checks (B1 to B23 of ui_inprocess; the geometry ones were adapted to the console, see the header of FRAME_JS)
python qa/ui_inprocess.py --check --order s,t,c --out /tmp/shots [--skin dark]
# the sweep: 40 study windows, zoom windows, 2560x1440, 3440x1000, a device-pixel-ratio-2 run, the windows under the minimum;
# S, T, C x round 1 and the locked round 2 x both skins; text contrast on rendered pixels, clipping, one primary, popover, rule 4
python qa/console_layout_check.py --out /tmp/console_layout [--quick] [--skins light]
# pictures of the eight designed states (+ the probe) at the five study windows, one process per condition
python qa/console_shots.py --cond all --skin light --out /tmp/shots_light --probe qa/console_probe.js
python qa/console_shots.py --cond all --skin light --extras --windows 1366x650 --out /tmp/shots_extra   # loading, error, T reading, ...
# the real page against the approved mock-up (boxes within 2 px; contact sheets; page-above-mock-up pairs)
python qa/compare_console.py --app /tmp/shots_light --skin light --mock <design>/stage2 --out /tmp/compare
# the automatic click log before and after, from the exports of two walks of the same block order
python qa/compare_click_log.py --before OLD/event_export.zip --after NEW/event_export.zip
```

`console_shots.py` sets the skin through the study setting `steering_theme` (the real create route), never through the page.

The researcher pages (administration, new study, custom design, login, sign-up, notify, results; their rules are in
`server/static/admin.css`) the same way. `--admin-form` makes studies THROUGH the create form and checks what is
stored: both presets equal their config files (plus the completion code typed; one also a name and 60 participants
needed, the other none: nothing is added for an empty field), an untouched custom design
equals the three-way config, custom studies get one approach per control, and the questionnaire switch: with
"A different one for each approach" A keeps the block questionnaire, B an old template, C a pasted one, which is
stored with the uploads word for word and counted like an upload (kind, size, statements); the end of the study keeps
its default. `--admin-mockup` builds the mockups' states instead (three studies, one unnamed and closed; the three-way
preset chosen with a name typed; the custom design with a pasted questionnaire on C) and `--researcher` makes
`compare_mockups.py` pair them with `admin`, `create` and `create_custom` (`compare_admin.png`, `compare_create.png`,
`compare_create_custom.png`). Both runs remove the studies' questionnaire copies and the files they uploaded:

```bash
python qa/ui_inprocess.py --admin-form --out /tmp/admin_shots --work /tmp/admin_db
python qa/ui_inprocess.py --admin-mockup --out /tmp/admin_mockup --work /tmp/admin_mockup_db
python qa/compare_mockups.py --researcher --shots /tmp/admin_mockup --out qa/screenshots/2026-11-28-rebuild
```

The study dashboard (the results page) and the participant page (rebuild of 2026-11-28 to `dashboard_1440x900.png`
and `journey_1440x900.png`): `--dashboard` runs the stubbed simulation of the three-way study (80 participants, both
channels, drop-outs) into a temporary folder inside `qa/sim/` (or takes one with `--sim DIR`), copies its database,
names the study, sets 100 participants needed, spreads the participants over realistic times (finishers in the last
hours, six drop-outs still in the study at different places, six who joined 4 to 6 hours ago), marks one finisher as
a test and one as withdrawn, and adds a study nobody joined, one being set up and one whose set-up failed. It shoots
every tab at 1440 and 1280, the downloads menu, the journeys of a finisher and of two drop-outs, the closed study
(its answers shown) and the odd states, and checks that every figure on the page equals the audited endpoints'
(`study-monitor`, `fetch-results`, the event log's status): the four figures, the recording line, who is in the study
and where, every card figure, the order balance, each participant's status and attention checks, who answered each
questionnaire, the ratings and rankings once closed, the steps of a participant page against the journey's
timeline, and the participant download's code. It removes the simulation folder and its questionnaire copy at the end:

```bash
python qa/ui_inprocess.py --dashboard --out /tmp/dash_shots --work /tmp/dash_db
python qa/compare_mockups.py --dashboard --shots /tmp/dash_shots --out qa/screenshots/2026-11-28-rebuild
```

The researcher pages the same way: `--admin-form` signs up, makes the fixed design (Interface comparison) THROUGH the
create form (fills a study name, the completion code and the participants needed, presses Create study) and checks that
the stored settings equal the config file plus those fields; it loads the earlier two-interface study in Legacy
configurations and checks it against its file; then it sets a custom configuration with three approaches (sliders,
text, examples) and one with two through the form's own controls. Their join links and settings go to `created.json`;
a participant then walks each custom study in the same database:

```bash
python qa/ui_inprocess.py --admin-form --out qa/screenshots/2026-11-28-admin-after --work /tmp/admin_db
python qa/walkthrough.py --inprocess --work /tmp/admin_db --join-url '<join_url of form:custom-3 in created.json>' \
  --config qa/screenshots/2026-11-28-admin-after/settings_form_custom-3.json --check-events --out qa/screenshots/walk_custom3
```

Each walk must end with `issues: 0` and `event export check: OK`. Every check of the walk also runs in-process; what
the stub cannot prove (the lists follow the steering, the real text-bridge and click bars, sliders that change between
rounds, model latency) still needs the Mac run of section 3.

## What it does

1. Admin (only without `--join-url`): logs in, screenshots the create form, posts
   the config JSON to `/create-user-study` exactly as the create form does (this also
   runs the study initialization) and reads the join link from `/existing-user-studies`.
2. Study intro: ticks the consent box, clicks **I give my consent, let's continue**.
3. Elicitation: picks the first N movie cards and clicks **Continue**.
4. For every approach. The approach is named by its neutral label ("Approach A/B"); the walk
   recognises the condition from the page (sliders, text-only, hybrid) and names the shots
   after the config id, e.g. `a1_t`:
   - goal page (when `require_goal`): checks the neutral heading and the 200-character limit,
     tries an empty goal (must stay on the page), types a goal, continues;
   - iteration 1: selects two recommended movies, clicks **I'm done with the selection**;
   - checks the mode surface: text-only has the note "Set by your text; rephrase to change.",
     no double-click or search hint and no search box; slider modes have both;
   - sliders approaches: moves the first two sliders (+0.60 and -0.40) with the keyboard;
   - text-only approach: checks that every slider is disabled and unchanged by an input event;
   - text approaches: waits for the suggestion chips and clicks the first one;
   - text approaches: types `less superhero, more feel-good` and clicks **Apply Text Preferences**.
     In the text-only approach it then checks that the read-only sliders show exactly the values
     that act (`featureAdjustments`, the value labels, the knob positions) and that these are
     the parsed text values, all on the 0.05 grid; it types a second request
     (`a bit more drama, no horror at all`) and checks that it replaced the first (the draft of the round; from
     round 2 on the requests of the block add up, see below);
   - **Get Recommendations**;
   - the remaining iterations: selects one movie, approves, gets recommendations;
   - final iteration: approves, clicks the **Continue** button on the lock message.

   Since 2026-12-01 round 1 shows the starting list (no selection step; the walk checks the heading, the open panel and
   that a poster click selects nothing), and in T the requests of a block add up: the walk checks the chips (`more:
   drama x2`), that applying again in the same round replaces the draft, that a chip's x is a change waiting, that a
   reload restores chips, draft and bars, and that the line above the list names the active requests. With
   `--early-finish all` every block ends in round 2 with **Finish with this list** (a change waiting is dropped, the
   confirmation is in the page, no dialog); the default runs every block to its final list. Use both: the README's
   two channel walks use one each.
5. After-block questionnaire: checks the neutral label in the heading, that the goal typed before
   the block is shown again above item G1 and that E1, E2 and G1 are 7-point items. Likert items
   get the middle option, selects the first option (the attention check fails; that is expected).
6. Final page: checks the recall aid (both blocks, their labels and goals), clicks the forced
   choices F1-F4 (A, B, A, B, none is "same"), the know-the-author item, the purpose text, age
   band, field and familiarity, then submits.
7. Finish page.

With `--check-events` the export is then downloaded and checked (see above), including one
`goal-text` per approach, at least as many `text-steering-parsed` as requests typed, and that
`forced_choice_conditions` maps each A/B answer back to the right condition (the walk knows
which label it saw for which condition).

A missing element or a timeout is logged as an issue and the walk goes on from wherever
the page is; the script does not stop on the first failure.

## Output

`qa/screenshots/` (cleared of old `*.png` and `console.json` at the start of each run):

- `<NN>_<step>_<width>.png`, for example `07_a2-t0-it1-text-evidence_1280.png`. `NN` is
  the order in which the states were reached. Steps per approach: `it1-initial`,
  `it1-suggestions`, `it1-sliders`, `it1-text-evidence`, `it2`, `complete`; plus `intro`,
  `elicitation`, `elicitation-selected`, one shot per questionnaire file, `finish`, and
  `admin-create-form` when the study is created.
- `console.json`:
  - `issues`: steps of the walkthrough that failed (missing element, timeout, error answer);
  - `console`, `page_errors`, `dialogs`: browser console errors and warnings, uncaught JS
    errors, `alert()` texts;
  - `failed_requests`, `http_errors`: network failures and responses with status >= 400
    (aborted poster loads during a page change show up as `net::ERR_ABORTED`);
  - `api`: the parsed text request (concepts, weights, phrase segments, evidence
    words and movies), the suggestion chips, the slider values, the
    `/adjust-features` status per iteration;
  - `screenshots`: every file with its URL and whether the resolution gate was showing.

The study requires a 1280 x 720 window by default (`min_resolution_width` /
`min_resolution_height` in the study settings), so at 375 and 768 px participants see
an overlay instead of the page. The flow is driven at 1440 x 900 and the narrow shots hide
that overlay to show the layout underneath; `resolution_gate_shown` in `console.json` says
where it would have covered the page. Use `--show-resolution-gate` to see what participants
actually get.

Do not commit `qa/screenshots/`.

## The QA configs

`configs/study_s_vs_t.json` is the interface study (docs/PLAN.md section 5): two approaches in
a randomised order (2 orders, random A/B labels per participant), `reranking_strategy:
latent-centroid`, 3 iterations of 20 recommendations, cumulative mode, selection weight 0.25
in both, a goal before each block (`require_goal`), the after-block questionnaire
`sae_interface_study_block_questionnaire.html` and the final page
`sae_interface_study_final_questionnaire.html`.

| id | Name (not shown to the participant) | Controls | `text_evidence` |
| --- | --- | --- | --- |
| `s` | Sliders + concept search | sliders + reset + search | none |
| `t` | Text only | text; read-only signed bars show the SAE atoms the text moved | `text-bridge` (frozen knobs; server needs `STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B`) |

The participant sees "Approach A" and "Approach B" only; the mapping to `s` and `t` is stored
per participant and the export maps the forced choices back (`forced_choice_conditions`).

`configs/study_s_t_c.json` is the three-way interface study (docs/plan-2026-11-26/THREEWAY.md): `s` and `t` as
above, selection weight 0 in every approach (selections are an outcome; a round without change gets a note above the
next list), and `c`:

| id | Name (not shown to the participant) | Controls | Step |
| --- | --- | --- | --- |
| `c` | Clicks (more / less like this) | "More like this" / "Less like this" under every poster, read-only signed bars | per request d = mean(more) - mean(less) (or against the mean of all movies), one full slider step (0.264525), added up over the block; the bars are T's sparse code of d (`example_step`) |

Three blocks in one of the 6 orders (permuted blocks of 6, slots of dropouts refilled), labels A/B/C random per
participant, the after-block questionnaire after each block, and a final page
(`sae_interface_study_final_questionnaire_ranks.html`) that ranks the three approaches on overall preference,
recommendations, control and ease (no ties; the export maps the ranks back: `rank_conditions`, `rank_pairwise`).
The walkthrough recognises the click block by its bars and also checks the marks, the no-change note and the
rankings; `--check-events` then asserts the `example-mark`, `example-steering-applied` and `no_steering` counts.
Commands: `qa/MAC_COMMANDS_threeway.md`. Simulation: `qa/simulate_study.py --config qa/configs/study_s_t_c.json
--out qa/sim3` (check: `qa/check_simulation.py qa/sim3`); session length: `qa/estimate_session_time.py`.

`configs/demo_hybrid.json` is a demo with `s`, `t` and a hybrid (`both`) approach in a fixed
order, no goal and no questionnaires. `configs/study_s_t0_t2.json` is the earlier three-approach
QA config (slider, hybrid T0, hybrid T2).

The create form has `latent-centroid` and `text_evidence` fields, but not `require_goal` or the
questionnaire files, so the study is created by posting the JSON (which is what the walkthrough does).

Questionnaire files are copied to `server/cache/sae_steering/<study guid>/` when a study first
needs them. After editing a questionnaire file, create a new study (or delete that cache folder)
so the new text is used.
