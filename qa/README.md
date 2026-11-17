# UI QA walkthrough (Playwright)

`walkthrough.py` drives one participant through the real study flow in a headless
Chromium and saves full-page screenshots at several widths, so the UI can be judged
from the images. It also logs browser console errors, page errors, failed requests and
the key API answers (text evidence, suggestions, recommendation updates).

Run it on the Mac: the app needs torch and the sentence encoder.

## 1. Install (once)

From the repository root (`SAE4EasyStudy/`), into the app venv:

```bash
./server/.venv39/bin/python -m pip install playwright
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
first run with `QA_SIGNUP=1`; the password needs at least 6 characters):

```bash
cd SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py \
  --base-url http://localhost:5055 \
  --config qa/configs/study_s_t0_t2.json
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

## Check the event log (full walk)

`--check-events` downloads the anonymised event export after the walk (admin login from
`QA_ADMIN_EMAIL` / `QA_ADMIN_PASSWORD`) and asserts per-type counts: one `study-started`,
`approach-started`/`approach-complete`/questionnaires per approach, a `recommendations-shown` per
approach x iteration, `ui.click`, `net.request` ~ `net.response`, `page.lifecycle`, no
`client.error`, a gap-free `seq`, unique `event_id`, nothing replayed, completeness `true`.
`--two-tabs` opens a second tab on the first steering page and clicks in both at once. Problems
show up as issues in `console.json`. Use it on a full walk (not with `--approaches 1`):

```bash
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t0_t2.json --check-events --two-tabs
```

## What it does

1. Admin (only without `--join-url`): logs in, screenshots the create form, posts
   the config JSON to `/create-user-study` exactly as the create form does (this also
   runs the study initialization) and reads the join link from `/existing-user-studies`.
2. Study intro: ticks the consent box, clicks **I give my consent, let's continue**.
3. Elicitation: picks the first N movie cards and clicks **Continue**.
4. For every approach (the `<h1>` name is mapped to the config `id`, e.g. `a1-t0`):
   - iteration 1: selects two recommended movies, clicks **I'm done with the selection**;
   - text approaches: waits for the suggestion chips under the text box and clicks the
     first one;
   - moves the first two sliders (+0.60 and -0.40) with the keyboard;
   - text approaches: types `less superhero, more feel-good` and clicks
     **Apply Text Preferences**, then waits for the concept badges and the evidence lines;
   - **Get Recommendations**;
   - the remaining iterations: selects one movie, approves, gets recommendations;
   - final iteration: approves, clicks the **Continue** button on the lock message.
5. Questionnaires: answers each Likert item with the middle option and each select with
   its first option, then submits (attention checks will fail; that is expected).
6. Finish page.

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

Do not commit `qa/screenshots/`; it is not in `.gitignore`.

## The QA study config

`configs/study_s_t0_t2.json` is the planned study: three approaches in randomised order,
`reranking_strategy: latent-centroid`, 3 iterations of 20 recommendations, the explicit
approach questionnaire after each approach and the final questionnaire.

| id | Name shown | Controls | `text_evidence` |
| --- | --- | --- | --- |
| `s` | Approach A | sliders + reset | none |
| `t0` | Approach B | sliders + text + reset | `t0` |
| `t2` | Approach C | sliders + text + reset | `t2` |

The create form has no `latent-centroid` option and no `text_evidence` field, so this
study can only be created by posting the JSON (which is what the walkthrough does).
