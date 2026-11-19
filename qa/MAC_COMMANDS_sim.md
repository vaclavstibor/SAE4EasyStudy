# Simulated study and walkthrough of both channels: commands for the author's Mac (2026-11-19)

Run from the repository `SAE4EasyStudy/` on branch `study-2026`. Every log goes to `qa/*.log` (gitignored, readable
from the container); the simulation's outputs go to `qa/sim/` (gitignored: a SEPARATE test database, the export, the
ID map); screenshots to `qa/screenshots/`. Nothing here touches a study database.

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
./scripts/test.sh -q 2>&1 | tee qa/pytest_sim.log
cd .. && ./SAE4EasyStudy/server/.venv39/bin/python -m pytest -q study/analysis/tests 2>&1 | tee SAE4EasyStudy/qa/pytest_analysis.log && cd SAE4EasyStudy
```

Expected: everything passes except, possibly, the 4 `test_blending.py` failures of 11-18 (they predate this session;
send me the log either way).

## 2. Simulated study (no server needed; 10 to 30 min with the real models)

80 fake participants (40 Prolific, 40 direct, both orders), known answers (70 % choose S on control, 50 % on ease,
30 % on quality, 50 % overall), 10 dropouts at known steps, two concurrent tabs, one injected database error
(outbox, then replay). Then the check: admin counts, completeness, export without IDs, ID map, event counts,
`study/analysis` on the export, the Prolific redirect.

```bash
cd SAE4EasyStudy
# a quick round first (20 per channel, every dropout included, about a quarter of the time)
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py --per-channel 20 2>&1 | tee qa/sim_run_quick.log
./server/.venv39/bin/python qa/check_simulation.py 2>&1 | tee qa/sim_check_quick.log
# the full run (40 per channel)
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py 2>&1 | tee qa/sim_run.log
./server/.venv39/bin/python qa/check_simulation.py 2>&1 | tee qa/sim_check.log
```

The last line of `qa/sim_check.log` must be `SIMULATION CHECK: PASS (18 of 18 criteria passed)`.
In the container the same run with the recommender stubbed (`--fake-recommender`) passes 18 of 18; the real run adds
the models, the Qwen3 encoder and the real lists.
If the real run fails, also run the stubbed one, so a flow bug and a model bug can be told apart:

```bash
./server/.venv39/bin/python qa/simulate_study.py --fake-recommender 2>&1 | tee qa/sim_run_fake.log
./server/.venv39/bin/python qa/check_simulation.py 2>&1 | tee qa/sim_check_fake.log
```

## 3. Walkthrough of both channels with screenshots (about 10 min)

Terminal 1 (a separate test database, `server/instance/qa_walk.sqlite`):

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa_walk.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server.log
```

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`:

```bash
cd SAE4EasyStudy
# direct entry (own recruitment): the participant code on the consent page and the final page
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_vs_t.json --check-events --out qa/screenshots/direct 2>&1 | tee qa/walkthrough_direct.log
# Prolific entry: PROLIFIC_PID/STUDY_ID/SESSION_ID on the link, the redirect with the completion code at the end
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_vs_t.json --check-events --out qa/screenshots/prolific \
  --prolific-pid 5a9d64f5f6dfdd0001eaa73d --prolific-code WALKC0DE 2>&1 | tee qa/walkthrough_prolific.log
```

Each walk ends with a `done: {...}` line; `issues` should be 0. The walk now also checks: T has no slider grid
and its instructions speak of bars; the goal reminder, undo and reset in both blocks; undo of a slider move; Enter
applies a request; the request in force and its x; "Nothing found" for `please`; the final page (Prolific: the
redirect with the code; direct: the participant code).

## 4. Two minutes by hand (screenshots to `qa/screenshots/manual_<what>.png`)

With the server of step 3 still running, open http://localhost:5055/administration (log in as `qa@example.com`):

1. **Create a study** -> the form opens on "Interface study: sliders vs text" with a green "Text bridge: ready"
   line. Create it. (If the line is red, the server was not started with the Qwen3 encoder.)
2. **Results of the new study** -> "Study monitor": the two "Preview ..." buttons. Click the text one: you go
   through consent and elicitation as a participant, the text block comes first, and it has the text box (bug 1).
   Back on the results page the preview counts as "left out: 1 test".
3. Join once by the plain link and once with `&PROLIFIC_PID=5a9d64f5f6dfdd0001eaa73d&STUDY_ID=x&SESSION_ID=y`
   appended; the consent page shows the two channel sentences. Open the Prolific link again in a private window:
   "You have already taken part".

## 5. Before the pilot (12-07)

```bash
cd SAE4EasyStudy
rm -rf qa/sim                                   # the simulated study's database, export and ID map
rm -f server/instance/qa_walk.sqlite*           # the walkthrough's test database
```

The pilot and the study run on a fresh database (not `qa_walk.sqlite`, not the simulation's).
