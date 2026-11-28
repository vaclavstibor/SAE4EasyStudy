# Slider pool "not_mixed" (S offers only the 224 clear sliders): commands for the author's Mac (2026-11-28)

> Superseded on 2026-11-28 by `qa/MAC_COMMANDS_ui.md`, which includes these checks on the branch with the UI fix.
> The search counts in section 4 keep their numbers under the new word-start rule (heist 3, noir 2, horror 11); the status now reads "N concepts found".

Branch `study-2026`, run from `SAE4EasyStudy/`. Logs go to `qa/*.log` (gitignored, readable from the container),
the simulations to `qa/sim/` and `qa/sim3/` (gitignored), screenshots to `qa/screenshots/`. Nothing here touches a
study database. Send me the logs and the screenshot folder.

What changed (the author's decision of 2026-11-28): the study option `slider_pool` (study level, default `"all"`).
`qa/configs/study_s_t_c.json` sets `"slider_pool": "not_mixed"`: the slider block (S) offers only the 224 concept
sliders none of whose units is marked mixed (`server/plugins/steering/slider_pools/not_mixed_TopKSAE-1024.json`),
on the first screen, on the later screens (the global fill and the fall-back included) and in the concept search;
`/adjust-features` refuses a slider outside the pool. The selection rules, the slider step, the names, T and C are
unchanged. `qa/configs/study_s_vs_t.json` (the approved two-way study and the create form's preset) keeps the default.
Details: `docs/tech-docs.md`, section "Slider pool (`slider_pool`)".

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
./server/.venv39/bin/python -m pytest -q -rs tests/plugins/steering/test_slider_pool.py 2>&1 | tee qa/pytest_pool.log
./scripts/test.sh -q 2>&1 | tee qa/pytest_pool_full.log
```

Expected: `21 passed` in `qa/pytest_pool.log` with nothing skipped. In the container (no torch) the full suite gives
471 passed, and the same 12 failures and 1 error as before the change, all "No module named 'torch'"; on the Mac
those must pass too (apart from the old `test_blending.py` failures of 11-18, if they are still there). If a `[real]`
test is skipped or `test_with_the_option_off_the_selection_is_byte_identical_to_before[real]` fails, the Mac's
registry or `llm_labels` file differs from the container's (the test compares sha256): send the log.

## 2. Simulations (no server; stubbed about 1 min each, the real three-way 10 to 40 min)

```bash
cd SAE4EasyStudy
# stubbed: three-way with the pool, two-way without it (regression of the default)
./server/.venv39/bin/python qa/simulate_study.py --fake-recommender --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run_fake_pool.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_fake_pool.log
./server/.venv39/bin/python qa/simulate_study.py --fake-recommender 2>&1 | tee qa/sim_run_fake_pool.log
./server/.venv39/bin/python qa/check_simulation.py 2>&1 | tee qa/sim_check_fake_pool.log
# real three-way (torch, the models, Qwen3 for T and for C's bars): the real slider selection with the pool
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B ./server/.venv39/bin/python qa/simulate_study.py --config qa/configs/study_s_t_c.json --out qa/sim3 2>&1 | tee qa/sim3_run_pool.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim3 2>&1 | tee qa/sim3_check_pool.log
grep -c "refused" qa/sim3_run_pool.log   # must print 0: no simulated move was refused
```

Expected last lines: three-way `SIMULATION CHECK: PASS (22 of 22 criteria passed)`, two-way
`SIMULATION CHECK: PASS (21 of 21 criteria passed)` (one criterion more than in `MAC_COMMANDS_threeway.md`: 5h).
The simulated participant now moves a slider that is on screen (the session's grid) instead of a fixed id, and every
slider screen of every S block is recorded. Criterion 5h:
- three-way: `5h slider pool 'not_mixed': ...  -- N slider screens, K distinct sliders shown, M moved; outside the
  not_mixed pool of 224: shown 0, moved 0; sessions by slider_pool {'not_mixed': 80}`. Stubbed (container): 287
  screens, 16 distinct, 5 moved. In the real run K should be far above 16 (real first and later screens); "shown 0,
  moved 0" is the point.
- two-way: `5h slider pool 'all': ...  shown 11, moved 1; sessions by slider_pool {'all': 80}` stubbed (the stub's
  cluster_0..15, of which 11 are outside the pool: the check sees non-pool sliders when the option is off).

## 3. Walkthrough of the three conditions (about 15 min)

The list of the pool's names, to compare with the screenshots:

```bash
cd SAE4EasyStudy
./server/.venv39/bin/python -c "import json; p=set(json.load(open('server/plugins/steering/slider_pools/not_mixed_TopKSAE-1024.json'))['cluster_ids']); r=json.load(open('server/plugins/steering/data/semantic_merged_TopKSAE-1024.json'))['clusters']; print('\n'.join(sorted(c['label'] for c in r if c['cluster_id'] in p)))" > qa/slider_pool_labels.log
wc -l qa/slider_pool_labels.log   # 224
```

Terminal 1 (a separate test database):

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa_walk3.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server_pool.log
```

Terminal 2, once `curl -s http://localhost:5055/healthz` prints `ok`:

```bash
cd SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_t_c.json --check-events --out qa/screenshots/pool_direct 2>&1 | tee qa/walkthrough_pool.log
grep -E "Slider pool|refused" qa/server_pool.log
```

Expected: the walk ends with `issues` 0 and `event export check: OK`; the server log has
`[clusters] Slider pool not_mixed: 224 concepts from .../slider_pools/not_mixed_TopKSAE-1024.json` and no `refused`.
What to look at:
- S block (the page with the slider grid and the search box), `*_it1_initial_*` at 1280 and 1920: 16 sliders,
  every name in `qa/slider_pool_labels.log`; the same on the grid after each Get Recommendations (the later
  screens). Fewer than 16 is allowed only if fewer pool sliders fit the picks (rare: 3 of 100 simulated
  participants with 5 picks, bench-taste/out/k_pool_sim.txt).
- T block: no slider grid, the read-only bars under the text box as before (they may name any concept, also one
  outside the pool: they explain a step, they offer no control). C block: the marks and the bars as before.

## 4. Two minutes by hand (the concept search)

With the server of step 3 running, open the S block (join link from `/administration`, or "Preview ..." for the
S approach) and type into "Search features by label...":
- `heist`: `3 results` (without the pool: 5); "Ocean's Heist Films" and "Illusionist Heist Films" are there,
  "Crime and Heist Narratives" and "Unconventional Heist Comedies" are not.
- `noir`: `2 results` (without the pool: 5): "Film-Noir Crime Thrillers", "Classic Film-Noir Mysteries"; not
  "Noir-Inflected Mystery", not "Female-Driven Noir".
- `horror`: `11 results` (without the pool: 20, the cap; 24 match).

Screenshot to `qa/screenshots/manual_pool_<query>.png`.

## 5. Before the pilot

```bash
cd SAE4EasyStudy
rm -rf qa/sim qa/sim3
rm -f server/instance/qa_walk3.sqlite*
```
