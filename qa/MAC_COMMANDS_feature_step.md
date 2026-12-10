# The SAE feature step: what to run on the Mac (2026-12-10)

Branch `feature-step-2026-12-10`, cut from `unit-log-2026-12-09` (fea2a97). It adds the slider strategy `latent-feature`
(a step of length `slider_step_norm` along the unit decoder directions of the concept's units, weighted by the concept's
prototype), a relative guard on fixed-length steps (`text_bridge.REL_TOL`, 1e-6) and the PROPOSED config
`qa/configs/study_s_t_c_feature.json` (needs the author's approval; the old configs are untouched).
The container has no torch: it ran the suite with the 12 known torch-only failures and 1 collection error; the app and the full
suite run only here. Run from `SAE4EasyStudy/`. Logs go to `qa/*.log`, screenshots to `qa/screenshots/` (both readable from the container).

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
git status --short --untracked-files=no     # must be empty
git checkout --detach feature-step-2026-12-10   # detached: the branch is held by the worktree _wt/app-feature-step
git log -1 --format='%h %s'
./scripts/test.sh -q 2>&1 | tee qa/pytest_feature_step.log
```

Success: everything passes, including `test_blending.py`, the 12 tests that need torch, and the new
`tests/plugins/steering/test_feature_step.py` (15 tests). Any failure is a stop; send `qa/pytest_feature_step.log`.

## 2. Old study unchanged (optional, 10 to 40 min)

Same seed, old config, base branch against this one, as in `qa/MAC_COMMANDS_unit_log.md` section 2 (base `unit-log-2026-12-09`):
`LISTS IDENTICAL` expected, because `latent-centroid` is not touched.

## 3. Hand test of the three interfaces with the proposed config (15 min)

```bash
export STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B
# start the app as in qa/MAC_COMMANDS_threeway.md section 2, create a study from qa/configs/study_s_t_c_feature.json
# (the page names "Feature step" under the steering step), then open it as a participant.
```

* Sliders (S): move one concept slider to its maximum, read the list; move it to the minimum, the list must move the other way;
  all sliders at 0 (or Reset) gives the starting list back. Two sliders together change the list more than either.
* Text (T): type "more space, less romance"; the read-only bars show at most 20 units per clause; send a nonsense text (a
  clause with no effect gives no step and no bars).
* Clicks (C): mark one movie "more like this", send; the list changes by one request's step.
* One notch / one clause / one click request should change the list by about the same amount (all three are 0.1322625 long).
* Look at the log line in the participant page (`debug.unit_effect`, `operator` = `latent-feature`, `norms.ratio` is about
  0.1322625 / |h| for one full slider).

Write screenshots to `qa/screenshots/feature_step_S.png`, `_T.png`, `_C.png` and the server output to `qa/feature_step_hand.log`.

## 4. The simulation with the proposed config (10 to 40 min)

```bash
./server/.venv39/bin/python qa/simulate_study.py --config qa/configs/study_s_t_c_feature.json --per-channel 8 --seed 2026 \
  --out qa/sim_feature 2>&1 | tee qa/sim_feature_run.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim_feature 2>&1 | tee qa/sim_feature_check.log
grep -c "refused" qa/sim_feature_run.log      # must print 0
grep "unit_effect" qa/sim_feature_run.log | head   # no "not recorded"
```

Success: the check ends `SIMULATION CHECK: PASS`. Not run in the container (the simulation needs the app and torch).
