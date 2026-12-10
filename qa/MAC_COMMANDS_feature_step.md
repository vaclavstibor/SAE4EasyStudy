# The SAE feature step: what to run on the Mac (2026-12-10)

Branch `feature-step-2026-12-10`, cut from `unit-log-2026-12-09` (fea2a97). It adds the slider strategy `latent-feature`
(a step of length `slider_step_norm` along the unit decoder directions of the concept's units, weighted by the concept's
prototype), a relative guard on fixed-length steps (`text_bridge.REL_TOL`, 1e-6) and the PROPOSED config
`qa/configs/study_s_t_c_feature.json` (needs the author's approval; the old configs are untouched).
The setting `step_per_action` (false by default; true in the proposed config) makes one user action one step: the length of its
strongest part, the direction of the signed sum of its parts (sliders: one Get Recommendations press; text: one request; clicks
are unchanged). Without it every slider and every clause adds a full step of its own, as before.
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
`tests/plugins/steering/test_feature_step.py` (24 tests). Any failure is a stop; send `qa/pytest_feature_step.log`.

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
  all sliders at 0 (or Reset) gives the starting list back. 
* Two sliders at once (S, step_per_action): set two sliders to the maximum, press Get Recommendations once. The log line
  (`debug.unit_effect`) must show `norms.ratio` of about 0.1322625 / |h|, the SAME as for one full slider (not twice). Set
  one to the maximum and another to half: the same length again (the strongest part), the direction between the two.
  Two opposite sliders on near-equal concepts may give a small step; sliders that cancel exactly give the starting list.
  Sliders stay in force across rounds (the page sends the change, the server keeps the position), so the next round's step is
  again one step for the positions in force.
* Text (T): type "more space, less romance"; the read-only bars show at most 20 units per clause; send a nonsense text (a
  clause with no effect gives no step and no bars).
* Clicks over rounds (C, step_per_action): mark movies in round 1 and other movies in round 2. The click step is ONE step of
  0.1322625 from all requests in force (check `step_norm` in the example-step log line; `action_scale` is below 1 in round 2),
  not 0.1322625 per round. Marking the same movie more and then less cancels: no step.
* A sentence with two clauses (T, step_per_action): "more space, less romance" is ONE step of 0.1322625 (check `step_norm`
  in the text record of `debug.unit_effect`; it must not be twice that). Ask the same clause twice in two rounds (count 2):
  the step is then twice as long (the strongest clause's count); add a second clause with count 1: still length 2 x 0.1322625.
  The read-only bars must describe the applied step: their coefficients sum, per unit, to what the log shows.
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
