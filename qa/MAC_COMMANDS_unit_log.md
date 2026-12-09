# The unit-effect record: what to run on the Mac before the study (2026-12-09)

Branch `unit-log-2026-12-09`, cut from `console-2026-12-02` (67d7a6a). It adds one record per recommended list,
`debug.unit_effect` (what the step did to the participant's SAE reading), the identity of the model files and of the commit,
a line on the participant page, and `app_identity` in the export manifest. It must change nothing a participant sees.
The container ran the suite without torch (same 12 failures and 1 collection error as the base, which need this Mac) and
measured the record on synthetic weights; what only the Mac can show is below. Run from `SAE4EasyStudy/`.
Logs go to `qa/*.log` (git-ignored, readable from the container).

## 1. Tests (about 1 min)

```bash
cd SAE4EasyStudy
git status --short --untracked-files=no    # must be empty
git checkout --detach unit-log-2026-12-09  # detached: the branch itself is held by the worktree _wt/app-unit-log
git log -1 --format='%h %s'                # Record per recommended list which SAE units a steering action moved ...
./scripts/test.sh -q 2>&1 | tee qa/pytest_unit_log.log
```

Success: everything passes, including `test_blending.py` and the 12 torch-only tests that the container cannot run, and the new
file `tests/plugins/steering/test_unit_effect.py` (29 tests here; the one that runs `_latent_recommendations` needs torch and is skipped in the container: the Mac run is its first proof). Any failure
is a stop.

## 2. The lists of a scripted participant are the same on the base branch and on this one (2 x 10 to 40 min, no server)

The simulation (`qa/simulate_study.py`) runs the real app in-process on its own test database, with seeded fake participants
(S, T and C, steering in every round), and writes its anonymised export. Same seed, same config, once per branch:

```bash
cd SAE4EasyStudy
export STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B

git status --short --untracked-files=no    # must be empty: the checkouts below need a clean tree
git checkout --detach console-2026-12-02   # detached, as in section 1: both branches are held by worktrees
./server/.venv39/bin/python qa/simulate_study.py --config qa/configs/study_s_t_c.json --per-channel 8 --seed 2026 \
  --out qa/sim_base 2>&1 | tee qa/sim_base_run.log

git checkout --detach unit-log-2026-12-09
./server/.venv39/bin/python qa/simulate_study.py --config qa/configs/study_s_t_c.json --per-channel 8 --seed 2026 \
  --out qa/sim_new 2>&1 | tee qa/sim_new_run.log

./server/.venv39/bin/python qa/compare_lists.py qa/sim_base qa/sim_new 2>&1 | tee qa/compare_lists_unit_log.log
./server/.venv39/bin/python qa/check_simulation.py qa/sim_new 2>&1 | tee qa/sim_new_check.log
grep -c "refused" qa/sim_new_run.log      # must print 0
```

(`qa/sim_base` and `qa/sim_new` are git-ignored like `qa/sim3`; `--per-channel 8` keeps it short, the default is 40.)

Success, in `qa/compare_lists_unit_log.log`:

* the last line is `LISTS IDENTICAL` (exit code 0); `LISTS DIFFER` names the participant and the list: stop, send the log;
* `first run` shows only `without record` (the base branch has none); `second run` shows `with record` equal to the number of lists,
  and NO `error record`, NO `identity not ready`, NO `ratio differs from moved_share`, NO `h of the wrong size`. An `identity not ready`
  on the first lists of the run is expected only if the hashing thread (about 12 MB checkpoint plus about 50 MB of data files) was not done
  yet; if it appears on more than the first one or two lists, send the log. `error record` lists the error text in the server log
  (`[unit_effect] not recorded: ...`): `grep "unit_effect" qa/sim_new_run.log`.
* a run in which no list was compared ends `NOTHING COMPARED` (exit 1): that is a failure, not a pass;
* `qa/sim_new_check.log` ends `SIMULATION CHECK: PASS (27 of 27 criteria passed)` as on the base.

## 3. One look at a real record (2 min)

```bash
./server/.venv39/bin/python - <<'PY'
import json, zipfile
z = zipfile.ZipFile("qa/sim_new/export.zip")
for line in z.read("events.jsonl").decode().splitlines():
    e = json.loads(line)
    if e["type"] != "recommendations-shown":
        continue
    p = e["payload"] if isinstance(e["payload"], dict) else json.loads(e["payload"])
    r = (p.get("debug") or {}).get("unit_effect")
    if r and not r.get("step_zero") and "error" not in r:
        r["h_f32_b64"] = r["delta_h_f32_b64"] = "..."
        print(json.dumps(r, indent=1)[:3500]); break
print(json.loads(z.read("manifest.json"))["app_identity"]["models"]["TopKSAE-1024"]["files"].keys())
PY
```

Success: a record with `norms.ratio` equal to `norms.moved_share`, up to 20 `gained` and `lost` units with a concept label each, and
the manifest listing `sae_checkpoint`, `item_embeddings`, `item_sae_features`, `concept_labels`, `concept_map`, a `concept_gram:...`,
a `slider_pool:...` and a `text_bridge:...` entry, each with a `sha256` (not `status: missing`). `identity.app.commit` is the HEAD of the branch; `identity.app.code.sha256` is the digest of the code that ran (next section). In a text record, `text.step_norm` is a number and the units of `text.code` are integers.

## 3b. The commit must be the code (1 min)

`identity.app.commit` is HEAD, not the working files. Commit the change, run the study from that commit, then on a clean checkout of it:

```bash
git status --short --untracked-files=no    # empty
./server/.venv39/bin/python qa/code_hash.py
```

The `sha256` and `n_files` must equal `identity.app.code` of the records (the same digest in every record of the study). If they differ, the
process ran code that is not that commit: do not start the study.

## 4. On the study server

* The hashing runs once per worker process, in a thread that a forked worker (`gunicorn --preload`) starts at once, and otherwise at its
  first list request. A list that finds it unfinished is stored with `identity: {"status": "pending"}` (the manifest carries the
  identity anyway). Before the real participants: send one request to each worker, then export and check that no list says `pending`
  (`identity not ready` in `qa/compare_lists.py` counts them). A failed hashing is tried again after a minute.
* If the server image has no `.git` folder, set `APP_COMMIT=<the commit>` in its environment; otherwise `identity.app.commit` is null.
* Run `python -m server.scripts.eventlog dictionary --out docs/data-dictionary.md` only if the event types change; the committed
  dictionary already contains the record's section (a test checks it is current).
