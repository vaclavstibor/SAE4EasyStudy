# Text bridge: commands for the author's Mac

The interface study's text approach `t` is now `text_evidence = "text-bridge"` with the frozen knobs
(`qa/configs/study_s_vs_t.json`; method: `bench-taste/out/text_bridge_freeze.txt`, test: `bench-taste/out/text_bridge_primary.txt`).
Beta (1.0), k (20), signed OMP, the decoder rows and the step norm (0.264525) are carried by the artifact.
The server MUST run with `STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B` (the artifact refuses another encoder).
All logs go to `qa/*.log` so they can be read in the container. Run from the repository `SAE4EasyStudy/`.

## 1. Artifact (already built; rebuild only if the bench files changed)

```bash
cd SAE4EasyStudy
ls -l server/plugins/steering/data/text_bridge_Qwen3-Embedding-0.6B.npz     # expected: present
# rebuild (numpy; prints the parity check against the bench: cosine 1.000000, 40/40 same atoms)
python ../bench-taste/build_text_bridge_artifact.py ../bench-taste 2>&1 | tee qa/text_bridge_artifact.log
```

## 2. Tests

```bash
cd SAE4EasyStudy
./server/.venv39/bin/python -m pytest -q tests/plugins/steering/test_text_bridge.py tests/plugins/steering/test_text_centroid.py tests/plugins/steering/test_study_configs.py 2>&1 | tee qa/pytest_text_bridge.log
./server/.venv39/bin/python -m pytest -q 2>&1 | tee qa/pytest.log     # the full suite
```

## 3. Latency and memory of the Qwen3 encoder (CPU, one query)

```bash
./server/.venv39/bin/python qa/measure_text_encoder_latency.py --encoder Qwen/Qwen3-Embedding-0.6B 2>&1 | tee qa/text_encoder_latency.log
```

## 4. Start the server (terminal 1)

```bash
cd SAE4EasyStudy
DATABASE_URL=sqlite:///qa.sqlite \
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B \
PORT=5055 \
./scripts/run-dev.sh 2>&1 | tee qa/server.log
curl -s http://localhost:5055/healthz        # prints: ok
```

The first text request loads the encoder (slow); later ones take the latency of step 3 plus a few ms.

## 5. Automatic walkthrough with the study config (terminal 2)

```bash
cd SAE4EasyStudy
QA_ADMIN_EMAIL=qa@example.com QA_ADMIN_PASSWORD=qa-walkthrough QA_SIGNUP=1 \
./server/.venv39/bin/python qa/walkthrough.py --base-url http://localhost:5055 \
  --config qa/configs/study_s_vs_t.json --check-events 2>&1 | tee qa/walkthrough.log
```

Known risk: `walkthrough.py` (check_read_only_sliders, check_sliders_match_text) was written for the old text method
whose sliders showed the parsed values. The text bridge sets NO sliders (`display_adjustments` is empty; the atoms are shown
as read-only bars under the text box). If it reports "expected the read-only slider grid" or similar for approach `t`, send me
`qa/walkthrough.log`; I will adapt the check (not the app).

## 6. Manual walkthrough checklist (screenshots to `qa/screenshots/`, named `tb_<NN>_<what>.png`)

Create the study from `qa/configs/study_s_vs_t.json` in /administration, join it, pass the approach that is the text one
(Approach A or B depending on the random order), then in each round type one request, press the text button, and check:

| # | Request | Expected |
| --- | --- | --- |
| 1 | `dark gritty crime thrillers` | up to 5 signed bars, mostly green (positive); labels are concept names (crime, dark, thriller-like); list changes towards them |
| 2 | `less violence, more romance` | two clauses; bars include red (negative) atoms for the violence clause and green for romance; list: less violent, more romantic |
| 3 | `no horror please` | "no" gives the negative sign; bars mostly red; horror titles drop in the list |
| 4 | `more anime` | green bars with anime-like labels; list shifts to anime |
| 5 | `fewer superhero movies` | "fewer" gives the negative sign; red bars; superhero titles drop |

For each request check:

- the bars are read-only (no slider moves, nothing to drag), at most 5, sorted by size, green right of the centre for positive, red left for negative;
- a second request REPLACES the first (composition_mode replace): the bars and the list reflect only the new text;
- the recommendation list changes after "apply"/next round, and the change is in the direction of the request;
- a request with only stop words (`please`) gives "no match" and no change;
- the browser console shows no error; the response of `/parse-text-steering` has `text_bridge_shown`.

Event log (`/administration` -> export, or `--check-events`): each `text-steering-parsed` of approach `t` has `text_evidence = "text-bridge"`
and `text_bridge` with `form = kernel`, `beta = 1.0`, `k = 20`, `nonneg = false`, `dictionary = decoder`, `atom_kind = decoder`,
`clauses` (query, sign, residual, code), `code` (atom_id, label, signed coef), `residual`, `step_norm` (0.264525 for one clause,
up to about 0.53 for two clauses), `latency_ms` (embed, bridge, omp). Save screenshots of the five requests and of the export row.
