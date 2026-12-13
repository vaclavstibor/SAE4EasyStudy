# Supervisor preview on Railway (branch `preview-2026-12-12`)

A separate Railway project for the supervisor's preview. It is not the study: its database is new and is never part of the
study data. Nothing here touches an existing Railway project or database.

## 0. Test locally first (Mac)

```bash
cd SAE4EasyStudy                      # the app repository, not the thesis repository
git fetch origin
git checkout --detach origin/preview-2026-12-12
./scripts/test.sh -q                  # expected: no failure
```
Start the app as usual, open `/administration`, create a study with the first design ("Interface study with three
approaches") and walk through it with the list in section 4. A study created before this branch keeps the catalogue
it was created with; create a new one to see the 456 features.

## 1. What the deployment needs (checked 2026-12-12, catalogue added 2026-12-13)

| File | Where it comes from | Checked |
|---|---|---|
| ml-32m-filtered (ratings, movies, plots) | Release v2.0 `ml-32m-filtered.zip` (DATASET_BOOTSTRAP=1) | in release |
| TopKSAE-1024.ckpt, labels, merged concepts | Release v2.0 | sha256 equal to the thesis's local files |
| item_embeddings.pt, item_sae_features_TopKSAE-1024.pt | Release v2.0 (.xz) | decompressed sha256 equal to the thesis's local files |
| **slider catalogue `intervention_aware` (456 SAE features, one per slider)** | in git (`server/plugins/steering/slider_pools/intervention_aware_TopKSAE-1024.json`) | in the image; sha256 b4e0e862…4724a004; the study's catalogue |
| slider pool `not_mixed` (224 grouped concepts) | in git (`server/plugins/steering/slider_pools/`) | in the image; earlier catalogue, for stored studies |
| **text_bridge_Qwen3-Embedding-0.6B.npz** | **NOT in any release yet**: upload it (step 2) | sha256 7c7ae1f5…0ba75cf0 = the artefact of the thesis |
| Qwen/Qwen3-Embedding-0.6B | Hugging Face, downloaded on the first text request | revision: pin it (step 2) |

The entrypoint now refuses to start when the text bridge file is missing or has another sha256, so text steering can
never fall back to another method. `TEXT_BRIDGE_REQUIRED=0` turns this off (not for the study).

## 2. One-time steps on the Mac (the author)

1. Add the text bridge to the existing release v2.0 (do NOT make a new "latest" release: the bootstrap reads assets from
   the release tag set below):
   ```bash
   cd SAE4EasyStudy
   shasum -a 256 server/plugins/steering/data/text_bridge_Qwen3-Embedding-0.6B.npz   # must start with 7c7ae1f5cfd2de38
   gh release upload v2.0 server/plugins/steering/data/text_bridge_Qwen3-Embedding-0.6B.npz -R vaclavstibor/SAE4EasyStudy
   ```
   (`-R` names the repository; without it `gh` stops with "No default remote repository has been set".)
   (Or upload it in the browser: GitHub, Releases, v2.0, Edit, attach the file.) Note: the release is public, so the file
   (mean review embeddings per movie, no review text) becomes public.
2. Read the encoder revision the thesis used, from the Mac's Hugging Face cache:
   ```bash
   ls ~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/
   ```
   One folder name (a 40-character hash) = `STEERING_TEXT_ENCODER_REVISION`. If there are several, take the one in
   `~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/refs/main`.

## 3. Railway settings

New project (e.g. `sae4easystudy-preview`), service from GitHub repo `vaclavstibor/SAE4EasyStudy`, branch
`preview-2026-12-12`, root `/`, builder Dockerfile, healthcheck path `/healthz`. Add a PostgreSQL service in the same
project (new, empty). Add a volume mounted at `/data` (at least 5 GB). Memory: at least 4 GB (torch + Qwen3 0.6B on CPU).

Variables of the app service:

| Variable | Value |
|---|---|
| DATABASE_URL | `${{Postgres.DATABASE_URL}}` (the preview's own database) |
| DATA_ROOT | `/data` |
| HF_HOME | `/data/hf` (the encoder is downloaded once onto the volume) |
| HF_HUB_DISABLE_XET | `1` |
| DATASET_BOOTSTRAP | `1` |
| DATASET_GITHUB_REPO | `vaclavstibor/SAE4EasyStudy` |
| DATASET_RELEASE_TAG | `v2.0` |
| SAE_BOOTSTRAP_MODEL | `1` |
| SAE_MODEL_GITHUB_REPO | `vaclavstibor/SAE4EasyStudy` |
| SAE_MODEL_RELEASE_TAG | `v2.0` |
| STEERING_TEXT_ENCODER | `Qwen/Qwen3-Embedding-0.6B` |
| STEERING_TEXT_ENCODER_REVISION | the hash from step 2.2 |
| TEXT_BRIDGE_URL | `https://github.com/vaclavstibor/SAE4EasyStudy/releases/download/v2.0/text_bridge_Qwen3-Embedding-0.6B.npz` |
| APP_SECRET_KEY | a random string (`python3 -c "import secrets; print(secrets.token_hex(32))"`) |
| GUNICORN_WORKERS | `1` |

Do not set `EASYSTUDY_ALLOW_SIGNUP`. Sign-up is open only while the database has no account, so **create the
administrator account immediately after the first deploy** (`/auth/signup` or the sign-in page), before sharing any link.
Then create the study from `/administration` with the first design, "Interface study with three approaches" (the same as
`qa/configs/study_s_t_c_feature.json`: SAE feature step, one step of length 0.1322625 per action, slider catalogue of
456 SAE features) and copy the participant join link (direct entry) for the supervisor.

The text bridge file is the same for both catalogues and is not rebuilt: the catalogue only names the dictionary
directions that a text or example step used.

Deploy log must show: `Text bridge OK: text_bridge_Qwen3-Embedding-0.6B.npz sha256 7c7ae1f5…` and the gunicorn start.

## 4. Acceptance on the deployed URL (a person in a browser; a healthcheck is not enough)

One preview participant through all three approaches, at 1280 x 600, 1280 x 720 and 1440 x 900:

- [ ] every movie title is shown whole under its poster (wrapped, no "…"), year below; long ones to look for:
      *The Assassination of Jesse James by the Coward Robert Ford*, *Eternal Sunshine of the Spotless Mind*,
      *Pirates of the Caribbean: …*, *Harry Potter and the …*; elicitation grid, all lists, the recall in the questionnaire
- [ ] two complete rows of recommendations; posters aligned at the top of each row; plot on hover and on keyboard focus
- [ ] sliders move the list; previous adjustments listed
- [ ] slider catalogue: 16 sliders on the first screen, each a different feature; names read as what the slider adds
      (e.g. "Animated Family Adventures"); a feature that shares its name with another one shows a second small line
      "e.g. <movie>" (search "animated family" to see several); every name is readable, none is cut in a way that hides
      the difference
- [ ] search: "war", "comedy", "sci" return sliders from the 456 features; adding one and moving it changes the list
- [ ] several sliders moved in one round change the list once (one step), and "Reset" returns the starting list
- [ ] text: a two-clause request (e.g. "more slow sci-fi, less romance") moves the list and shows the bars (first text
      request can take ~30 s while the encoder downloads); the bars carry the new feature names
- [ ] example-based: "More like this" / "Less like this" marks move the list
- [ ] questionnaire, final best/worst comparison, finish page
- [ ] refresh in the middle of a round keeps the state; after a redeploy the study and the participant's data are still there
- [ ] administration: the export downloads and contains this participant's events

Report the deployed commit (`git rev-parse --short HEAD` of the branch) with the URL.
