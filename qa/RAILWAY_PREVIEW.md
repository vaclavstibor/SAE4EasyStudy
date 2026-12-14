# Supervisor preview on Railway (branch `main`)

A separate Railway project for the supervisor's preview. It is not the study: its database is new and is never part of the
study data. Nothing here touches an existing Railway project or database.

Since 2026-12-13 the one current version of the application is the branch `main`: the local test, the Railway preview
and the thesis all refer to it. Earlier working branches are history. The branch `preview-2026-12-12` is kept at the same
commit only until the Railway service is switched to `main`.

## 0. Test locally first (Mac)

Get the newest state and run the tests (expected: no failure):

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
git checkout main
git pull
./scripts/test.sh -q
```

Check that the local dataset is complete. The count must be 8328 (8,328 movies, 8,328 plot texts and 8,328 poster files were
found in the container on 2026-12-13); if it is 8328, nothing needs to be downloaded:

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
ls server/static/datasets/ml-32m-filtered/img | wc -l
```

The count alone is not enough: on 2026-12-13, 37 of the 8,328 poster files were empty on the Mac (MovieLens ids 1 to 63:
Toy Story, Heat, Seven, Twelve Monkeys, Jumanji, ...), so those movies showed a blank card. They were refilled on 2026-12-14
from the dataset archive of release v2.0, which holds all 8,328 posters (SHA-256 verified, none under 2 kB), so the deployed
app, which unpacks that archive, never had the blank cards. This must print "no empty poster file":

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
python3 server/scripts/refill_empty_posters.py
```

Start the app (leave this terminal running):

```bash
cd ~/Downloads/diploma-thesis/SAE4EasyStudy
DATABASE_URL=sqlite:///qa_preview.sqlite STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B PORT=5055 ./scripts/run-dev.sh
```

Open http://localhost:5055/administration, create the administrator account on the first start, and create a NEW study with
the design "Interface comparison" (already chosen; press "Create study"). A study created earlier keeps the configuration it was created
with, so an old study cannot show the 456 features. Then open the participant link of the new study and walk through it with
the list in section 4.

How to confirm that the study uses the catalogue of 456 features:

- The administrator pages show the setup of the stored configuration. In the list of studies (`/administration`) and at the
  top of the study's results page there are three lines: `Slider catalogue: 456 SAE features, intervention-aware names`,
  `Step: SAE feature step`, `Goal: not asked`. The older catalogues read `224 grouped concepts` or `668 grouped concepts`.
- Slider ids start with `feature_`. In the participant page open the browser's developer tools, Console, and run
  `[...document.querySelectorAll('[id^="slider-card-"]')].map(e => e.id).slice(0, 3)`. The result must read
  `slider-card-feature_<n>`. The grouped catalogues give `slider-card-cluster_<n>`.
- A second small line `e.g. <movie>` under a slider name exists only in this catalogue (30 names are shared by 77
  features). In the search box type `animated family`: several sliders with the same name show different movies.
  Nothing shows `Name · feature 123` or a mark after a name: that belongs to the experimental pool, which this study does not use.

The study asks no goal: there is no goal page, no "Your goal" line on the steering page, no goal item in the
questionnaire after a block, and no goal in the recall on the final page. The start page lists four steps.

## 1. What the deployment needs (checked 2026-12-12, catalogue added 2026-12-13)

| File | Where it comes from | Checked |
|---|---|---|
| ml-32m-filtered (ratings, movies, plots) | Release v2.0 `ml-32m-filtered.zip` (DATASET_BOOTSTRAP=1) | in release |
| TopKSAE-1024.ckpt, labels, merged concepts | Release v2.0 | sha256 equal to the thesis's local files |
| item_embeddings.pt, item_sae_features_TopKSAE-1024.pt | Release v2.0 (.xz) | decompressed sha256 equal to the thesis's local files |
| **slider catalogue `intervention_aware` (456 SAE features, one per slider)** | in git (`server/plugins/steering/slider_pools/intervention_aware_TopKSAE-1024.json`) | in the image; sha256 b4e0e862…4724a004; the study's catalogue |
| slider pool `not_mixed` (224 grouped concepts) | in git (`server/plugins/steering/slider_pools/`) | in the image; earlier catalogue, for stored studies |
| **text_bridge_Qwen3-Embedding-0.6B.npz** | Release v2.0, uploaded 2026-12-13 (`gh release upload`: "Successfully uploaded 1 asset to v2.0") | sha256 on the Mac 7c7ae1f5cfd2de3856e5a627459f9536cecf8b211bc8efadde1ba11f0ba75cf0 = the artefact of the thesis |
| Qwen/Qwen3-Embedding-0.6B | Hugging Face, downloaded on the first text request | revision: pin it (step 2) |

The entrypoint now refuses to start when the text bridge file is missing or has another sha256, so text steering can
never fall back to another method. `TEXT_BRIDGE_REQUIRED=0` turns this off (not for the study).

## 2. One-time steps on the Mac (the author)

1. DONE (2026-12-13): the text bridge was added to the existing release v2.0 with
   `gh release upload v2.0 server/plugins/steering/data/text_bridge_Qwen3-Embedding-0.6B.npz -R vaclavstibor/SAE4EasyStudy`
   ("Successfully uploaded 1 asset to v2.0"; `shasum -a 256` of the file on the Mac: 7c7ae1f5cfd2de3856e5a627459f9536cecf8b211bc8efadde1ba11f0ba75cf0).
   It is not a new "latest" release: the bootstrap reads assets from the release tag set below. The release is public, so
   the file (mean review embeddings per movie, no review text) is public. To check the upload from the Mac, download it again
   and compare the sha256 (the file goes to /tmp, not into the repository):

   ```bash
   cd ~/Downloads/diploma-thesis/SAE4EasyStudy
   curl -L -o /tmp/text_bridge_check.npz https://github.com/vaclavstibor/SAE4EasyStudy/releases/download/v2.0/text_bridge_Qwen3-Embedding-0.6B.npz
   shasum -a 256 /tmp/text_bridge_check.npz
   ```
2. Read the encoder revision the thesis used, from the Mac's Hugging Face cache:
   ```bash
   cd ~/Downloads/diploma-thesis/SAE4EasyStudy
   ls ~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/
   ```
   One folder name (a 40-character hash) = `STEERING_TEXT_ENCODER_REVISION`. If there are several, take the one in
   `~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/refs/main`.

## 3. Railway settings

New project (e.g. `sae4easystudy-preview`), service from GitHub repo `vaclavstibor/SAE4EasyStudy`, branch `main`
(Settings, Source, Branch), root `/`, builder Dockerfile, healthcheck path `/healthz`. Add a PostgreSQL service in the
same project (new, empty, named `Postgres`). Add a volume mounted at `/data` on the app service (at least 5 GB). Memory:
at least 4 GB (torch + Qwen3 0.6B on CPU).

The variables below belong to the **app service** (the one built from GitHub), never to the Postgres service. If Railway
warns "Postgres will lose Railway support. You are changing the variables of Postgres by hand", the block was pasted into
the wrong service: discard that change (or, for this new empty database, delete the Postgres service and add a fresh one).
A database service that has lost its own variables (its Variables tab no longer lists `DATABASE_URL`, `PGUSER`,
`PGPASSWORD`; seen on 2026-12-14) cannot be referenced any more and its password is gone with them: do not type the
variables back by hand, delete that service and add a new PostgreSQL database (`+ New`, Database), then leave its
variables alone.

Paste this into the app service: Variables, Raw Editor. The block has no `APP_SECRET_KEY` on purpose: without it the
app makes a random key at the first start and keeps it on the volume (`/data/instance/secret_key`). To set your own,
add `APP_SECRET_KEY` with the
output of `python3 -c "import secrets; print(secrets.token_hex(32))"` run on the Mac (never a text copied from a
document: the app treats `change-me` and `PASTE_A_RANDOM_STRING_HERE` as unset). The name before the dot in the first
line is the database service's exact name; pick the reference from the list that opens after typing `${{`.

```
DATABASE_URL=${{Postgres.DATABASE_URL}}
DATA_ROOT=/data
HF_HOME=/data/hf
HF_HUB_DISABLE_XET=1
DATASET_BOOTSTRAP=1
DATASET_GITHUB_REPO=vaclavstibor/SAE4EasyStudy
DATASET_RELEASE_TAG=v2.0
SAE_BOOTSTRAP_MODEL=1
SAE_MODEL_GITHUB_REPO=vaclavstibor/SAE4EasyStudy
SAE_MODEL_RELEASE_TAG=v2.0
STEERING_TEXT_ENCODER=Qwen/Qwen3-Embedding-0.6B
TEXT_BRIDGE_URL=https://github.com/vaclavstibor/SAE4EasyStudy/releases/download/v2.0/text_bridge_Qwen3-Embedding-0.6B.npz
GUNICORN_WORKERS=1
RAILWAY_HEALTHCHECK_TIMEOUT_SEC=900
```

The same block for the JSON tab of the Raw Editor (Railway documents that the editor takes JSON, not its exact
shape; if it refuses this object, use the ENV form above):

```json
{
  "DATABASE_URL": "${{Postgres.DATABASE_URL}}",
  "DATA_ROOT": "/data",
  "HF_HOME": "/data/hf",
  "HF_HUB_DISABLE_XET": "1",
  "DATASET_BOOTSTRAP": "1",
  "DATASET_GITHUB_REPO": "vaclavstibor/SAE4EasyStudy",
  "DATASET_RELEASE_TAG": "v2.0",
  "SAE_BOOTSTRAP_MODEL": "1",
  "SAE_MODEL_GITHUB_REPO": "vaclavstibor/SAE4EasyStudy",
  "SAE_MODEL_RELEASE_TAG": "v2.0",
  "STEERING_TEXT_ENCODER": "Qwen/Qwen3-Embedding-0.6B",
  "TEXT_BRIDGE_URL": "https://github.com/vaclavstibor/SAE4EasyStudy/releases/download/v2.0/text_bridge_Qwen3-Embedding-0.6B.npz",
  "GUNICORN_WORKERS": "1",
  "RAILWAY_HEALTHCHECK_TIMEOUT_SEC": "900"
}
```

Railway does not document whether a paste into the Raw Editor replaces the variables already there: read the staged
changes before pressing Deploy. Without the `DATABASE_URL` line the app runs on SQLite in `/data/instance/db.sqlite`
(on the volume), which is how every test and the Mac instance run; PostgreSQL has not been run with this app yet.

The same variables as a table (`STEERING_TEXT_ENCODER_REVISION` pins the encoder version: optional for the preview, set
it for the study):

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
| APP_SECRET_KEY | optional: a random string (`python3 -c "import secrets; print(secrets.token_hex(32))"`); unset = the app makes one on the volume |
| GUNICORN_WORKERS | `1` |
| RAILWAY_HEALTHCHECK_TIMEOUT_SEC | `900` (the first start downloads about 220 MB before the port opens; Railway's default is 300) |

Do not set `EASYSTUDY_ALLOW_SIGNUP`. Sign-up is open only while the database has no account, so **create the
administrator account immediately after the first deploy** (`/auth/signup` or the sign-in page), before sharing any link.
Then create the study from `/administration` with the design "Interface comparison", which is already chosen (the same as
`qa/configs/study_s_t_c_feature.json`: SAE feature step, one step of length 0.1322625 per action, slider catalogue of
456 SAE features) and copy the participant join link (direct entry) for the supervisor.

The text bridge file is the same for both catalogues and is not rebuilt: the catalogue only names the dictionary
directions that a text or example step used.

Deploy log must show: `Text bridge OK: text_bridge_Qwen3-Embedding-0.6B.npz sha256 7c7ae1f5…` and the gunicorn start.

If the deploy fails:

| Deploy log | Cause | Fix |
|---|---|---|
| `ERROR: missing required asset: /app/server/static/datasets/ml-32m-filtered/ratings.csv` and no line `Bootstrapping dataset from GitHub Releases...` before it | the app service has no variables (`DATASET_BOOTSTRAP` is not `1`); seen on 2026-12-13 | set the variables above on the app service and redeploy |
| `ERROR: missing required asset: ... TopKSAE-1024.ckpt` | `SAE_BOOTSTRAP_MODEL` is not `1` | same |
| `ERROR: STEERING_TEXT_ENCODER is not set` or `missing required asset: ... text_bridge_...npz` | `STEERING_TEXT_ENCODER` or `TEXT_BRIDGE_URL` missing | same |
| `[startup] SQLAlchemy backend:` with nothing after the colon, then `Could not parse SQLAlchemy URL from given URL string` (from the next version on: `ERROR: DATABASE_URL is set but empty.`) | `DATABASE_URL` of the app service resolves to an empty string: the reference names a database service that does not exist under that name (seen on 2026-12-13 after the PostgreSQL service was recreated) | app service, Variables, `DATABASE_URL`: type `${{` and pick the PostgreSQL service and its `DATABASE_URL` from the list; add a PostgreSQL service first if there is none; redeploy |
| healthcheck fails although the log shows downloads | the first start downloads about 220 MB within the 5-minute window | redeploy once; with the volume at `/data` the files are kept |

The release v2.0 is public (checked 2026-12-13: seven assets, the text bridge among them), so no GitHub token is needed.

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
      request can take ~30 s while the encoder downloads); the bars carry the new feature names; a name of a feature
      outside the 456 is followed by "°" and one line "° This name is less certain." stands under the bars
- [ ] no goal page, no goal line and no goal item anywhere
- [ ] example-based: "More like this" / "Less like this" marks move the list
- [ ] questionnaire, final best/worst comparison, finish page
- [ ] refresh in the middle of a round keeps the state; after a redeploy the study and the participant's data are still there
- [ ] administration: the export downloads and contains this participant's events; the participant's journey names
      each moved feature with its number (e.g. "(feature 123)") for slider moves, text requests and example steps

Report the deployed commit (`git rev-parse --short HEAD` on `main`) with the URL.
