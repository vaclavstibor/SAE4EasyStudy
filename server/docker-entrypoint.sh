#!/bin/sh
set -eu

# A database address that is set but empty (seen on Railway on 2026-12-13: a reference such as
# ${{Postgres.DATABASE_URL}} to a service that does not exist under that name resolves to nothing) would only fail
# later with "Could not parse SQLAlchemy URL". Say it at once, before anything is downloaded.
if [ "${DATABASE_URL+set}" = "set" ] && [ -z "$(printf '%s' "${DATABASE_URL}" | tr -d '[:space:]')" ]; then
  echo "ERROR: DATABASE_URL is set but empty." >&2
  echo "       On Railway: app service, Variables, DATABASE_URL = a reference to the PostgreSQL service," >&2
  echo "       picked from the list after typing \${{ . The name before the dot must be that service's exact name." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Volume persistence (Railway / Docker volume).
# When DATA_ROOT=/data is mounted as a persistent volume, we symlink the
# five state directories into it so they survive container redeploys.
# In plain Docker or local runs DATA_ROOT is empty and this block is a no-op.
# ---------------------------------------------------------------------------
DATA_ROOT="${DATA_ROOT:-/data}"
if [ -d "${DATA_ROOT}" ] && [ "${DATA_ROOT}" != "/" ]; then
  for rel in instance cache plugins/steering/models plugins/steering/data; do
    src="${DATA_ROOT}/${rel}"
    dst="/app/server/${rel}"
    mkdir -p "${src}"
    if [ ! -L "${dst}" ]; then
      rm -rf "${dst}"
      ln -s "${src}" "${dst}"
    fi
  done
  mkdir -p "${DATA_ROOT}/datasets"
  if [ ! -L "/app/server/static/datasets" ]; then
    rm -rf "/app/server/static/datasets"
    ln -s "${DATA_ROOT}/datasets" "/app/server/static/datasets"
  fi
  # DB backups (admin download endpoint + scripts/backup_db.py both default
  # to <repo_root>/backups, which is /app/backups inside the image; symlink
  # it onto the persistent volume so backups survive redeploys).
  mkdir -p "${DATA_ROOT}/backups"
  if [ ! -L "/app/backups" ]; then
    rm -rf "/app/backups"
    ln -s "${DATA_ROOT}/backups" "/app/backups"
  fi
fi

mkdir -p /app/server/instance /app/server/cache /app/server/plugins/steering/models /app/server/plugins/steering/data /app/backups

DATASET_DIR="/app/server/static/datasets/ml-32m-filtered"
MODEL_DIR="/app/server/plugins/steering/models"
DATA_DIR="/app/server/plugins/steering/data"

die_missing_asset() {
  echo "ERROR: missing required asset: $1" >&2
  echo "See README.md -> Manual local asset placement for the study deployment." >&2
  exit 1
}

if [ "${DATASET_BOOTSTRAP:-0}" = "1" ]; then
  if [ -f "${DATASET_DIR}/ratings.csv" ]; then
    echo "Dataset already present at ${DATASET_DIR}, skipping download."
  else
    echo "Bootstrapping dataset from GitHub Releases..."
    python -m server.plugins.steering.bootstrap_dataset
  fi
fi

if [ "${SAE_BOOTSTRAP_MODEL:-0}" = "1" ]; then
  _ckpt_ok=0
  _data_ok=0
  { [ -f "${MODEL_DIR}/TopKSAE-1024.ckpt" ] || [ -f "${MODEL_DIR}/TopKSAE-1024.pt" ]; } && _ckpt_ok=1
  [ -f "${DATA_DIR}/item_sae_features_TopKSAE-1024.pt" ] && _data_ok=1
  if [ "${_ckpt_ok}" = "1" ] && [ "${_data_ok}" = "1" ]; then
    echo "SAE model already present, skipping download."
  else
    echo "Bootstrapping SAE steering model from GitHub Releases..."
    python -m server.plugins.steering.bootstrap_model
  fi
fi

[ -f "${DATASET_DIR}/ratings.csv" ] || die_missing_asset "${DATASET_DIR}/ratings.csv"
[ -f "${DATASET_DIR}/movies.csv" ] || die_missing_asset "${DATASET_DIR}/movies.csv"
[ -f "${DATASET_DIR}/plots.csv" ] || die_missing_asset "${DATASET_DIR}/plots.csv"

if [ ! -f "${MODEL_DIR}/TopKSAE-1024.ckpt" ] && [ ! -f "${MODEL_DIR}/TopKSAE-1024.pt" ]; then
  die_missing_asset "${MODEL_DIR}/TopKSAE-1024.ckpt (or .pt)"
fi

[ -f "${DATA_DIR}/item_sae_features_TopKSAE-1024.pt" ] || die_missing_asset "${DATA_DIR}/item_sae_features_TopKSAE-1024.pt"
[ -f "${DATA_DIR}/item_embeddings.pt" ] || die_missing_asset "${DATA_DIR}/item_embeddings.pt"
[ -f "${DATA_DIR}/llm_labels_TopKSAE-1024_llm.json" ] || die_missing_asset "${DATA_DIR}/llm_labels_TopKSAE-1024_llm.json"
[ -f "${DATA_DIR}/semantic_merged_TopKSAE-1024.json" ] || die_missing_asset "${DATA_DIR}/semantic_merged_TopKSAE-1024.json"

# ---------------------------------------------------------------------------
# Text bridge (the text steering of the thesis). The study's text interface needs the exact artefact the thesis
# tested; without it the server must not start, so that text steering can never fall back to another method.
# TEXT_BRIDGE_REQUIRED=0 turns the check off (only for a deployment without the text interface).
# TEXT_BRIDGE_URL: where to download the artefact when it is missing (e.g. a GitHub Release asset).
# TEXT_BRIDGE_SHA256: the expected hash (default: the artefact of the thesis, sha256 7c7ae1f5cfd2de38...).
# ---------------------------------------------------------------------------
if [ "${TEXT_BRIDGE_REQUIRED:-1}" = "1" ]; then
  [ -n "${STEERING_TEXT_ENCODER:-}" ] || { echo "ERROR: STEERING_TEXT_ENCODER is not set (the study needs Qwen/Qwen3-Embedding-0.6B)" >&2; exit 1; }
  TB_FILE="${DATA_DIR}/text_bridge_$(basename "${STEERING_TEXT_ENCODER}").npz"
  TB_SHA="${TEXT_BRIDGE_SHA256:-7c7ae1f5cfd2de3856e5a627459f9536cecf8b211bc8efadde1ba11f0ba75cf0}"
  if [ ! -f "${TB_FILE}" ] && [ -n "${TEXT_BRIDGE_URL:-}" ]; then
    echo "Downloading the text bridge artefact..."
    python - "${TEXT_BRIDGE_URL}" "${TB_FILE}" <<'PY'
import sys, urllib.request, shutil
url, dst = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(url, timeout=600) as r, open(dst + ".part", "wb") as f:
    shutil.copyfileobj(r, f)
shutil.move(dst + ".part", dst)
PY
  fi
  [ -f "${TB_FILE}" ] || die_missing_asset "${TB_FILE} (set TEXT_BRIDGE_URL or place the file on the volume)"
  TB_GOT="$(python -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "${TB_FILE}")"
  if [ "${TB_GOT}" != "${TB_SHA}" ]; then
    echo "ERROR: ${TB_FILE} has sha256 ${TB_GOT}, expected ${TB_SHA} (not the thesis's text bridge)" >&2
    exit 1
  fi
  echo "Text bridge OK: $(basename "${TB_FILE}") sha256 ${TB_SHA}"
fi

cd /app

echo "Initializing database schema..."
python /app/server/scripts/init_db.py

# The administrator's password from the environment (author, 2026-12-29). With ADMIN_PASSWORD set, the existing account
# ADMIN_EMAIL (default admin@admin.com) signs in with that password after every start; without it nothing is touched
# (server/scripts/set_password.py). A failure (no such account, a password the login form would refuse) is said loudly
# and does not stop the server: a running study must not go down over the researcher's login; neither does a step
# that hangs (a locked row, a database that stops answering), which ends after a minute. The variable is then
# dropped, so the server process does not carry the password.
if [ -n "${ADMIN_PASSWORD:-}" ]; then
  timeout 60 python /app/server/scripts/set_password.py \
    || echo "WARNING: the administrator's password was NOT set from ADMIN_PASSWORD (see the line above)." >&2
fi
unset ADMIN_PASSWORD

# --keep-alive: the host's proxy keeps its connection to the app open and sends the participant's next request on it.
# gunicorn's default closes an idle connection after 2 s; a request sent in that instant is answered 502 by the proxy,
# and a POST is not sent again. Rehearsal on the server, 2026-12-28: all six logged 502 answers followed a pause of
# 1.9 to 2.5 s (of 1,378 POST requests, 127 had such a pause), and one more hit a questionnaire form, whose
# participant saw the proxy's error page. The app now keeps an idle connection longer than a proxy does, so the
# proxy closes first. An idle connection holds no worker thread (gthread keeps it in its poller).
exec python -m gunicorn \
  -w "${GUNICORN_WORKERS:-1}" \
  -k gthread --threads "${GUNICORN_THREADS:-8}" \
  --bind "0.0.0.0:${PORT:-5000}" \
  --timeout "${GUNICORN_TIMEOUT:-300}" \
  --keep-alive "${GUNICORN_KEEPALIVE:-620}" \
  --preload \
  --log-level "${GUNICORN_LOG_LEVEL:-info}" \
  --access-logfile - \
  --error-logfile - \
  "server.platform.app:create_app()"
