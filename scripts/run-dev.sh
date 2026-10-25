#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

# macOS aborts a forked worker that initialises Objective-C classes (e.g. the
# proxy lookup behind a Hugging Face download for STEERING_TEXT_ENCODER).
if [ "$(uname)" = "Darwin" ]; then
  export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
fi

# Download sentence encoders over plain HTTPS: Hugging Face's Xet CDN dropped a
# model download on a home network (2026-10-25). Set HF_HUB_DISABLE_XET=0 to use it.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

exec ./server/.venv39/bin/python -m gunicorn \
  -w "${GUNICORN_WORKERS:-1}" \
  --bind "0.0.0.0:${PORT:-5000}" \
  --timeout "${GUNICORN_TIMEOUT:-0}" \
  --preload \
  --log-level "${GUNICORN_LOG_LEVEL:-info}" \
  --access-logfile - \
  --error-logfile - \
  "server.platform.app:create_app()"
