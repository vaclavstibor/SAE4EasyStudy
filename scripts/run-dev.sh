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

# One process, several threads (gthread). A sync worker reads each connection to the end
# of its request, and with --timeout 0 nothing ever cuts that short: a browser's idle
# pre-connect (or a VS Code port forward) then blocked every other request, and a
# 1 MB static file to a slow client blocked it too (qa 2026-11-17). Threads keep serving.
# The timeout only restarts a worker whose main loop stopped answering the arbiter.
exec ./server/.venv39/bin/python -m gunicorn \
  -w "${GUNICORN_WORKERS:-1}" \
  -k gthread --threads "${GUNICORN_THREADS:-8}" \
  --bind "0.0.0.0:${PORT:-5000}" \
  --timeout "${GUNICORN_TIMEOUT:-300}" \
  --preload \
  --log-level "${GUNICORN_LOG_LEVEL:-info}" \
  --access-logfile - \
  --error-logfile - \
  "server.platform.app:create_app()"
