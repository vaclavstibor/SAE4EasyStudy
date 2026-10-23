#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

# macOS aborts a forked worker that initialises Objective-C classes (e.g. the
# proxy lookup behind a Hugging Face download for STEERING_TEXT_ENCODER).
if [ "$(uname)" = "Darwin" ]; then
  export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
fi

exec ./server/.venv39/bin/python -m gunicorn \
  -w "${GUNICORN_WORKERS:-1}" \
  --bind "0.0.0.0:${PORT:-5000}" \
  --timeout "${GUNICORN_TIMEOUT:-0}" \
  --preload \
  --log-level "${GUNICORN_LOG_LEVEL:-info}" \
  --access-logfile - \
  --error-logfile - \
  "server.platform.app:create_app()"
