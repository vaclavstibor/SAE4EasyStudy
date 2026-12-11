#!/bin/sh
# Container or Mac with jsdom installed outside the repository:  JSDOM_DIR=/path/with/node_modules sh qa/jsdom/run_all.sh
# Renders the pages, checks every extracted script with node --check, runs the flows. Prints PASS / FAIL lines.
set -e
cd "$(dirname "$0")/../.."
OUT="${JSDOM_OUT:-/tmp/study_ui_jsdom}"; export JSDOM_OUT="$OUT"
python qa/jsdom/mk.py
for f in "$OUT"/*_*.js; do node --check "$f" || echo "SYNTAX ERROR $f"; done
for flow in qa/jsdom/flow_*.js; do echo "== $flow"; node "$flow"; done
