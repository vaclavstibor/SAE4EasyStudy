"""Logic of steering_interface.html, tested without a browser.

Pure functions are cut out of the template source and run in node (skipped when
node is missing); the call structure is checked on the source text.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATE = (
    Path(__file__).resolve().parents[3]
    / "server/plugins/steering/templates/steering_interface.html"
)
SRC = TEMPLATE.read_text(encoding="utf-8")


def _function_source(name):
    """Source of a top-level (8-space indented) function, brace-matched."""
    m = re.search(r"^ {8}(?:async )?function %s\(" % re.escape(name), SRC, re.M)
    assert m, "function %s not found" % name
    i = SRC.index("{", m.end())
    depth = 0
    for j in range(i, len(SRC)):
        depth += {"{": 1, "}": -1}.get(SRC[j], 0)
        if depth == 0:
            return SRC[m.start() : j + 1]
    raise AssertionError("unbalanced braces in %s" % name)


def _node(script):
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True, timeout=30
    )
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@needs_node
def test_a0_commit_sent_snapshot_marks_only_what_was_sent():
    """A-0: a slider moved while the request was in flight stays unsent."""
    script = (
        _function_source("commitSentSnapshot")
        + """
        const sent = {a: 0};
        const live = {a: 0.5, b: 0};
        const snapshot = Object.assign({}, live);   // taken when the payload is built
        live.a = 1.0;                               // moved during the request
        live.c = -1.0;                              // text parsed during the request
        commitSentSnapshot(sent, snapshot);
        // next payload delta is computed against `sent`
        const delta = Object.fromEntries(Object.entries(live)
            .map(([k, v]) => [k, v - (sent[k] || 0)]).filter(([, d]) => Math.abs(d) > 0.001));
        console.log(JSON.stringify({sent, delta}));
        """
    )
    res = _node(script)
    assert res["sent"] == {"a": 0.5, "b": 0}
    assert res["delta"] == {"a": 0.5, "c": -1.0}


def test_a0_fetch_and_render_uses_the_snapshot_not_live_state():
    body = _function_source("fetchAndRender")
    assert "sentSnapshot" in body
    assert "commitSentSnapshot(sentAdjustments, sentSnapshot)" in body
    # the old racy loop over the live state must be gone
    assert not re.search(r"Object\.entries\(featureAdjustments\)\)\s*\{\s*sentAdjustments", body)
    payload = _function_source("buildAdjustmentPayload")
    assert "const sentSnapshot = Object.assign({}, featureAdjustments)" in payload


@needs_node
def test_a19_pending_text_detection():
    script = (
        "let appliedTextQuery = '';"
        + _function_source("pendingTextToApply")
        + """
        console.log(JSON.stringify([
          pendingTextToApply('  more action ', ''),
          pendingTextToApply('more action', 'more action'),
          pendingTextToApply('   ', ''),
          pendingTextToApply(null, ''),
          pendingTextToApply('less gore', 'more action'),
        ]));
        """
    )
    assert _node(script) == ["more action", "", "", "", "less gore"]


def test_a19_get_recommendations_applies_pending_text_first():
    body = _function_source("fetchAndRender")
    apply_at = body.index("applyTextSteering({ implicit: true })")
    # applied before the loading overlay and before the payload is built
    assert apply_at < body.index("loadingOverlay.classList.remove")
    assert apply_at < body.index("buildAdjustmentPayload()")
    assert "pendingTextToApply(" in body
    # a failed or no-match implicit apply stops the fetch instead of dropping the text
    assert re.search(r"if \(!ok\) return;", body)
    # the explicit button must not be flagged implicit
    assert "addEventListener('click', applyTextSteering)" in SRC
    assert "body: JSON.stringify({ query, implicit })" in SRC


def test_a19_server_reads_and_logs_the_implicit_flag():
    root = TEMPLATE.parents[1]
    actions = (root / "routes/steering/actions.py").read_text(encoding="utf-8")
    audit = (root / "service/audit.py").read_text(encoding="utf-8")
    assert 'implicit = data.get("implicit") is True' in actions
    assert "implicit=implicit," in actions
    assert '"implicit": bool(implicit)' in audit
