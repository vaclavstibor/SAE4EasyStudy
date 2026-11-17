"""A-3: ``user_touched_features`` must not leak from one approach to the next
(within-subject study) nor from an earlier study run in the same session."""

import ast
from pathlib import Path

STUDY_PY = (
    Path(__file__).resolve().parents[3] / "server/plugins/steering/routes/study.py"
)


def _assigns_empty_touched(func_name):
    tree = ast.parse(STUDY_PY.read_text(encoding="utf-8"))
    func = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func_name
    )
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and getattr(node.targets[0].slice, "value", None) == "user_touched_features"
            and isinstance(node.value, ast.List)
            and not node.value.elts
        ):
            return True
    return False


def test_a3_advance_phase_and_study_start_clear_touched_features_source():
    assert _assigns_empty_touched("_do_advance_phase")
    assert _assigns_empty_touched("show_features")


def test_a3_advance_phase_clears_touched_features_behaviour(test_app, monkeypatch):
    """Needs the app factory (torch/tensorflow): runs on the Mac."""
    from server.plugins.steering.routes import study

    app, _db = test_app
    monkeypatch.setattr(study, "load_user_study_config", lambda _id: {})
    monkeypatch.setattr(study, "normalize_study_config", lambda conf: conf)
    with app.test_request_context("/"):
        from flask import session

        session["user_touched_features"] = [3, 7]
        study._do_advance_phase(1)
        assert session["user_touched_features"] == []
