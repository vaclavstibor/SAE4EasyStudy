"""Neutral "Approach A/B" labels shown to the participant (item 2).

Runs without torch/tensorflow:  python -m pytest --noconftest tests/plugins/steering/test_neutral_labels.py
"""

import json

import pytest
from flask import session

from server.platform.persistence.base_models import Participation
from server.platform.persistence.db import db
from server.plugins.steering.service import assignment
from server.plugins.steering.service import participation as part
from tests._minimal_app import add_participation, make_app

CONF = {
    "enable_comparison": True,
    "comparison_mode": "sequential",
    "randomize_approach_order": True,
    "models": [
        {"id": "s", "name": "Sliders and search", "enabled_modalities": ["sliders"]},
        {"id": "t", "name": "Text only", "enabled_modalities": ["text"]},
    ],
}


def test_neutral_label_follows_order_and_mapping():
    # block 0 runs approach 1, block 1 runs approach 0; approach 0 is "B", approach 1 is "A"
    assert assignment.neutral_label([1, 0], ["B", "A"], 0) == "Approach A"
    assert assignment.neutral_label([1, 0], ["B", "A"], 1) == "Approach B"
    # no mapping / bad index -> None, so the caller can fall back
    assert assignment.neutral_label(None, ["A", "B"], 0) is None
    assert assignment.neutral_label([0, 1], None, 0) is None
    assert assignment.neutral_label([0, 1], ["A", "B"], 5) is None


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path)
    with app.app_context():
        yield app
        db.session.remove()


def test_phase_names_are_neutral_and_cover_both_labels_for_every_participant(app):
    for i in range(12):
        pid = add_participation("u%d" % i)
        participation = db.session.get(Participation, pid)
        order, labels = part.assign_counterbalanced(participation, 2)
        with app.test_request_context("/"):
            session["participation_id"] = pid
            session["approach_order"] = order
            session["approach_order_logged"] = True
            session["approach_labels"] = labels
            names = [part.phase_display_name(CONF, p, fallback="x") for p in (0, 1)]
            assert sorted(names) == ["Approach A", "Approach B"]
            for p in (0, 1):
                # the label belongs to the approach that runs in that block
                assert names[p] == "Approach " + labels[order[p]]
            assert not any(n in ("Sliders and search", "Text only") for n in names)


def test_labels_come_from_the_participation_when_the_session_lost_them(app):
    pid = add_participation("u-lost")
    order, labels = part.assign_counterbalanced(db.session.get(Participation, pid), 2)
    with app.test_request_context("/"):
        session["participation_id"] = pid
        session["approach_order"] = order
        session["approach_order_logged"] = True  # but no approach_labels
        assert part.get_approach_labels() == labels
        assert part.phase_display_name(CONF, 0) == "Approach " + labels[order[0]]
    stored = json.loads(db.session.get(Participation, pid).extra_data)
    assert stored["approach_labels"] == labels


def test_without_assignment_the_configured_name_is_the_fallback(app):
    with app.test_request_context("/"):
        session["approach_order"] = [0, 1]
        session["approach_order_logged"] = True
        assert part.phase_display_name(CONF, 0, fallback="Sliders and search") == "Sliders and search"


def test_steering_page_and_questionnaire_use_the_helper():
    """The title, the 'continue to' button and the questionnaire title are neutral."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "server/plugins/steering"
    controller = (root / "service/session_controller.py").read_text(encoding="utf-8")
    study = (root / "routes/study.py").read_text(encoding="utf-8")
    assert controller.count("phase_display_name(") >= 1
    # inside a sentence ("Continue to ...", "Questionnaire for ..."): the same name, with the article when it is a
    # configured name (approach_naming "names", 2026-12-28)
    assert "next_phase_name = phase_name_in_sentence(" in controller
    assert "current_phase_model_name = phase_name_in_sentence(" in study
