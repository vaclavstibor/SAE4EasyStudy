"""The assertions of ``qa/walkthrough.py --check-events`` run on a real export.

Runs without torch/tensorflow:  python -m pytest --noconftest tests/platform/test_qa_event_export_check.py
The walkthrough itself (Playwright, full app) is Mac-only; see qa/README.md.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.platform.eventlog import build_envelope, export, ingest  # noqa: E402
from server.platform.persistence.db import db  # noqa: E402
from server.plugins.steering.service import audit, export_spec  # noqa: E402,F401
from tests._minimal_app import add_participation, make_app  # noqa: E402
from tests.plugins.steering.test_audit_eventlog import SETTINGS  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "check_event_export", Path(__file__).resolve().parents[2] / "qa" / "check_event_export.py"
)
check_event_export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_event_export)


@pytest.fixture()
def app(tmp_path):
    app = make_app(tmp_path, settings=SETTINGS)
    with app.test_request_context("/"):
        yield app
        db.session.remove()


def _client(pid, type_, payload, i):
    return build_envelope(type_, payload, participation_id=pid, event_id="c%d" % i, source="client", client_seq=i)


def test_check_export_accepts_client_events_and_flags_the_missing_flow(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    ingest(
        [
            _client(pid, "page.lifecycle", {"state": "load", "path": "/x"}, 1),
            _client(pid, "ui.click", {"control": "button"}, 2),
            _client(pid, "net.request", {"request_id": "r1", "method": "GET", "path": "/a"}, 3),
            _client(pid, "net.response", {"request_id": "r1", "ok": True, "duration_ms": 5}, 4),
        ]
    )
    counts, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=2, iterations=2
    )
    assert counts["ui.click"] == 1
    joined = " | ".join(problems)
    # what the browser produced is fine ...
    for fine in ("ui.click", "page.lifecycle", "net.request", "seq gap-free", "event_id unique", "outbox"):
        assert fine not in joined, joined
    # ... and the unfinished study flow is reported
    assert "study-complete" in joined and "elicitation-completed" in joined and "complete" in joined


def test_check_export_flags_missing_browser_events(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    _, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1
    )
    assert any(p.startswith("ui.click") for p in problems)


def _final_event(pid, payload):
    from server.platform.eventlog import stage, transaction

    with transaction():
        stage(build_envelope("final-questionnaire", payload, participation_id=pid))


def _final_payload(mapped, label_to_condition):
    return {"response_id": 1, "answer_count": 4, "answers": {"f1_preference": "A"},
            "forced_choice_conditions": mapped, "label_to_condition": label_to_condition}


def test_check_export_asserts_goals_text_requests_and_the_choice_mapping(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    choices = {"f1_preference": "A", "f2_better_recs": "B"}
    l2c = {"A": "t", "B": "s"}
    good = {"f1_preference": "t", "f2_better_recs": "s"}
    _final_event(pid, _final_payload(good, l2c))
    blob = export.zip_bytes(export.build_export("g1"))
    _, problems = check_event_export.check_export(
        blob, approaches=1, iterations=1, goals=True, text_requests=2,
        forced_choices={"choices": choices, "label_to_condition": l2c},
    )
    joined = " | ".join(problems)
    assert "goal-text" in joined and "text-steering-parsed" in joined  # none were written
    assert "forced choice" not in joined and "forced_choice_conditions" not in joined, joined
    assert "timing columns" not in joined


def test_check_export_flags_a_wrong_choice_mapping(app):
    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    l2c = {"A": "t", "B": "s"}
    _final_event(pid, _final_payload({"f1_preference": "s", "f2_better_recs": "s"}, l2c))
    _, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1,
        forced_choices={"choices": {"f1_preference": "A", "f2_better_recs": "B"}, "label_to_condition": l2c},
    )
    assert any(p.startswith("forced choice f1_preference") for p in problems)
    assert not any(p.startswith("forced choice f2_better_recs") for p in problems)


def test_check_export_asserts_the_rankings_the_marks_and_the_no_change_lists(app):
    """Three-way walk: the rankings mapped back, one example-mark per click, one example-steering-applied per C
    request, and exactly the lists that followed a round without change carry no_steering."""
    from server.platform.eventlog import stage, transaction

    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    l2c = {"A": "c", "B": "s", "C": "t"}
    choices = {"r1_preference": "ABC", "r2_better_recs": "CBA"}
    ranks = {"r1_preference": {"c": 1, "s": 2, "t": 3}, "r2_better_recs": {"t": 1, "s": 2, "c": 3}}
    pairwise = {"r1_preference": {"s_vs_t": "s", "s_vs_c": "c", "t_vs_c": "c"},
                "r2_better_recs": {"s_vs_t": "t", "s_vs_c": "s", "t_vs_c": "t"}}
    with transaction():
        stage(build_envelope("final-questionnaire", {"response_id": 1, "answer_count": 8, "answers": {},
                                                     "rank_conditions": ranks, "rank_pairwise": pairwise,
                                                     "label_to_condition": l2c}, participation_id=pid))
    items = [{"rank": r + 1, "movie_id": 10 + r} for r in range(4)]
    r11 = ({}, {"replaced_share": 0.0, "list_without_step": [10, 11, 12, 13]},
           {"replaced_share": 0.5, "list_without_step": [10, 11, 90, 91]})
    for i, flag in enumerate((False, True, False)):
        with transaction():
            stage(build_envelope("recommendations-shown", {"recommendation_set_id": i, "movie_count": 4,
                                                           "list_id": "recs-single", "items": items,
                                                           "no_steering": flag, **r11[i]}, participation_id=pid))
    blob = export.zip_bytes(export.build_export("g1"))
    _, problems = check_event_export.check_export(
        blob, approaches=1, iterations=1, ranks={"choices": choices, "label_to_condition": l2c},
        example_marks=3, c_requests=2, no_change_lists=1)
    joined = " | ".join(problems)
    assert "ranking" not in joined and "pairwise" not in joined and "label_to_condition" not in joined, joined
    assert "no_steering" not in joined and "replaced_share" not in joined
    assert "example-mark got 0, the walk clicked 3" in joined and "example-steering-applied got 0" in joined
    _, problems = check_event_export.check_export(
        blob, approaches=1, iterations=1, ranks={"choices": {"r1_preference": "BAC"}, "label_to_condition": l2c},
        no_change_lists=2)
    joined = " | ".join(problems)
    assert "ranking r1_preference" in joined and "no_steering 1 lists flagged" in joined


def test_check_export_flags_a_replaced_share_that_disagrees_with_its_list(app):
    from server.platform.eventlog import stage, transaction

    pid = add_participation()
    audit.record_global_reset(participation_id=pid, approach_index=0, iteration=1)
    items = [{"rank": r + 1, "movie_id": 10 + r} for r in range(4)]
    with transaction():
        stage(build_envelope("recommendations-shown", {"recommendation_set_id": 7, "movie_count": 4, "list_id": "x",
                                                       "items": items, "no_steering": True, "replaced_share": 0.25,
                                                       "list_without_step": [10, 11, 12, 99]}, participation_id=pid))
    _, problems = check_event_export.check_export(
        export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1, no_change_lists=1)
    assert any(p.startswith("replaced_share list 7") for p in problems)


def _block_summary_and_order(pid, summary_ids, stored_order, assigned_order):
    """One block confirmed with movies 5 and 7 (final list), its summary, and the order stored at the start (the
    settings run the blocks in the configured order)."""
    from flask import session

    names = [m["name"] for m in SETTINGS["models"]]
    session.update({"participation_id": pid, "approach_order": list(assigned_order), "approach_order_logged": True})
    audit.ensure_study_run(pid, approach_order=stored_order)
    audit.record_event("approach-order-assigned", participation_id=pid, allow_no_approach=True,
                       raw_payload={"approach_order": list(assigned_order), "model_names": names,
                                    "effective_order": [names[i] for i in assigned_order]})
    audit.record_event("preferences-approved", participation_id=pid, approach_index=0, iteration=4,
                       raw_payload={"liked_movies": [7, 5], "is_final_confirmation": True})
    audit.complete_approach_run(0, participation_id=pid, summary={
        "final_liked_count": len(summary_ids), "final_liked_movie_ids": summary_ids})


def test_check_export_flags_a_stale_block_summary_and_a_wrong_stored_order(app):
    """2026-11-28: the summary must be the selection confirmed last (final list included); the order stored at the
    start must be the order assigned and the order of the blocks run."""
    _block_summary_and_order(add_participation("u-bad"), [5], [0, 1], [1, 0])
    _, problems = check_event_export.check_export(export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1)
    assert any(p.startswith("final_liked_count") for p in problems), problems
    assert any(p.startswith("stored order") for p in problems), problems


def test_check_export_accepts_a_right_block_summary_and_stored_order(app):
    _block_summary_and_order(add_participation("u-good"), [5, 7], [0, 1], [0, 1])
    _, problems = check_event_export.check_export(export.zip_bytes(export.build_export("g1")), approaches=1, iterations=1)
    assert not any(p.startswith(("final_liked_count", "stored order")) for p in problems), problems
