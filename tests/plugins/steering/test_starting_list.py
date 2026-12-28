"""Round 1 shows the starting list (study author, 2026-12-01): it is built from the picked movies only, before any
steering, so selecting from it says nothing about the approach. No selection step, the panel is open from the start, the
posters are not selectable; a list request in round 1 needs no confirmation, from round 2 on it still does."""

import pytest

from tests.plugins.steering.flow_env import adjust, client_for, close, make_flow, post, show_first_list
from tests.plugins.steering.test_selection_weight_and_no_change import _settings


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _settings(0))
    yield app, pid, calls
    close(ctx)


def _unconfirmed(client, iteration):
    with client.session_transaction() as s:
        s["iteration"] = iteration
        s["iteration_preferences_approved"] = False


def test_the_first_list_request_needs_no_confirmation(flow):
    app, pid, calls = flow
    client = client_for(app, pid, iteration=1)
    _unconfirmed(client, 1)
    show_first_list(client, calls)
    data = adjust(client, adjustments={"cluster_1": 0.5}, preferences_approved=False)
    assert data["iteration"] == 2
    with client.session_transaction() as s:
        assert s["iteration_preferences_approved"] is False  # the next list asks for its selection again


def test_from_round_2_on_a_request_still_needs_the_confirmation(flow):
    app, pid, calls = flow
    client = client_for(app, pid, iteration=2)
    _unconfirmed(client, 2)
    r = post(client, "/sae_steering/adjust-features", {"adjustments": {"cluster_1": 0.5}, "interaction_mode": "cumulative",
                                                      "liked_movies": [], "preferences_approved": False,
                                                      "excluded_movies": [], "suppressed_features": []}).get_json()
    assert r["status"] == "error" and "confirm your movie selections" in r["message"]
    # 2026-12-28: the refusal is named and says which list the server is on (the page's way back to Continue)
    assert r["code"] == "selection_not_confirmed" and r["iteration"] == 2
    with client.session_transaction() as s:
        assert s["iteration"] == 2  # nothing happened
    assert adjust(client, adjustments={"cluster_1": 0.5})["iteration"] == 3  # confirmed: it goes on


def _page(iteration, **extra):
    from tests.plugins.steering.test_interface_js_logic import _markup
    from tests.plugins.steering.test_study_features import _render

    raw = _render("sliders", ["sliders", "reset"], iteration=iteration, **extra)
    return raw, _markup(raw)


def test_the_page_of_round_1_is_a_select_step_like_every_other_list():
    """Decision D1: the starting list has the select step too (selection_scope every_list); the frame says it is round 1."""
    raw, page = _page(1)
    assert 'data-step="select"' in page and "Select the movies you would like to watch." in page
    assert "round 1 of 3" in page.lower() and "Starting list" not in page and "is-starting" not in page
    assert "let startingList = true;" in raw
    # the control is there, dimmed and inert, until the selection is confirmed
    assert 'id="steering-panel"' in page and " inert" in page.split('id="steering-panel"', 1)[1].split(">", 1)[0]


def test_in_the_legacy_scope_the_starting_list_has_no_select_step():
    raw, page = _page(1, selection_scope="legacy")
    assert 'data-step="steer"' in page and 'data-selection="legacy"' in page
    assert "inert" not in page.split('id="steering-panel"', 1)[1].split(">", 1)[0]


def test_the_page_of_round_2_is_a_select_step_then_a_steer_step():
    raw, page = _page(2)
    assert 'data-step="select"' in page and "let startingList = false;" in raw
    _, steer = _page(2, preferences_approved=True)
    assert 'data-step="steer"' in steer and "Move a slider to say what you want more or less of, then update." in steer
    final, final_markup = _page(4, iteration_locked_final=True)
    assert 'data-step="final"' in final_markup and "This is your final list." in final_markup and "let startingList = false;" in final


def test_the_script_ends_the_starting_list_with_the_first_list():
    from tests.plugins.steering.test_interface_js_logic import _function_source

    assert "leaveStartingList();" in _function_source("fetchAndRender")
    assert "startingList" in _function_source("hasSelectStep")
    assert "!canRequestList()" in _function_source("renderMainButton") or "canRequestList()" in _function_source("renderMainButton")
