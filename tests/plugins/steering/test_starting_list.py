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
    with client.session_transaction() as s:
        assert s["iteration"] == 2  # nothing happened
    assert adjust(client, adjustments={"cluster_1": 0.5})["iteration"] == 3  # confirmed: it goes on


def _page(iteration, **extra):
    from tests.plugins.steering.test_interface_js_logic import _markup
    from tests.plugins.steering.test_study_features import _render

    return _render("sliders", ["sliders", "reset"], iteration=iteration, **extra), _markup(
        _render("sliders", ["sliders", "reset"], iteration=iteration, **extra))


def test_the_page_of_round_1_is_the_starting_list():
    raw, page = _page(1)
    assert "Starting list:" in page and "this is where you begin" in page
    assert "Steer them with the controls below, then click Get Recommendations." in page  # the console is under the list (2026-12-02)
    assert "These movies are based only on the movies you picked." in page  # the preregistered line stays whole
    assert 'class="list-head approval-card has-sub is-starting"' in page
    assert 'class="recommendations-section is-starting"' in page
    assert "locked" not in page.split('id="steering-panel"')[0].split("<div class=\"control steering-panel")[-1]
    assert 'id="step2-label" hidden' in page and "let startingList = true;" in raw


def test_the_page_of_round_2_is_step_1_and_step_2():
    raw, page = _page(2)
    assert "Starting list" not in page and "Step 1" in page and "is-starting" not in page
    assert "control steering-panel locked" in page and 'id="step2-label" hidden' not in page
    assert "let startingList = false;" in raw
    final, _ = _page(4)  # the final list: select only
    assert "Final list:" in final and "let startingList = false;" in final


def test_the_script_ends_the_starting_list_with_the_first_list_and_does_not_select_from_it():
    from tests.plugins.steering.test_interface_js_logic import _function_source

    assert "startingList" in _function_source("toggleLikeFromCard")
    assert "leaveStartingList();" in _function_source("fetchAndRender")
    assert "startingList" in _function_source("canRequestList")
    assert "!canRequestList()" in _function_source("updateApprovalUI")
