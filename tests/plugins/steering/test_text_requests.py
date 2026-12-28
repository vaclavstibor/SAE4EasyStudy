"""Condition T: the requests of a block add up (study author, 2026-12-01).

The merge rule (repeat, cancel, append, order), the one-request regression (the vector is bit-identical to the old
single request's), the route flow (apply = draft, apply again replaces it, Get Recommendations commits it, a chip's x
removes a clause, a block starts empty) and what is logged. Runs without torch: the bridge is the toy artifact of
test_text_bridge, the recommender and the text modality are stubbed (tests/plugins/steering/flow_env.py)."""

import json

import numpy as np
import pytest

from server.platform.eventlog.models import StudyEvent
from server.plugins.steering.modalities.base import SteeringResult
from server.plugins.steering.recommendation import text_bridge as tb
from server.plugins.steering.service import iteration_controller as ic
from server.plugins.steering.service import text_requests as tr
from tests.plugins.steering.flow_env import adjust, client_for, close, make_flow, post, show_first_list
from tests.plugins.steering.test_interface_js_logic import _function_source, _node, needs_node
from tests.plugins.steering.test_text_bridge import CFG, _setup, _table

PARSE = "/sae_steering/parse-text-steering"


def C(query, sign=1, count=1):
    return {"phrase": ("more " if sign > 0 else "less ") + query, "query": query, "sign": sign, "count": count}


# ---- the merge rule --------------------------------------------------------------------------------------


def test_asking_again_adds_one_more_step():
    assert tr.merge_clause([C("space")], C("space")) == [C("space", 1, 2)]
    assert tr.merge_clause([C("space", 1, 2)], C("space")) == [C("space", 1, 3)]


def test_the_same_text_is_found_after_lower_case_and_white_space():
    assert tr.merge_clause([C("Slow  Science Fiction")], C("slow science\nfiction"))[0]["count"] == 2


def test_the_opposite_sign_takes_one_step_back_and_removes_the_clause_at_zero():
    assert tr.merge_clause([C("action")], C("action", -1)) == []  # "less action" after "more action" cancels it
    assert tr.merge_clause([C("action", 1, 2)], C("action", -1)) == [C("action", 1, 1)]
    assert tr.merge_clause([C("action", -1)], C("action", 1)) == []  # and the other way round


def test_a_new_clause_is_appended_and_the_order_is_the_order_asked():
    active = [C("space"), C("romance", -1)]
    merged = tr.commit(active, [C("comedy"), C("space"), C("noir")])
    assert [(e["query"], e["sign"], e["count"]) for e in merged] == [
        ("space", 1, 2), ("romance", -1, 1), ("comedy", 1, 1), ("noir", 1, 1)]
    assert active == [C("space"), C("romance", -1)]  # the input is not changed


def test_two_equal_clauses_of_one_request_count_twice_and_cancel_inside_one_request():
    assert tr.commit([], [C("space"), C("space")]) == [C("space", 1, 2)]
    assert tr.commit([], [C("space"), C("space", -1)]) == []


def test_acting_marks_what_the_draft_changed_and_drops_what_it_cancelled():
    acting = tr.acting([C("space"), C("action")], [C("space"), C("action", -1), C("noir")])
    assert [(e["query"], e["count"], e["new"]) for e in acting] == [("space", 2, True), ("noir", 1, True)]
    assert tr.canonical(tr.commit([C("slow science fiction", 1, 2), C("action", -1)], [])) == (
        "more: slow science fiction x2; less: action")


def test_removing_a_clause_removes_every_count_from_the_active_clauses_and_the_draft():
    active, draft = tr.remove_clause([C("space", 1, 3), C("noir")], [C("space"), C("comedy")], "space")
    assert active == [C("noir")] and draft == [C("comedy")]


# ---- the vector: one request is what it was; counts repeat the step -------------------------------------------


def _request(text, table, art, ss, rows, **kw):
    return tb.request_step(text, lambda q: table[q], art, ss.items, rows, {**CFG, **kw.pop("cfg", {})},
                           1.0, **kw)


@pytest.mark.parametrize("text", ["more space but less romance", "space", "less comedy, more space, no romance"])
def test_with_one_request_the_vector_is_bit_identical_to_the_old_one(text):
    ss, art, rows = _setup()
    table = _table(art)
    old = _request(text, table, art, ss, rows)
    new = _request("", table, art, ss, rows, clauses=[dict(c, count=1) for c in tb.parse_clauses(text, CFG["stoplist"])])
    for key in ("step", "f", "D"):
        assert np.array_equal(old[key], new[key]), key
    assert [(c["query"], c["sign"], c["code"]) for c in old["clauses"]] == [
        (c["query"], c["sign"], c["code"]) for c in new["clauses"]]
    assert old["code"] == new["code"] and old["residual"] == new["residual"]


def test_a_count_repeats_the_clauses_step_and_the_bars_show_it():
    ss, art, rows = _setup()
    table = _table(art)
    one = _request("space", table, art, ss, rows)
    two = _request("", table, art, ss, rows, clauses=[dict(tb.parse_clauses("space")[0], count=2)])
    assert np.array_equal(two["step"], 2 * one["step"])
    assert two["code"][0]["coef"] == 2 * one["code"][0]["coef"]


def test_a_clause_and_its_opposite_cancel_exactly_and_leave_no_bar():
    ss, art, rows = _setup()
    table = _table(art)
    clauses = [dict(c, count=1) for c in tb.parse_clauses("space")] + [dict(c, count=1) for c in tb.parse_clauses("less space")]
    out = _request("", table, art, ss, rows, clauses=clauses)
    assert not np.any(out["step"]) and tb.top_shown(out["code"], 5) == []


# ---- the routes ------------------------------------------------------------------------------------------------


def _settings():
    model = {"id": "t", "name": "T", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": "text",
             "enabled_modalities": ["text", "reset"], "selection_signal_weight": 0, "text_evidence": "text-bridge",
             "text_bridge": {"form": "kernel", "k": 3, "nonneg": False, "dictionary": "decoder", "top_n": 5}}
    other = {"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": "sliders",
             "enabled_modalities": ["sliders", "reset"], "selection_signal_weight": 0}
    return {"models": [model, other], "comparison_mode": "sequential", "enable_comparison": True,
            "randomize_approach_order": False, "reranking_strategy": "latent-centroid", "num_iterations": 3,
            "num_recommendations": 20, "selection_signal_weight": 0,
            "allow_finish_early": True}  # test_finish_early.py: "Finish with this list" is an option of the study page


class FakeText:
    """The text modality with a toy bridge: one unit atom per clause text, its weight the sign times the count."""

    def apply(self, data, *, conf, active_model):
        entries = data.get("text_clauses") or []
        clauses, code = [], []
        for e in entries:
            ck = [{"atom_id": "u_" + e["query"], "label": e["query"].title(), "coef": float(e["sign"] * e.get("count", 1)),
                   "coef_raw": float(e["sign"])}]
            clauses.append({"query": e["query"], "sign": e["sign"], "residual": 0.1, "code": ck, "pool": "all"})
            code += ck
        shown = tb.top_shown(code, 5)
        return SteeringResult(features=[], adjustments={}, metadata={
            "query": data.get("query"), "matched": len(clauses), "display_only": True, "display_adjustments": {},
            "segments": [{"text": c["query"], "direction": c["sign"]} for c in clauses],
            "text_bridge_shown": [{"id": c["atom_id"], "label": c["label"], "coef": c["coef"], "atoms": []} for c in shown],
            "text_bridge": {"clauses": clauses, "code": code, "step_norm": 1.0, "residual": 0.1},
        })


@pytest.fixture()
def flow(tmp_path, monkeypatch):
    from server.plugins.steering.routes.steering import actions

    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, _settings())
    monkeypatch.setattr(actions, "get_modality_strategy", lambda name: FakeText())
    seen = type("Seen", (list,), {})()
    monkeypatch.setattr(ic, "_with_text_vector", lambda params, conf, cfg, query, clauses=None: (
        seen.append({"query": query, "clauses": clauses}) or (dict(params, text_vector=[float(
            sum(c["sign"] * c["count"] for c in clauses or []))]) if query else params)))
    without = []
    monkeypatch.setattr(ic, "_replaced_share", lambda recs, changed, without_step, **kw: (
        without.append(without_step) or {"replaced_share": 0.0, "list_without_step": []}))
    seen.without = without
    yield app, pid, calls, seen
    close(ctx)


def _acted(seen):
    """(query, [(clause text, sign, count)]) the list request acted with."""
    last = seen[-1]
    return last["query"], [(c["query"], c["sign"], c["count"]) for c in last["clauses"] or []]


def _state(client):
    with client.session_transaction() as s:
        return s.get("text_requests")


def _t_client(app, pid):
    client = client_for(app, pid, phase=0)
    with client.session_transaction() as s:
        s["iteration"] = 1
    return client


def test_apply_makes_the_draft_and_applying_again_replaces_it(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    r = post(client, PARSE, {"query": "more slow science fiction, less action"}).get_json()
    assert r["status"] == "ok" and r["requests"]["active"] == []
    assert [(e["query"], e["sign"], e["count"]) for e in r["requests"]["acting"]] == [
        ("slow science fiction", 1, 1), ("action", -1, 1)]
    r = post(client, PARSE, {"query": "more comedy"}).get_json()  # a rephrase: the first request is gone
    assert [e["query"] for e in r["requests"]["acting"]] == ["comedy"]
    assert [b["label"] for b in r["text_bridge_shown"]] == ["Comedy"]
    assert _state(client)["draft"]["text"] == "more comedy" and _state(client)["active"] == []


def test_get_recommendations_commits_the_draft_and_requests_add_up_over_the_rounds(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    show_first_list(client, calls)
    post(client, PARSE, {"query": "more slow science fiction, less action"})
    data = adjust(client)
    assert _acted(seen) == ("more: slow science fiction; less: action", [("slow science fiction", 1, 1), ("action", -1, 1)])
    assert [e["count"] for e in data["text_requests"]["active"]] == [1, 1] and data["text_requests"]["draft_text"] == ""
    # round 2: the same clause again adds a step, a new one is appended, and the earlier ones keep acting
    post(client, PARSE, {"query": "more slow science fiction, more noir"})
    r = post(client, PARSE, {"query": "more slow science fiction, more noir"}).get_json()
    assert [(e["query"], e["count"], e["new"]) for e in r["requests"]["acting"]] == [
        ("slow science fiction", 2, True), ("action", 1, False), ("noir", 1, True)]
    assert {b["label"]: b["coef"] for b in r["text_bridge_shown"]}["Slow Science Fiction"] == 2.0
    adjust(client)
    assert _acted(seen)[1] == [("slow science fiction", 1, 2), ("action", -1, 1), ("noir", 1, 1)]
    # round 3: "more action" takes back the earlier "less action": the clause is gone
    post(client, PARSE, {"query": "more action"})
    adjust(client)
    assert _acted(seen)[1] == [("slow science fiction", 1, 2), ("noir", 1, 1)]  # cancelled: no clause left for action
    # a round without a new request keeps them all acting, and says nothing changed
    assert adjust(client)["steering_changed"] is False and _acted(seen)[1] == [("slow science fiction", 1, 2), ("noir", 1, 1)]
    # the list "without this round's change" is made from the clauses that acted at the previous list (not a re-parsed string)
    assert [(c["query"], c["count"]) for c in seen.without[1]["text_clauses"]] == [("slow science fiction", 1), ("action", 1)]
    assert [(c["query"], c["count"]) for c in seen.without[-1]["text_clauses"]] == [("slow science fiction", 2), ("noir", 1)]


def test_the_old_replace_is_gone_but_one_request_acts_as_before(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    show_first_list(client, calls)
    post(client, PARSE, {"query": "less violence, more romance"})
    adjust(client)
    # with exactly one request in the block the acting clauses are that request's clauses, once each, in order
    assert _acted(seen)[1] == [("violence", -1, 1), ("romance", 1, 1)]


def test_a_request_with_no_clause_changes_nothing(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    post(client, PARSE, {"query": "more comedy"})
    r = post(client, PARSE, {"query": "please"}).get_json()
    assert r["status"] == "no-match" and [e["query"] for e in r["requests"]["acting"]] == ["comedy"]
    assert _state(client)["draft"]["text"] == "more comedy"


def test_removing_a_chip_is_its_own_event_and_acts_with_the_next_list(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    show_first_list(client, calls)
    post(client, PARSE, {"query": "more slow science fiction, less action"})
    adjust(client)
    post(client, PARSE, {"query": "more noir"})
    r = post(client, "/sae_steering/remove-text-clause", {"key": "action"}).get_json()
    assert r["removed"] is True and [e["query"] for e in r["requests"]["acting"]] == ["slow science fiction", "noir"]
    assert [e["query"] for e in r["requests"]["active"]] == ["slow science fiction"]  # still not listed: it acted before
    assert len(seen) == 1  # nothing acted yet
    adjust(client)
    assert _acted(seen)[1] == [("slow science fiction", 1, 1), ("noir", 1, 1)]
    (event,) = StudyEvent.query.filter_by(participation_id=pid, type="text-clause-removed").all()
    assert event.payload["removed"][0]["query"] == "action" and event.payload["requests"]["acting_text"] == (
        "more: slow science fiction; more: noir")
    # removing what is not there is a no-op, and it is not logged
    assert post(client, "/sae_steering/remove-text-clause", {"key": "nothing"}).get_json()["removed"] is False
    assert StudyEvent.query.filter_by(participation_id=pid, type="text-clause-removed").count() == 1


def test_a_block_starts_with_no_requests_and_reset_clears_them(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    post(client, PARSE, {"query": "more comedy"})
    adjust(client)
    assert [e["query"] for e in _state(client)["active"]] == ["comedy"]
    with client.session_transaction() as s:
        s["user_study_guid"] = "g2"  # another block or study: the state is scoped by (study, block) and starts empty
    r = post(client, PARSE, {"query": "more noir"}).get_json()
    assert [e["query"] for e in r["requests"]["active"]] == [] and [e["query"] for e in r["requests"]["acting"]] == ["noir"]
    with client.session_transaction() as s:
        s["user_study_guid"] = "g1"
    assert post(client, "/sae_steering/reset", {"scope": "all-features", "trigger": "manual-ui-reset"}).get_json()["status"] == "ok"
    with client.session_transaction() as s:
        assert "text_requests" not in s


def test_the_logs_carry_the_draft_the_state_after_and_the_clauses_that_acted(flow):
    app, pid, calls, seen = flow
    client = _t_client(app, pid)
    show_first_list(client, calls)
    post(client, PARSE, {"query": "more slow science fiction, less action", "trigger": "button"})
    post(client, PARSE, {"query": "more noir", "trigger": "enter"})
    adjust(client)
    first, second = StudyEvent.query.filter_by(participation_id=pid, type="text-steering-parsed").order_by(StudyEvent.seq)
    assert first.payload["query"] == "more slow science fiction, less action"
    assert [(c["query"], c["sign"]) for c in first.payload["text_bridge"]["clauses"]] == [
        ("slow science fiction", 1), ("action", -1)]
    assert first.payload["requests"]["draft"][0]["query"] == "slow science fiction"
    assert second.payload["requests"]["active_before"] == []
    assert second.payload["requests"]["acting_text"] == "more: noir"
    # the request counts as one request holding its own concepts, not the whole state's
    assert [c["label"] for c in second.payload["text_bridge"]["code"]] == ["Noir"]
    assert second.payload["composition_mode"] == "accumulate"
    (listed,) = StudyEvent.query.filter_by(participation_id=pid, type="feature-adjustment").all()
    assert listed.payload["text_requests"]["acted_text"] == "more: noir"
    assert listed.payload["text_requests"]["draft_committed"][0]["query"] == "noir"


def test_the_other_text_modes_keep_replacing(flow):
    """Only the text bridge accumulates: the old modes' state is the single request in force."""
    app, pid, calls, seen = flow
    client = client_for(app, pid, phase=1)  # the sliders block: no text bridge
    with client.session_transaction() as s:
        s["last_text_steering"] = {"scope": "g1:1", "query": "x", "adjustments": {}}
    show_first_list(client, calls)
    adjust(client)
    with client.session_transaction() as s:
        assert "text_requests" not in s or not s["text_requests"].get("active")


# ---- the page --------------------------------------------------------------------------------------------------


def _page(**extra):
    from tests.plugins.steering.test_interface_js_logic import _markup
    from tests.plugins.steering.test_study_features import _render

    return _markup(_render("text", ["text", "reset"], text_bridge_mode=True, **extra))


def test_the_page_restores_the_chips_the_draft_and_the_bars_from_the_server_state():
    state = {"active": [dict(C("space", 1, 2), key="space")],
             "acting": [dict(C("space", 1, 2), key="space", new=False), dict(C("action", -1), key="action", new=True)],
             "draft_text": "less action", "shown": [{"id": "u", "label": "Space", "coef": 2.0, "atoms": []}]}
    page = _page(text_requests_state=state)
    assert 'id="text-input"' in page and 'value="less action"' in page  # the box (one line) holds the applied draft
    assert 'id="prev-adjustments-body"' in page               # the chips are written into this one slot by the script
    from tests.plugins.steering.test_interface_js_logic import _function_source
    from tests.plugins.steering.test_study_features import _render

    raw = _render("text", ["text", "reset"], text_bridge_mode=True, text_requests_state=state)
    assert "const TEXT_ACCUMULATES = true" in raw and '"draft_text": "less action"' in raw
    old = _render("text", ["text", "reset"], text_bridge_mode=True, previous_text_query="dark thrillers")
    assert "const TEXT_ACCUMULATES = false" in old and 'data-remove-request="1"' in _function_source("requestChips")  # the other text modes


@needs_node
def test_the_chips_of_the_restored_state_are_written_with_their_x_and_the_new_one_dashed():
    state = {"active": [dict(C("space", 1, 2), key="space")],
             "acting": [dict(C("space", 1, 2), key="space", new=False), dict(C("action", -1), key="action", new=True)]}
    html = _node(_function_source("escapeText") + _function_source("requestChipHtml") + """
        const reqState = %s;
        console.log(JSON.stringify(reqState.acting.map(e => requestChipHtml(e, true))));""" % json.dumps(state))
    assert "more: space" in html[0] and "x2" in html[0] and "less: action" in html[1]
    assert 'data-remove-key="action"' in html[1] and "text-request-chip is-new" in html[1] and "text-request-chip is-new" not in html[0]


def test_a_removal_waits_for_the_next_list_like_every_other_change():
    from tests.plugins.steering.test_interface_js_logic import SRC, _function_source

    assert "removedSinceList.size" in _function_source("pendingChangeCount")
    assert "removedSinceList.add(key)" in _function_source("removeClause")
    assert "removedSinceList.clear()" in _function_source("fetchAndRender")
    assert "reqState = data.text_requests" in _function_source("fetchAndRender")


def test_an_anonymised_export_withholds_the_readable_form_of_the_requests():
    """acting_text repeats the participant's words ('more: noir'), so it is withheld like phrase and query (2026-12-26)."""
    import server.plugins.steering.service.event_types  # noqa: F401  (registers the event types)
    from server.platform.eventlog.export import WITHHELD, redact_payload

    for type_name in ("text-steering-parsed", "text-clause-removed"):
        payload = {"requests": {"active_before": [], "draft": [{"phrase": "more noir", "query": "noir", "sign": 1, "count": 1}],
                                "acting_after": [{"phrase": "more noir", "query": "noir", "sign": 1, "count": 1}],
                                "acting_text": "more: noir"}}
        out = redact_payload(type_name, payload)["requests"]
        assert out["acting_text"] == WITHHELD
        assert out["acting_after"][0]["query"] == WITHHELD and out["acting_after"][0]["phrase"] == WITHHELD
        assert out["acting_after"][0]["sign"] == 1 and out["acting_after"][0]["count"] == 1
