"""The planned analysis on the Questionnaires tab (results/planned_analysis.py; author, 2026-12-17).

- the statistics against cases computed by hand (exact sign test, Wilson interval, Holm, Cronbach's alpha, the coding of
  a rating);
- one participant's record from their events (the first questionnaire counts, an undone text request does not);
- the exclusions and their order, equal to the analysis script of the thesis repository;
- the whole report on a small data set written here, every figure computed by hand in the comments;
- the blind rule: an open study's dashboard payload holds none of the values, a closed one holds them.

Runs without torch.
"""

import json

import pytest

from server.plugins.steering.results import dashboard
from server.plugins.steering.results import planned_analysis as pa
from tests.plugins.steering.test_dashboard_rebuild_2026_11_28 import _json, _set_active  # noqa: E402
from tests.plugins.steering.test_results_dashboard_truth import CONF, study  # noqa: E402,F401  (the fixture)

FIELD = pa.RANK  # criterion -> field
THREEWAY = {"models": [{"id": "s", "name": "Sliders"}, {"id": "t", "name": "Text"}, {"id": "c", "name": "Examples"}],
            "questionnaire_file": "sae_interface_study_final_questionnaire_ranks.html", "participants_needed": 60}


# ---- the statistics, by hand -------------------------------------------------------------------------------------------


def test_the_sign_test_is_the_exact_doubled_tail():
    # 9 of 10: tail = C(10,0) + C(10,1) = 11; 2 * 11 / 1024
    assert pa.sign_test_two_sided(9, 10) == pytest.approx(22 / 1024)
    assert pa.sign_test_two_sided(1, 10) == pytest.approx(22 / 1024)  # symmetric
    # 0 of 6: 2 * 1 / 64
    assert pa.sign_test_two_sided(0, 6) == pytest.approx(0.03125)
    # 5 of 10: the doubled tail is above 1 and is capped
    assert pa.sign_test_two_sided(5, 10) == 1.0
    # 3 of 4: tail = 1 + 4 = 5; 10 / 16
    assert pa.sign_test_two_sided(3, 4) == pytest.approx(0.625)
    assert pa.sign_test_two_sided(0, 0) is None


def test_the_wilson_interval_matches_hand_computed_values():
    lo, hi = pa.wilson_ci(9, 10)   # the textbook case: 0.5958 to 0.9821
    assert (lo, hi) == (pytest.approx(0.5958, abs=5e-5), pytest.approx(0.9821, abs=5e-5))
    lo, hi = pa.wilson_ci(3, 4)    # centre 0.627527, half 0.326885
    assert (lo, hi) == (pytest.approx(0.300642, abs=5e-6), pytest.approx(0.954412, abs=5e-6))
    lo, hi = pa.wilson_ci(0, 4)    # the lower end is 0 exactly; upper = z^2 / (n + z^2) = 3.84146 / 7.84146
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.489891, abs=5e-6)
    assert pa.wilson_ci(0, 0) is None


def test_holm_steps_down_and_never_lets_a_later_test_pass_an_earlier_failure():
    # sorted: a 0.01 (x3 = 0.03, rejected), c 0.03 (x2 = 0.06, not), b 0.04 (x1 = 0.04, but the running maximum is 0.06)
    out = pa.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"] == (pytest.approx(0.03), True)
    assert out["c"] == (pytest.approx(0.06), False)
    assert out["b"] == (pytest.approx(0.06), False)
    # a missing p is never rejected and does not count in the family size
    out = pa.holm({"a": 0.02, "b": None})
    assert out["a"] == (pytest.approx(0.02), True) and out["b"] == (None, False)
    # capped at 1
    assert pa.holm({"a": 0.6, "b": 0.9})["a"][0] == 1.0


def test_a_rating_is_coded_minus_three_to_three_and_an_index_needs_every_item():
    assert [pa.item_value({"x": v}, "x") for v in ("1", "4", "7", 5)] == [-3.0, 0.0, 3.0, 1.0]
    assert [pa.item_value({"x": v}, "x") for v in ("0", "8", "", "abc", None)] == [None] * 5
    assert pa.item_value({}, "x") is None
    assert pa.index_value({"a": "7", "b": "5"}, ("a", "b")) == 2.0      # (3 + 1) / 2
    assert pa.index_value({"a": "7"}, ("a", "b")) is None


def test_cronbachs_alpha_by_hand():
    # two items that move together: item variances 1 and 1, totals 3, 5, 7 (variance 4): 2 * (1 - 2 / 4) = 1
    assert pa.cronbach_alpha([[1, 2], [2, 3], [3, 4]]) == pytest.approx(1.0)
    # totals 4, 3, 5 (variance 1): 2 * (1 - 2 / 1) = -2
    assert pa.cronbach_alpha([[1, 3], [2, 1], [3, 2]]) == pytest.approx(-2.0)
    assert pa.cronbach_alpha([[1, 2], [2, 3]]) is None                   # fewer than three participants
    assert pa.cronbach_alpha([[1], [2], [3]]) is None                    # a single item
    assert pa.cronbach_alpha([[1, 1], [2, 0], [0, 2]]) is None           # every total equal


def test_mean_and_sd_use_n_minus_one():
    assert pa.mean_sd([2, 1, 2, 1]) == {"n": 4, "mean": 1.5, "sd": pytest.approx(0.5773503)}
    assert pa.mean_sd([3]) == {"n": 1, "mean": 3.0, "sd": None}
    assert pa.mean_sd([]) == {"n": 0, "mean": None, "sd": None}


# ---- one participant from their events -----------------------------------------------------------------------------


def _events(order=("s", "t", "c"), ranks=None, answers=None, selected=(3, 3, 3), attention=(True, True, True),
            text_found=0, example_marked=0, final=True, blocks_answered=3, blocks_started=3):
    """The server events of one participant (what the analysis reads), in the app's order."""
    answers = answers or {}
    out = []
    for pos, cond in enumerate(order):
        if pos >= blocks_started:
            break
        out.append({"type": "approach-started", "approach_index": pos, "approach_id": cond, "payload": {}})
        if cond == "t":
            out += [{"type": "text-steering-parsed", "approach_index": pos, "approach_id": cond,
                     "payload": {"changed": True}}] * text_found
        if cond == "c":
            out += [{"type": "example-steering-applied", "approach_index": pos, "approach_id": cond,
                     "payload": {"more_movie_ids": [1], "less_movie_ids": []}}] * example_marked
        if pos >= blocks_answered:
            break
        out.append({"type": "approach-complete", "approach_index": pos, "approach_id": cond,
                    "payload": {"final_liked_count": selected[pos]}})
        out.append({"type": "approach-questionnaire", "approach_index": pos, "approach_id": cond,
                    "payload": {"answers": dict(answers.get(cond) or {"p5a_satisfaction": "4"}),
                                "attention_check_passed": attention[pos]}})
    if final and ranks is not None:
        out.append({"type": "final-questionnaire", "approach_index": None, "approach_id": None,
                    "payload": {"rank_conditions": {FIELD[c]: dict(r) for c, r in ranks.items()}, "answers": {}}})
    return out


def _ranks(control, ease=None, quality=None, overall=None):
    def order(text):  # "s t c" = s first, t second, c third
        return {cond: place + 1 for place, cond in enumerate(text.split())}
    return {"control": order(control), "ease": order(ease or "s t c"), "quality": order(quality or "c s t"),
            "overall": order(overall or "s t c")}


def test_a_participants_record_reads_the_first_submission_and_new_requests_only():
    evs = _events(ranks=_ranks("s t c"), answers={"s": {"p2a_control": "7"}}, selected=(2, 0, 5),
                  attention=(True, False, None))
    evs.insert(4, {"type": "approach-questionnaire", "approach_index": 0, "approach_id": "s",
                   "payload": {"answers": {"p2a_control": "1"}, "attention_check_passed": False}})   # a second submission
    evs += [{"type": "text-steering-parsed", "approach_index": 1, "approach_id": "t", "payload": {"changed": True}},
            {"type": "text-steering-parsed", "approach_index": 1, "approach_id": "t",
             "payload": {"changed": True, "implicit": True, "trigger": "get-recommendations"}},       # the main button: a request
            {"type": "text-steering-parsed", "approach_index": 1, "approach_id": "t",
             "payload": {"changed": True, "implicit": False, "trigger": "undo"}},                     # an undo: no request
            {"type": "text-steering-parsed", "approach_index": 1, "approach_id": "t", "payload": {"changed": False}},
            {"type": "example-steering-applied", "approach_index": 2, "approach_id": "c",
             "payload": {"more_movie_ids": [], "less_movie_ids": []}},                                # no mark
            {"type": "example-steering-applied", "approach_index": 2, "approach_id": "c",
             "payload": {"more_movie_ids": [], "less_movie_ids": [9]}},
            {"type": "final-questionnaire", "approach_index": None, "approach_id": None,
             "payload": {"rank_conditions": {FIELD["control"]: {"s": 3, "t": 2, "c": 1}}}}]            # a second final page
    p = pa.person(7, evs, finished=True, duration_s=900.0, complete_flag=True, time_excluded=False)
    assert p["blocks"][0]["answers"] == {"p2a_control": "7"} and p["blocks"][0]["attention_passed"] is True
    assert [p["blocks"][i]["selected"] for i in range(3)] == [2, 0, 5]
    assert [p["blocks"][i]["condition"] for i in range(3)] == ["s", "t", "c"]
    assert p["blocks"][1]["text_found"] == 2 and p["blocks"][2]["example_marked"] == 1
    assert p["ranks"][FIELD["control"]] == {"s": 1, "t": 2, "c": 3}
    assert pa.incomplete_reason(p) is None and pa.exclusion_reasons(p) == []


def test_ranks_fall_back_to_the_answers_under_the_participants_letters():
    pay = {"answers": {"%s_A" % FIELD["ease"]: "2", "%s_B" % FIELD["ease"]: "1", "%s_C" % FIELD["ease"]: "3"},
           "label_to_condition": {"A": "t", "B": "c", "C": "s"}}
    assert pa.read_ranks(pay) == {FIELD["ease"]: {"t": 2, "c": 1, "s": 3}}
    assert pa.valid_ranking({"s": 1, "t": 2, "c": 3}) and not pa.valid_ranking({"s": 1, "t": 1, "c": 3})
    assert not pa.valid_ranking({"s": 1, "t": 2}) and not pa.valid_ranking(None)


# ---- the whole report on a data set written here -------------------------------------------------------------------

S_CONTROL = {"p2a_control": "7", "p2b_convergence": "6", "p2d_correction_ease": "5"}


def _control(a, b, d=None):
    out = {"p2a_control": str(a), "p2b_convergence": str(b)}
    if d is not None:
        out["p2d_correction_ease"] = str(d)
    return out


def _people():
    """Four valid participants (V1 to V4) and nine others, one per row of the participants table."""
    def mk(pid, evs, **kw):
        kw = {"finished": True, "duration_s": 1500.0, "complete_flag": True, "time_excluded": False, **kw}
        return pa.person(pid, evs, **kw)

    v1 = mk(1, _events(ranks=_ranks("s t c", overall="t s c"), text_found=1, answers={
        "s": {**_control(7, 6, 5), "p5a_satisfaction": "7"}, "t": _control(4, 4, 4), "c": _control(1, 2, 3)}))
    v2 = mk(2, _events(ranks=_ranks("s c t", overall="t s c"), text_found=2, attention=(True, False, True), answers={
        "s": _control(5, 5, 5), "t": _control(3, 3, 3), "c": _control(4, 4, 4)}))
    v3 = mk(3, _events(ranks=_ranks("t s c"), answers={
        "s": _control(6, 6, 6), "t": _control(6, 5, 4), "c": _control(4, 4)}))              # C lacks the third item
    v4 = mk(4, _events(ranks=_ranks("s t c"), example_marked=1, order=("c", "s", "t"), answers={
        "s": _control(4, 5, 6), "t": _control(2, 2, 2), "c": _control(7, 7, 7)}))
    plain = _ranks("s t c", quality="s t c")
    others = [
        mk(5, _events(ranks=plain), duplicate=True),                                           # a repeated entry
        mk(6, _events(blocks_started=0, final=False), finished=False),                         # before the first block
        mk(7, _events(blocks_started=2, blocks_answered=1, final=False), finished=False),      # in block 2
        mk(8, _events(final=False), finished=False),                                           # on the final page
        mk(9, _events(ranks={**plain, "ease": {"s": 1, "t": 1, "c": 3}})),                    # finished, a tie
        mk(10, _events(ranks=plain), complete_flag=False, time_excluded=True),                 # log, and time too
        mk(11, _events(ranks=plain, attention=(False, False, True))),                          # two failed checks
        mk(12, _events(ranks=plain, selected=(0, 0, 0))),                                      # no selection
        mk(13, _events(ranks=plain), time_excluded=None),                                      # a block without a time
    ]
    return [v1, v2, v3, v4] + others


def test_the_participants_table_counts_every_row_once():
    table, valid, completers = pa.population(_people(), target=60)
    assert table["started"] == 13 and table["duplicates"] == 1
    assert table["not_finished"] == {"before_first_block": 1, "in_block": [0, 1, 0], "final_page": 1}
    assert table["finished_incomplete"] == 1
    assert table["completers"] == 8 and table["valid"] == 4 and table["target"] == 60
    assert {r["key"]: (r["first"], r["any"]) for r in table["excluded"]} == {
        "attention": (1, 1), "time": (1, 1), "log": (1, 2), "no_verdict": (0, 0), "no_selection": (1, 1)}
    assert [p["pid"] for p in valid] == [1, 2, 3, 4] and len(completers) == 8
    # every participant is in exactly one row
    nf = table["not_finished"]
    assert (table["duplicates"] + nf["before_first_block"] + sum(nf["in_block"]) + nf["final_page"]
            + table["finished_incomplete"] + table["completers"]) == table["started"]
    assert table["completers"] - sum(r["first"] for r in table["excluded"]) == table["valid"]


def _case(pid=1, **kw):
    """A complete case without a reason for exclusion, changed by ``kw`` (events: selected, attention; else person())."""
    evs = _events(ranks=_ranks("s t c"), **{k: kw.pop(k) for k in ("selected", "attention") if k in kw})
    return pa.person(pid, evs, **{"finished": True, "duration_s": 1500.0, "complete_flag": True, "time_excluded": False, **kw})


def test_the_exclusions_are_in_the_order_of_the_protocol_and_the_first_one_counts():
    assert [key for key, _, _ in pa.EXCLUSIONS] == ["attention", "time", "log", "no_verdict", "no_selection"]
    two_failed, nothing = (False, False, True), (0, 0, 0)
    assert pa.exclusion_reasons(_case()) == []
    everything = _case(attention=two_failed, time_excluded=True, complete_flag=False, selected=nothing)
    assert pa.exclusion_reasons(everything) == ["attention", "time", "log", "no_selection"]
    # one failed check is no exclusion; a block without a time is an incomplete log, once, also when the check failed too
    assert pa.exclusion_reasons(_case(attention=(False, True, True))) == []
    assert pa.exclusion_reasons(_case(time_excluded=None)) == ["log"]
    assert pa.exclusion_reasons(_case(time_excluded=None, complete_flag=False)) == ["log"]
    # one selected movie on any list of any block is enough
    assert pa.exclusion_reasons(_case(selected=(0, 0, 1))) == []
    table, valid, _ = pa.population([everything, _case(2, time_excluded=True, complete_flag=False),
                                     _case(3, complete_flag=False, selected=nothing), _case(4)])
    assert {r["key"]: (r["first"], r["any"]) for r in table["excluded"]} == {
        "attention": (1, 1), "time": (1, 2), "log": (1, 3), "no_verdict": (0, 0), "no_selection": (0, 2)}
    assert [p["pid"] for p in valid] == [4]


def test_a_finished_participant_without_a_completeness_verdict_is_not_valid():
    broken = pa.person(4, _events(final=False), finished=True, complete_flag=None, time_excluded=False)
    left = pa.person(5, _events(final=False), finished=False, complete_flag=None)   # still taking part: no verdict is due
    people = [_case(1), _case(2, complete_flag=None), _case(3, complete_flag=None, attention=(False, False, True)),
              broken, left, _case(6, complete_flag=None, duplicate=True)]
    table, valid, completers = pa.population(people)
    assert [p["pid"] for p in valid] == [1] and table["valid"] == 1 and len(completers) == 3
    row = next(r for r in table["excluded"] if r["key"] == "no_verdict")
    # participant 2 counts here, participant 3 under the attention checks, 4 is no complete case: the analysis stops on all three
    assert (row["first"], row["any"]) == (1, 3) and "analysis stops" in row["rule"]
    assert table["finished_incomplete"] == 1
    assert table["completers"] - sum(r["first"] for r in table["excluded"]) == table["valid"]


def test_the_confirmatory_table_by_hand():
    rep = pa.report(_people(), THREEWAY)
    assert rep["applies"] is True and [c["letter"] for c in rep["conditions"]] == ["S", "T", "C"]
    rows = rep["confirmatory"]
    assert [r["id"] for r in rows] == ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "", "", ""]
    assert [r["label"] for r in rows] == [
        "Control, S\u2013T", "Ease, S\u2013T", "Quality, S\u2013T", "Control, C\u2013S", "Control, C\u2013T",
        "Ease, C\u2013S", "Ease, C\u2013T", "Quality, C\u2013S", "Quality, C\u2013T",
        "Overall, S\u2013T", "Overall, C\u2013S", "Overall, C\u2013T"]
    assert all(r["n"] == 4 for r in rows)
    v = {r["id"] or r["label"]: r["values"] for r in rows}
    # H1 control S over T: V1 yes, V2 yes, V3 no, V4 yes = 3 of 4; p = 10 / 16; Wilson 0.3006 to 0.9544
    assert (v["H1"]["k"], v["H1"]["share"], v["H1"]["p"]) == (3, 0.75, pytest.approx(0.625))
    assert v["H1"]["ci"] == (pytest.approx(0.300642, abs=5e-6), pytest.approx(0.954412, abs=5e-6))
    # H2 ease S over T: 4 of 4, p = 2 / 16; H3 quality (order c s t): 4 of 4
    assert (v["H2"]["k"], v["H2"]["p"], v["H3"]["k"]) == (4, pytest.approx(0.125), 4)
    # family 1, Holm over 3: 0.125 x 3 = 0.375, 0.125 x 2 = 0.25 -> 0.375 (running maximum), 0.625 x 1
    assert [v[h]["p_holm"] for h in ("H1", "H2", "H3")] == [pytest.approx(0.625), pytest.approx(0.375), pytest.approx(0.375)]
    # family 2: control C over S 0 of 4, C over T 1 of 4 (V2); ease C over S 0, C over T 0; quality 4 and 4
    assert [v[h]["k"] for h in ("H4", "H5", "H6", "H7", "H8", "H9")] == [0, 1, 0, 0, 4, 4]
    # Holm over 6: five tests at 0.125 (x6 = 0.75, then the running maximum), H5 at 0.625 x 1 -> 0.75
    assert [v[h]["p_holm"] for h in ("H4", "H5", "H6", "H7", "H8", "H9")] == [pytest.approx(0.75)] * 6
    assert all(v[h]["reject"] is False and v[h]["decision"] == "not rejected" for h in ("H1", "H5", "H9"))
    # overall S over T: V1 and V2 put T first: 2 of 4, p capped at 1; never corrected
    o = v["Overall, S\u2013T"]
    assert (o["k"], o["share"], o["p"], o["p_holm"], o["decision"]) == (2, 0.5, 1.0, None, "none (not corrected)")
    assert v["Overall, C\u2013S"]["k"] == 0 and v["Overall, C\u2013T"]["k"] == 0


def test_a_rejected_test_names_the_interface_more_participants_chose():
    people = [pa.person(i, _events(ranks=_ranks("s t c")), finished=True, duration_s=900.0, complete_flag=True,
                        time_excluded=False) for i in range(10)]
    v = {r["id"]: r["values"] for r in pa.report(people, THREEWAY)["confirmatory"] if r["id"]}
    # 10 of 10: p = 2 / 1024; family 1: x3 = 0.00586; family 2 (0 of 10 on control and ease): x6 = 0.01172
    assert v["H1"]["p_holm"] == pytest.approx(6 / 1024) and v["H1"]["decision"] == "rejected: more chose S"
    assert v["H4"]["p_holm"] == pytest.approx(12 / 1024) and v["H4"]["decision"] == "rejected: more chose S"
    assert v["H5"]["decision"] == "rejected: more chose T"
    assert v["H8"]["decision"] == "rejected: more chose C"   # quality is ordered c s t in these rows


def test_the_rating_indices_by_hand():
    rows = {r["key"]: r for r in pa.report(_people(), THREEWAY)["indices"]}
    assert list(rows) == ["control", "control_wo_p2d", "ease", "quality", "satisfaction", "understanding", "concepts_clear"]
    c = rows["control"]
    # control per participant: S 2, 1, 2, 1; T 0, -1, 1, -2; C -2, 0, (missing), 3
    assert c["n"] == {"s": 4, "t": 4, "c": 3} and c["n_pairs"] == {"s-t": 4, "c-s": 3, "c-t": 3}
    assert c["values"]["mean"] == {"s": 1.5, "t": -0.5, "c": pytest.approx(1 / 3)}
    assert c["values"]["sd"] == {"s": pytest.approx(0.5773503), "t": pytest.approx(1.2909944), "c": pytest.approx(2.5166115)}
    # paired differences: S-T 2, 2, 1, 3; C-S -4, -1, 2; C-T -2, 1, 5
    assert c["values"]["diff"] == {"s-t": 2.0, "c-s": -1.0, "c-t": pytest.approx(4 / 3)}
    # alpha in S: item variances 5/3, 1/3, 1/3; totals 6, 3, 6, 3 (variance 3): 1.5 * (1 - (7/3) / 3) = 1/3
    assert c["values"]["alpha"]["s"] == pytest.approx(1 / 3)
    assert c["single_item"] is False
    # without the third item C has all four: -2.5, 0, 0, 3 -> mean 0.125
    w = rows["control_wo_p2d"]
    assert w["n"]["c"] == 4 and w["values"]["mean"]["c"] == pytest.approx(0.125)
    # a single item: only V1 answered it for S (7 -> 3); no alpha
    s = rows["satisfaction"]
    assert s["single_item"] is True and s["values"]["alpha"] is None
    assert (s["n"]["s"], s["values"]["mean"]["s"], s["values"]["sd"]["s"]) == (1, 3.0, None)
    assert rows["quality"]["n"] == {"s": 0, "t": 0, "c": 0} and rows["quality"]["values"]["mean"]["s"] is None
    # the goal item is a row only in a study that asks a goal
    asked = pa.report(_people(), {**THREEWAY, "require_goal": True})["indices"]
    assert [r["key"] for r in asked][-1] == "goal_met"


def test_best_and_worst_and_the_five_samples_by_hand():
    rep = pa.report(_people(), THREEWAY)
    bw = {r["criterion"]: r["values"] for r in rep["best_worst"]}
    # control: S first for V1, V2, V4, T first for V3; last: C for V1, V3, V4, T for V2
    assert bw["control"] == {"best": {"s": 3, "t": 1, "c": 0}, "worst": {"s": 0, "t": 1, "c": 3}}
    assert bw["quality"] == {"best": {"s": 0, "t": 0, "c": 4}, "worst": {"s": 0, "t": 4, "c": 0}}
    assert bw["overall"]["best"] == {"s": 2, "t": 2, "c": 0}
    s = {r["label"]: r for r in rep["samples"]}
    assert [r["label"] for r in rep["samples"]] == ["Valid", "All completers", "No failed attention check",
                                                    "Text request with a recognised clause", "Example request had a mark"]
    assert [s[k]["n"] for k in s] == [4, 8, 3, 2, 1]
    h1 = {k: s[k]["values"]["shares"]["H1"] for k in s}
    # H1: valid 3 of 4; the four excluded completers all put S first: 7 of 8; without V2 (a failed check): 2 of 3;
    # with a text request that found something (V1, V2): 2 of 2; with a marked example request (V4): 1 of 1
    assert h1 == {"Valid": 0.75, "All completers": 0.875, "No failed attention check": pytest.approx(2 / 3),
                  "Text request with a recognised clause": 1.0, "Example request had a mark": 1.0}
    assert set(s["Valid"]["values"]["shares"]) == {"H%d" % i for i in range(1, 10)}


def test_no_participant_gives_empty_tables_not_an_error():
    rep = pa.report([], THREEWAY)
    assert rep["participants"]["started"] == 0 and rep["participants"]["valid"] == 0
    assert all(r["n"] == 0 and r["values"]["share"] is None and r["values"]["p"] is None for r in rep["confirmatory"])
    assert rep["confirmatory"][0]["values"]["decision"] is None
    assert rep["samples"][0]["values"]["shares"]["H1"] is None


def test_another_design_says_why_the_analysis_does_not_apply():
    two = {"models": [{"id": "s"}, {"id": "t"}], "questionnaire_file": "x_ranks.html"}
    assert pa.report([], two) == {"applies": False, "why": pa.applies(two)} and "s, t" in pa.applies(two)
    assert "no final page" in pa.applies({**THREEWAY, "questionnaire_file": "other.html"})


# ---- the blind rule ---------------------------------------------------------------------------------------------------

VALUE_KEYS = ('"values"', '"share"', '"ci"', '"p_holm"', '"decision"', '"mean"', '"sd"', '"alpha"', '"diff"', '"best"',
              '"worst"', '"shares"', '"k"')


def _keys(node, found=None):
    found = set() if found is None else found
    if isinstance(node, dict):
        for k, v in node.items():
            found.add(k)
            _keys(v, found)
    elif isinstance(node, list):
        for v in node:
            _keys(v, found)
    return found


def test_without_values_leaves_the_rows_and_their_numbers_of_participants():
    full = pa.report(_people(), THREEWAY)
    text = json.dumps(full)
    assert all(key in text for key in VALUE_KEYS)
    bare = pa.without_values(json.loads(text))
    text = json.dumps(bare)
    assert not any(key in text for key in VALUE_KEYS)
    assert [r["label"] for r in bare["confirmatory"]] == [r["label"] for r in full["confirmatory"]]
    assert all(r["n"] == 4 for r in bare["confirmatory"]) and bare["indices"][0]["n"] == {"s": 4, "t": 4, "c": 3}
    assert bare["participants"] == full["participants"] and [r["n"] for r in bare["samples"]] == [4, 8, 3, 2, 1]
    # no questionnaire field is named anywhere in the report, open or closed
    for field in list(pa.RANK.values()) + [i for items in pa.INDICES.values() for i in items]:
        assert field not in json.dumps(full), field


def test_withhold_answers_also_removes_the_planned_values():
    payload = {"questionnaires": {}, "approaches": {}, "planned": pa.report(_people(), THREEWAY)}
    dashboard.withhold_answers(payload)
    assert "values" not in _keys(payload["planned"]) and "planned.**.values" in dashboard.ANSWER_PARTS
    dashboard.withhold_answers({"questionnaires": {}})   # a payload without the part: no error


def test_an_open_studys_dashboard_holds_none_of_the_planned_values_and_a_closed_one_does(study):
    app, (p1, p2, p3) = study
    data, body = _json(app, "/sae_steering/dashboard-data/g1")
    planned = data["planned"]
    assert data["answers_shown"] is False and planned["applies"] is True
    assert "values" not in _keys(planned) and not any(key in json.dumps(planned) for key in VALUE_KEYS)
    assert planned["open_note"].startswith("The study is open")
    # who took part is there: participant 3 is a test (left out), participant 2 left in block 2, participant 1 finished
    table = planned["participants"]
    assert table["started"] == 2 and table["duplicates"] == 0 and table["completers"] == 1
    assert table["not_finished"] == {"before_first_block": 0, "in_block": [0, 1, 0], "final_page": 0}
    assert table["completers"] - sum(r["first"] for r in table["excluded"]) == table["valid"]
    assert [r["label"] for r in planned["samples"]][:2] == ["Valid", "All completers"] and planned["samples"][1]["n"] == 1
    assert [r["id"] for r in planned["confirmatory"]][:9] == ["H%d" % i for i in range(1, 10)]
    # closed: the values are sent. Participant 1's orders: control s 1, t 3, c 2; ease s 3, t 1, c 2; quality s 1, t 2, c 3
    _set_active(False)
    data, _ = _json(app, "/sae_steering/dashboard-data/g1")
    planned = data["planned"]
    assert data["answers_shown"] is True and "open_note" not in planned
    shares = planned["samples"][1]["values"]["shares"]   # all completers: participant 1 alone
    assert shares == {"H1": 1.0, "H2": 0.0, "H3": 1.0, "H4": 0.0, "H5": 1.0, "H6": 1.0, "H7": 0.0, "H8": 0.0, "H9": 0.0}
    assert all("values" in r for r in planned["confirmatory"] + planned["indices"] + planned["best_worst"])
    # reopened: withheld again
    _set_active(True)
    assert "values" not in _keys(_json(app, "/sae_steering/dashboard-data/g1")[0]["planned"])


def test_the_dashboard_reads_the_size_of_the_slider_catalogue_from_the_log(study):
    """The feature table's first column names how many features have a slider: the number the log states at the start
    of a participation (the newest one), nothing typed into the page."""
    import datetime

    from server.platform.eventlog.models import StudyEvent
    from server.platform.persistence.db import db
    from server.plugins.steering.results import dashboard

    app, (p1, _, _) = study
    with app.app_context():
        sid = StudyEvent.query.filter_by(participation_id=p1).first().study_id
        before = dashboard.catalogue_facts(sid)
        assert set(before) == {"catalogue", "controls", "named_features"}
        db.session.add(StudyEvent(event_id="catalogue-test", participation_id=p1, study_id=sid, seq=100000,
                                  server_ts=datetime.datetime.utcnow() + datetime.timedelta(days=1), type="study-started",
                                  schema_version=1, source="server", replayed=False,
                                  payload={"catalogue": "intervention_aware", "catalogue_controls": 456,
                                           "named_features": 1023}))
        db.session.commit()
        assert dashboard.catalogue_facts(sid) == {"catalogue": "intervention_aware", "controls": 456,
                                                  "named_features": 1023}
    data, body = _json(app, "/sae_steering/dashboard-data/g1")
    assert data["catalogue"]["controls"] == 456
    with app.app_context():  # a study nobody started: nothing to state
        assert dashboard.catalogue_facts(-1) == {"catalogue": None, "controls": None, "named_features": None}


def test_the_results_page_explains_the_feature_table_and_lays_out_the_planned_analysis():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[3] / "server" / "plugins" / "steering" / "templates"
            / "sae_steering_results.html").read_text(encoding="utf-8")
    for words in ("SAE features the steering used, with and without a slider", "What is counted:", "Why it matters:",
                  "Has a slider in the study", "Named, but no slider", "No name", "Share without a slider",
                  'id="feature-status-body"', "d.catalogue"):
        assert words in page, words
    assert "Features by where their name stands" not in page
    for words in ('id="planned"', "plannedHtml(d.planned)", "plan-participants", "plan-confirm", "plan-indices",
                  "plan-bestworst", "plan-samples", "pl.source_note", "pl.open_note", '"Not counted yet"'):
        assert words in page, words
