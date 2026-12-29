"""The participant page as an outline with records (results/step_tree.py, results/step_records.py; author, 2026-12-17).

- the record of a steering step shows what the log holds: feature numbers, labels, names, name status, before, after and
  coefficients for the sliders; the request, its clauses, their features and the bars for text; the marked movies, the
  describing features and the step fields for the examples; the recommendation set and the movies of a list; a missing
  field gives no row and no error;
- the outline nests the steps (Start, a part, its rounds with Select and Steer, the final list, the questionnaire, the
  final page) without changing their order or losing one, summarises each group, opens the part in progress (or the
  last), and folds page events and pre-fill records into quiet lines;
- the pre-fill events are worded ("Selection filled in from part 1: 3 movies", "kept 2 of the 3 filled in, added 1"), and
  absent fields break nothing;
- the rendered page holds every step of the log once, in order, with its data-seq.

Runs without torch.
"""

import datetime
import json
import re

from server.plugins.steering.results import participant_view as pv
from server.plugins.steering.results import step_records as rec
from server.plugins.steering.results import step_tree, steps
from tests.plugins.steering.test_dashboard_rebuild_2026_11_28 import _set_active  # noqa: E402
from tests.plugins.steering.test_results_dashboard_truth import study  # noqa: E402,F401  (the fixture)

T0 = datetime.datetime(2026, 12, 17, 10, 0, 0)
CONF = {"models": [{"id": "s", "name": "Sliders", "steering_mode": "sliders", "phase_questionnaire_file": "q.html"},
                   {"id": "t", "name": "Text", "steering_mode": "text", "phase_questionnaire_file": "q.html"}],
        "num_iterations": 3}
TITLES = {11: "Alien (1979)", 12: "Brazil (1985)", 13: "Casablanca (1942)", 14: "Dune (2021)"}


def _table(record, title):
    return next(t for t in record["tables"] if t["title"].startswith(title))


# ---- the records ------------------------------------------------------------------------------------------------------

SLIDER_REQUEST = {
    "modality": "sliders", "strategy": "latent-feature", "steering_changed": True, "liked_movie_ids": [11, 12],
    "control_state": [{"id": "feature_379", "label": "Gritty Dramas \u00b7 e.g. Heat (1995)", "before": 0.0, "after": 0.5,
                       "delta": 0.5, "source": "displayed", "search_query": None},
                      {"id": "feature_522", "label": "Romance", "before": 0.0, "after": -0.25, "delta": -0.25,
                       "source": "search", "search_query": "romance"}],
    "features": [{"feature": 379, "label": "Gritty Dramas \u00b7 e.g. Heat (1995)", "name": "Gritty Dramas",
                  "name_status": "study_catalogue", "control_id": "feature_379", "coef": 0.5, "before": 0.0, "after": 0.5},
                 {"feature": 522, "label": "Romance", "name": "Romance", "name_status": "study_catalogue",
                  "control_id": "feature_522", "coef": -0.25, "before": 0.0, "after": -0.25}],
    "acting_features": [{"feature": 379, "label": "Gritty Dramas \u00b7 e.g. Heat (1995)", "name": "Gritty Dramas",
                         "name_status": "study_catalogue", "coef": 0.1322625}],
}


def test_a_slider_request_records_control_feature_names_and_values():
    r = rec.record({"type": "feature-adjustment", "payload": SLIDER_REQUEST})
    assert r["label"] == "Recorded for this step"
    assert ["steering changed", "yes"] in r["facts"] and ["selected movies sent along", "2"] in r["facts"]
    moved = _table(r, "Sliders moved")
    assert moved["columns"] == ["Control id", "SAE feature", "Shown label", "Plain name", "Name status", "Before", "After",
                                "Coefficient"]
    assert moved["rows"] == [
        ["feature_379", "379", "Gritty Dramas, e.g. Heat (1995)", "Gritty Dramas", "study_catalogue", "0.000", "0.500", "0.500"],
        ["feature_522", "522", "Romance", "Romance", "study_catalogue", "0.000", "-0.250", "-0.250"]]
    acting = _table(r, "Features acting")
    assert acting["rows"] == [["379", "Gritty Dramas, e.g. Heat (1995)", "Gritty Dramas", "study_catalogue", "0.132"]]
    state = _table(r, "Controls on the page")
    assert state["rows"][1] == ["feature_522", "Romance", "0.000", "-0.250", "-0.250", "search", "romance"]


def test_an_earlier_catalogue_without_the_trace_shows_what_it_has():
    r = rec.record({"type": "feature-adjustment", "payload": {"raw_cluster_adjustments": {"cluster_1": 0.5},
                                                              "steering_changed": False}})
    assert [t["title"] for t in r["tables"]] == ["Changes sent"] and r["tables"][0]["rows"] == [["cluster_1", "0.500"]]
    assert r["facts"] == [["steering changed", "no"]]
    assert rec.record({"type": "feature-adjustment", "payload": {}}) is None      # nothing in the log: no block
    assert rec.record({"type": "approach-questionnaire", "payload": {"answers": {"e1_easy_to_use": "7"}}}) is None
    assert rec.record({"type": "final-questionnaire", "payload": {"answers": {"x": "1"}}}) is None


CODE = [{"atom_id": "unit_271", "label": "Dark Thrillers", "coef": 0.7643969, "coef_raw": 0.664204, "feature": 271,
         "name": "Dark Thrillers", "name_status": "study_catalogue"},
        {"atom_id": "unit_154", "label": "Office Comedies", "coef": -0.4650938, "coef_raw": -0.4041319, "feature": 154,
         "name": "Office Comedies", "name_status": "limited_evidence"},
        {"atom_id": "unit_9", "label": "Feature 9 (no name)", "coef": 0.1, "coef_raw": 0.09, "feature": 9, "name": None,
         "name_status": "unnamed"}]
BARS = [{"id": "unit_271", "label": "Dark Thrillers", "coef": 0.7644, "atoms": ["unit_271"], "feature": 271,
         "name_status": "study_catalogue"}]


def test_a_text_request_records_its_clauses_their_features_and_the_bars():
    payload = {"query": "more dark thrillers, less comedy", "trigger": "button", "implicit": False, "changed": True,
               "composition_mode": "accumulate",
               "text_bridge": {"form": "kernel", "beta": 1.0, "k": 20, "nonneg": False, "dictionary": "decoder",
                               "step_norm": 0.1322625, "residual": 0.4212,
                               "clauses": [{"query": "dark thrillers", "sign": 1, "residual": 0.41, "code": CODE},
                                           {"query": "comedy", "sign": -1, "residual": 0.52, "code": CODE[:1]}],
                               "code": CODE},
               "requests": {"acting_after": [{"phrase": "more dark thrillers", "query": "dark thrillers", "sign": 1, "count": 2},
                                             {"phrase": "less comedy", "query": "comedy", "sign": -1, "count": 1}]},
               "shown": BARS}
    r = rec.record({"type": "text-steering-parsed", "payload": payload})
    facts = dict(r["facts"])
    assert facts["request text"] == "more dark thrillers, less comedy" and facts["features per clause (k)"] == "20"
    assert facts["step length"] == "0.132" and facts["found something"] == "yes" and facts["bridge form"] == "kernel"
    assert _table(r, "Clauses of this request")["rows"] == [["dark thrillers", "more", "0.410", "3"],
                                                           ["comedy", "less", "0.520", "1"]]
    assert _table(r, "Clauses in force")["rows"] == [["more dark thrillers", "more", "2"], ["less comedy", "less", "1"]]
    first = _table(r, "Features of the clause \u201cdark thrillers\u201d (more)")
    assert first["columns"] == ["Unit", "SAE feature", "Label", "Plain name", "Name status", "Coefficient", "Before scaling"]
    assert first["rows"] == [["unit_271", "271", "Dark Thrillers", "Dark Thrillers", "study_catalogue", "0.764", "0.664"],
                             ["unit_154", "154", "Office Comedies", "Office Comedies", "limited_evidence", "-0.465", "-0.404"],
                             ["unit_9", "9", "Feature 9 (no name)", "\u2013", "unnamed", "0.100", "0.090"]]
    assert len(_table(r, "Features of the clause \u201ccomedy\u201d (less)")["rows"]) == 1
    assert len(_table(r, "Features of the whole request")["rows"]) == 3       # two clauses: the request's code as well
    assert _table(r, "Bars shown")["rows"] == [["Dark Thrillers", "271", "study_catalogue", "0.764", "unit_271"]]
    # the stub's empty bridge: the request and its bars, no clause and no feature table
    r = rec.record({"type": "text-steering-parsed", "payload": {"query": "x", "changed": True, "shown": BARS,
                                                                "text_bridge": {"form": "kernel", "clauses": [], "code": []}}})
    assert [t["title"] for t in r["tables"]] == ["Bars shown to the participant"]


def test_an_example_request_records_the_marks_the_describing_features_and_the_step():
    payload = {"movie_ids": [11, 12, 13], "more_movie_ids": [11, 12], "less_movie_ids": [13], "kind": "more-minus-less",
               "rounds": 2, "direction_norm": 0.868926, "residual": 0.0, "code": CODE, "step": [0.1, -0.2, 0.05],
               "step_norm": 0.1322625, "step_norm_group": 0.1322625, "total_step_norm": 0.2645, "shown": BARS,
               "act": "dense", "k": 20, "nonneg": False, "atom_kind": "decoder", "beta": 2.15,
               "step_basis": "direct-latent", "step_built_from_features": False}
    r = rec.record({"type": "example-steering-applied", "payload": payload}, lambda m: TITLES.get(m, "?"))
    assert _table(r, "Marked movies")["rows"] == [["Alien (1979)", "11", "more like this"], ["Brazil (1985)", "12", "more like this"],
                                                  ["Casablanca (1942)", "13", "less like this"]]
    facts = dict(r["facts"])
    assert facts["step length of this request"] == "0.132" and facts["step length of the part so far"] == "0.265"
    assert facts["what the step is built from"] == "direct-latent" and facts["step built from SAE features"] == "no"
    assert facts["step vector"] == "3 numbers recorded (in the download)"
    code = _table(r, "Features describing the request")
    assert len(code["rows"]) == 3 and "did not build it" in code["note"]
    mark = rec.record({"type": "example-mark", "payload": {"movie_id": 14, "direction": -1, "previous": 0, "trigger": "click",
                                                          "rank": 4.0, "marks_in_round": 2, "shown": BARS,
                                                          "pending_step_norm": 0.264525}}, lambda m: TITLES.get(m, "?"))
    facts = dict(mark["facts"])
    assert (facts["movie"], facts["mark"], facts["place in the list"], facts["step length waiting"]) == (
        "Dune (2021)", "less like this", "4", "0.265")
    assert _table(mark, "Bars shown after the mark")["rows"][0][1] == "271"


def test_a_list_and_the_sliders_offered_have_a_record():
    items = [{"rank": 1, "movie_id": 11, "title": "Alien (1979)", "genres": "Horror | Sci-Fi", "score": 0.8123456},
             {"rank": 2, "movie_id": 12, "title": "Brazil (1985)", "genres": "Sci-Fi", "score": 0.5}]
    r = rec.record({"type": "recommendations-shown", "payload": {
        "recommendation_set_id": 42, "list_number": 2, "list_id": "recs-single", "steering_mode": "sliders",
        "movie_count": 2, "no_steering": False, "replaced_share": 0.45, "items": items}})
    assert r["label"] == "Recorded for this list" and ["recommendation set", "42"] in r["facts"]
    assert ["share replaced by this round's change", "0.450"] in r["facts"]
    movies = _table(r, "Movies shown")
    assert movies["columns"] == ["Place", "Movie", "Movie id", "Genres", "Score"]
    assert movies["rows"] == [["1", "Alien (1979)", "11", "Horror | Sci-Fi", "0.812"], ["2", "Brazil (1985)", "12", "Sci-Fi", "0.500"]]
    r = rec.record({"type": "sliders-shown", "payload": {
        "screen": "list", "list_number": 2, "n_controls": 2, "catalogue_controls": 456, "controls": [
            {"position": 1, "place": "grid", "control_id": "feature_379", "features": [379], "feature": 379,
             "label": "Gritty Dramas \u00b7 e.g. Heat (1995)", "name": "Gritty Dramas", "name_status": "study_catalogue",
             "reason": "profile"},
            {"position": 2, "place": "history", "control_id": "feature_522", "feature": 522, "label": "Romance",
             "name": "Romance", "name_status": "study_catalogue", "reason": "kept", "added_from": "search", "value": 0.5}]}})
    assert ["features with a slider in the catalogue", "456"] in r["facts"]
    table = _table(r, "Sliders on screen")
    assert table["columns"][-1] == "Value" and table["rows"][0][:4] == ["1", "grid", "feature_379", "379"]
    assert table["rows"][1][-2:] == ["kept (search)", "0.500"] and table["rows"][0][-1] == "\u2013"


def test_the_prefill_steps_have_a_record_and_absent_fields_break_nothing():
    title = lambda m: TITLES.get(m, "movie %s" % m)  # noqa: E731
    r = rec.record({"type": "selection-prefilled", "payload": {
        "list_number": 1, "selection_scope": "starting", "source_approach_index": 0, "movie_ids": [11, 12, 13],
        "n_prefilled": 3, "not_on_list": [13]}}, title)
    assert ["filled in from part", "1"] in r["facts"] and ["of them not on this list", "1"] in r["facts"]
    assert _table(r, "Movies filled in")["rows"] == [["Alien (1979)", "11", "yes"], ["Brazil (1985)", "12", "yes"],
                                                     ["Casablanca (1942)", "13", "no"]]
    assert rec.record({"type": "selection-prefilled", "payload": {}}, title) is None
    r = rec.record({"type": "preferences-approved", "payload": {
        "liked_movies": [11, 12, 14], "list_number": 1, "n_selected": 3, "prefilled_movie_ids": [11, 12, 13],
        "prefill_removed": [13], "prefill_added": [14]}}, title)
    assert _table(r, "Filled-in movies the participant removed")["rows"] == [["Casablanca (1942)", "13"]]
    assert _table(r, "Movies the participant added")["rows"] == [["Dune (2021)", "14"]]
    plain = rec.record({"type": "preferences-approved", "payload": {"liked_movies": [11], "n_selected": 1}}, title)
    assert plain["tables"] == [] and ["selected on this list", "1"] in plain["facts"]


# ---- a participant written here: Start, a finished slider part, a text part in progress with a pre-fill ------------


class Log:
    def __init__(self):
        self.events, self.seq, self.t = [], 0, T0

    def add(self, typ, payload=None, block=None, rnd=None, source="server", after=1.0, approach=None):
        self.seq += 1
        self.t += datetime.timedelta(seconds=after)
        ts = {"server_ts": self.t, "client_ts": None} if source == "server" else {"server_ts": self.t, "client_ts": self.t}
        self.events.append({"seq": self.seq, "type": typ, "source": source, "approach_index": block,
                            "approach_id": approach, "iteration": rnd, "payload": payload or {}, **ts})
        return self.seq


def _list(n):
    return {"list_number": n, "recommendation_set_id": 100 + n,
            "items": [{"rank": i + 1, "movie_id": 10 * n + i, "title": "Movie %d-%d" % (n, i)} for i in range(5)]}


def _participant(finished_first_part=True, second_part=True):
    log = Log()
    a = log.add
    a("study-started", {"channel": "direct"})
    a("consent-given")
    a("elicitation-search", {"query": "alien", "result_count": 3})
    a("elicitation-pick", {"action": "select", "movie_id": 11, "selected_count": 1})
    a("elicitation-pick", {"action": "select", "movie_id": 12, "selected_count": 2})
    a("elicitation-completed", {"selected_movies": [{"movie_id": 11, "title": "Alien (1979)"},
                                                    {"movie_id": 12, "title": "Brazil (1985)"}]})
    a("approach-started", {"steering_mode": "sliders"}, 0, approach="s")
    a("recommendations-shown", _list(1), 0, 1, approach="s")
    a("sliders-shown", {"list_number": 1, "panel_visible": True, "controls": [
        {"position": 1, "place": "grid", "control_id": "feature_379", "feature": 379, "label": "Gritty Dramas",
         "name": "Gritty Dramas", "name_status": "study_catalogue", "reason": "first-screen"}]}, 0, 1, approach="s")
    a("page.lifecycle", {"state": "hidden", "path": "/steering"}, 0, 1, source="client")
    a("page.lifecycle", {"state": "visible", "path": "/steering"}, 0, 1, source="client", after=12.0)
    a("movie-feedback", {"movie_id": 10, "action": "like", "rank": 1, "list_number": 1}, 0, 1, approach="s")
    a("movie-feedback", {"movie_id": 11, "action": "like", "rank": 2, "list_number": 1}, 0, 1, approach="s")
    a("preferences-approved", {"liked_movies": [10, 11], "list_number": 1, "n_selected": 2}, 0, 1, approach="s")
    a("ui-event", {"action": "slider-change", "feature_id": "feature_379", "label": "Gritty Dramas", "before": 0,
                   "after": 0.25, "trigger": "change"}, 0, 1, source="client")
    a("ui-event", {"action": "slider-change", "feature_id": "feature_379", "label": "Gritty Dramas", "before": 0.25,
                   "after": 0.5, "trigger": "change"}, 0, 1, source="client")
    a("feature-adjustment", SLIDER_REQUEST, 0, 1, approach="s")
    a("recommendations-shown", _list(2), 0, 2, approach="s")
    a("movie-feedback", {"movie_id": 20, "action": "like", "rank": 1, "list_number": 2}, 0, 2, approach="s")
    a("preferences-approved", {"liked_movies": [10, 11, 20], "list_number": 2, "n_selected": 1}, 0, 2, approach="s")
    a("feature-search", {"query": "romance", "result_count": 1, "hits": [{"id": "feature_522", "label": "Romance"}]}, 0, 2,
      approach="s")
    a("feature-adjustment", {"steering_changed": False}, 0, 2, approach="s")
    a("recommendations-shown", {**_list(3), "no_steering": True}, 0, 3, approach="s")
    a("preferences-approved", {"liked_movies": [10, 11, 20], "list_number": 3, "n_selected": 0}, 0, 3, approach="s")
    a("feature-adjustment", {"steering_changed": True}, 0, 3, approach="s")
    a("recommendations-shown", _list(4), 0, 4, approach="s")
    a("movie-feedback", {"movie_id": 40, "action": "like", "rank": 1, "list_number": 4}, 0, 4, approach="s")
    a("movie-feedback", {"movie_id": 40, "action": "neutral", "rank": 1, "list_number": 4}, 0, 4, approach="s")
    a("movie-feedback", {"movie_id": 41, "action": "like", "rank": 2, "list_number": 4}, 0, 4, approach="s")
    a("preferences-approved", {"liked_movies": [10, 11, 20, 41], "list_number": 4, "n_selected": 1,
                               "is_final_confirmation": True}, 0, 4, approach="s")
    if not finished_first_part:
        return log
    a("approach-complete", {"final_liked_count": 4}, 0, approach="s", after=20.0)
    a("page.viewport", {"width": 1440, "height": 900, "reason": "load"}, 0, 4, source="client")   # stale block and round
    a("approach-questionnaire", {"answer_count": 12, "attention_check_passed": True,
                                 "answers": {"e1_easy_to_use": "7"}}, 0, approach="s")
    if not second_part:
        return log
    a("approach-started", {"steering_mode": "text"}, 1, approach="t")
    a("recommendations-shown", _list(5) | {"list_number": 1}, 1, 1, approach="t")
    a("selection-prefilled", {"list_number": 1, "selection_scope": "starting", "source_approach_index": 0,
                              "movie_ids": [10, 11, 50], "n_prefilled": 3, "not_on_list": [10, 11]}, 1, 1, approach="t")
    for movie in (10, 11, 50):
        a("movie-feedback", {"movie_id": movie, "action": "like", "list_number": 1, "prefilled": True}, 1, 1, approach="t")
    a("movie-feedback", {"movie_id": 50, "action": "neutral", "rank": 1, "list_number": 1}, 1, 1, approach="t")
    a("movie-feedback", {"movie_id": 51, "action": "like", "rank": 2, "list_number": 1}, 1, 1, approach="t")
    a("preferences-approved", {"liked_movies": [10, 11, 51], "list_number": 1, "n_selected": 3,
                               "prefilled_movie_ids": [10, 11, 50], "prefill_removed": [50], "prefill_added": [51]}, 1, 1,
      approach="t")
    a("text-steering-parsed", {"query": "more thrillers", "changed": True, "shown": BARS,
                               "text_bridge": {"clauses": [{"query": "thrillers", "sign": 1, "code": CODE}], "code": CODE}},
      1, 1, approach="t")
    a("text-steering-parsed", {"query": "please", "changed": False}, 1, 1, approach="t")
    return log


def _view(log, finished=False, stop=True):
    words = pv._Words(CONF, [0, 1], ["A", "B"], "direct", TITLES, False, None)
    step_list = steps.steps(log.events, rounds=3)
    items, raw = pv.display_items(step_list, words, T0)
    if stop and not finished:
        items.append({"kind": "stop", "time": None, "seq": None, "text": "Stopped here: part 2", "detail": None, "movies": None})
        raw.append(None)
    order = [it["seq"] for it in items]
    tree = step_tree.build(items, raw, rounds=3, n_parts=2, has_questionnaire=lambda i: True, finished=finished)
    return tree, items, order


def _groups(nodes, level=None):
    out = []
    for n in nodes:
        if n.get("kind") == "group":
            if level is None or n["level"] == level:
                out.append(n)
            out += _groups(n["children"], level)
    return out


def _shape(nodes):
    """The outline as nested (title, children) pairs; a step is its text."""
    return [(n["title"], _shape(n["children"])) if n.get("kind") == "group" else (n.get("label") or n["text"]) for n in nodes]


def test_the_outline_keeps_every_step_once_and_in_order():
    tree, items, order = _view(_participant())
    assert [n.get("seq") for n in step_tree.flat(tree)] == order            # the page order is the log order
    assert len(step_tree.flat(tree)) == len(items)                           # nothing left out, nothing twice
    assert [n["title"] for n in tree if n.get("kind") == "group"] == ["Start", "Part 1 of 2: Approach A = Sliders",
                                                                      "Part 2 of 2: Approach B = Text"]
    assert tree[-1]["kind"] == "stop"
    part1 = tree[1]
    assert part1["level"] == "part" and part1["seq"] == 7                    # the part's own row keeps its number
    assert [g["title"] for g in part1["children"]] == ["Round 1", "Round 2", "Round 3", "Final list", "Questionnaire"]
    json.dumps(tree)                                                         # plain data: no reference back to a parent


def test_a_round_reads_select_steer_request_new_list():
    tree, _, _ = _view(_participant())
    round1 = tree[1]["children"][0]
    assert _shape([round1]) == [("Round 1", [
        "Starting list shown: list 1 of 4",
        "1 slider offered",
        ("Page events", ["Left the page (hidden) /steering", "Came back to the page /steering"]),
        ("Select", ["Selected movie 10 (place 1)", "Selected Alien (1979) (place 2)",
                    "Confirmed the selection: 2 selected in this part"]),
        ("Steer", ["Moved the slider \u201cGritty Dramas\u201d from 0.00 to 0.25",
                   "Moved the slider \u201cGritty Dramas\u201d from 0.25 to 0.50"]),
        "Get Recommendations",
        "New list shown: list 2 of 4"])]
    assert round1["summary"] == "2 selected \u00b7 1 slider moved (2 slider events) \u00b7 list 2 shown"
    quiet = round1["children"][2]
    assert quiet["level"] == "quiet" and quiet["summary"] == "2 page events \u00b7 away for 12 s" and quiet["open"] is False
    round2, round3, final, questionnaire = tree[1]["children"][1:]
    assert round2["summary"] == "1 selected \u00b7 1 concept search \u00b7 nothing changed, list 3 shown"
    assert round3["summary"] == "0 selected \u00b7 list 4 shown"
    assert round3["children"][-1]["label"] == "Final list shown: list 4 of 4"
    assert final["summary"] == "1 selected \u00b7 final selection confirmed (4 in this part)"
    assert final["children"][-1]["text"] == "Finished the part"
    # the browser's late window event carries the old block and round: it stays where it happened, in the questionnaire
    assert _shape([questionnaire]) == [("Questionnaire", [("Page events", ["Window 1440 \u00d7 900"]),
                                                          "Questionnaire: 12 answered; attention check passed"])]
    assert questionnaire["summary"] == "12 answered; attention check passed"
    select, steer = round1["children"][3], round1["children"][4]
    assert (select["summary"], steer["summary"]) == ("2 selected \u00b7 confirmed", "1 slider moved (2 slider events)")
    assert select["open"] and steer["open"]                                  # seen as soon as the round is opened


def test_a_part_carries_its_totals_and_start_its_summary():
    tree, _, _ = _view(_participant())
    start, part1, part2 = tree[0], tree[1], tree[2]
    assert start["summary"] == "consent given \u00b7 2 movies picked"
    assert _shape([start])[0][1][2][0] == "Movie picking" and start["children"][2]["summary"] == "1 search \u00b7 2 picks \u00b7 confirmed"
    # three list requests; selected per list 2, 1, 0, 1; one slider and one search; from the part's start to its end
    # 23 steps one second apart, 12 s away from the page and 20 s before the end: 54 s
    assert part1["summary"] == ("3 rounds \u00b7 selected 2 + 1 + 0 + 1 = 4 \u00b7 1 slider moved (2 slider events), "
                                "1 concept search \u00b7 0.9 min")
    assert part2["summary"].startswith("no list request yet \u00b7 selected 3 \u00b7 1 text request, 1 text request found nothing")


def test_the_part_in_progress_is_open_and_a_finished_participant_shows_the_last_part():
    tree, _, _ = _view(_participant())
    assert [g["open"] for g in tree if g.get("kind") == "group"] == [False, False, True]
    assert [g["open"] for g in tree[2]["children"] if g.get("kind") == "group"] == [True]       # its current round
    assert all(not g["open"] for g in tree[1]["children"])
    tree, _, _ = _view(_participant(second_part=False), finished=True)
    assert [g["open"] for g in tree if g.get("kind") == "group"] == [False, True]
    assert all(not g["open"] for g in tree[1]["children"])                                      # rounds stay collapsed
    # still in the start: the start is open
    log = Log()
    log.add("study-started", {"channel": "direct"})
    log.add("consent-given")
    tree, _, _ = _view(log)
    assert tree[0]["title"] == "Start" and tree[0]["open"] is True


def test_a_prefilled_selection_is_one_line_with_its_records_folded():
    tree, _, _ = _view(_participant())
    round1 = tree[2]["children"][0]
    select = next(g for g in round1["children"] if g.get("kind") == "group" and g["level"] == "select")
    assert _shape([select]) == [("Select", [
        "Selection filled in from part 1: 3 movies",
        ("Selection records of the pre-fill", ["Filled in movie 10", "Filled in Alien (1979)", "Filled in movie 50"]),
        "Unselected movie 50 (place 1)", "Selected movie 51 (place 2)",
        "Confirmed the selection: 3 selected in this part; kept 2 of the 3 filled in, added 1"])]
    fold = select["children"][1]
    assert fold["level"] == "prefill" and fold["open"] is False and fold["summary"] == "3 records, not clicks"
    first = select["children"][0]
    assert first["detail"] == "2 of them not on this list" and first["movies"]["count"] == 3
    assert select["summary"] == "3 selected \u00b7 filled in from part 1 \u00b7 kept 2 of the 3 filled in, added 1 \u00b7 confirmed"
    assert round1["summary"].startswith("3 selected \u00b7 filled in from part 1 \u00b7 kept 2 of the 3 filled in, added 1")
    assert round1["summary"].endswith("no list request yet")


def test_the_prefill_words_tolerate_every_shape_of_the_fields():
    words = pv._Words(CONF, [0, 1], ["A", "B"], "direct", TITLES, False, None)

    def line(typ, payload):
        return words({"type": typ, "payload": payload}, None)

    assert line("selection-prefilled", {})["text"] == "Selection filled in from part ?: 0 movies"
    assert line("selection-prefilled", {"source_approach_index": 1, "movie_ids": [11]})["text"] == (
        "Selection filled in from part 2: 1 movie")
    assert line("selection-prefilled", {"source_approach_index": 0, "n_prefilled": 9, "not_on_list": 2})["detail"] == (
        "2 of them not on this list")
    assert line("movie-feedback", {"movie_id": 11, "action": "like", "prefilled": True})["text"] == "Filled in Alien (1979)"
    assert line("movie-feedback", {"movie_id": 11, "action": "like", "rank": 3})["text"] == "Selected Alien (1979) (place 3)"
    plain = line("preferences-approved", {"liked_movies": [11, 12]})
    assert plain["text"] == "Confirmed the selection: 2 selected in this part"
    for removed, added in (([13], [14]), (1, 1)):                            # lists of movie ids, or counts
        kept = line("preferences-approved", {"liked_movies": [11, 12, 14], "prefilled_movie_ids": [11, 12, 13],
                                             "prefill_removed": removed, "prefill_added": added})
        assert kept["text"] == "Confirmed the selection: 3 selected in this part; kept 2 of the 3 filled in, added 1"
    assert steps.prefill_words({"prefilled_movie_ids": [1, 2, 3]}) == "kept 3 of the 3 filled in, added 0"
    assert steps.prefill_words({"prefill_removed": [1]}) == "" and steps.prefill_words({"prefilled_movie_ids": []}) == ""
    # the step list (the export's journey) words them too
    ctx = {"lists": {}, "rounds": 3}
    assert steps.describe({"type": "selection-prefilled", "payload": {"source_approach_index": 0, "movie_ids": [11, 12],
                                                                     "not_on_list": [12]}}, ctx) == (
        "selection filled in", "from block 1", "2 movies [11, 12]; 1 not on this list")
    assert steps.describe({"type": "movie-feedback", "payload": {"movie_id": 11, "action": "like", "prefilled": True}},
                          ctx)[2].endswith("filled in, not a click")
    assert steps.describe({"type": "preferences-approved", "payload": {"liked_movies": [11], "prefilled_movie_ids": [11, 12],
                                                                      "prefill_removed": [12]}}, ctx)[2] == (
        "1 selected in the block; kept 1 of the 2 filled in, added 0")


def test_odd_logs_do_not_lose_a_step():
    # a part whose first list is not in the log, a part finished early, a design without a block questionnaire
    log = Log()
    a = log.add
    a("approach-started", {}, 0, approach="s")
    a("goal-text", {"text": "a goal"}, 0, 1, approach="s")
    a("movie-feedback", {"movie_id": 11, "action": "like", "rank": 1}, 0, 1, approach="s")
    a("feature-adjustment", {"steering_changed": True}, 0, 1, approach="s")
    a("recommendations-shown", _list(2), 0, 2, approach="s")
    a("recommendations-shown", _list(3), 0, 3, approach="s")                 # two lists in a row: an empty round
    a("block-finished-early", {"round": 3, "max_rounds": 3, "rounds_used": 2}, 0, 3, approach="s")
    a("approach-complete", {"finished_early": True}, 0, approach="s")
    a("final-questionnaire", {"answer_count": 3})
    a("study-complete")
    a("page.lifecycle", {"state": "load", "path": "/finish"}, 0, 4, source="client")
    words = pv._Words(CONF, [0], ["A"], "direct", TITLES, False, None)
    items, raw = pv.display_items(steps.steps(log.events, rounds=3), words, T0)
    order = [it["seq"] for it in items]
    tree = step_tree.build(items, raw, rounds=3, n_parts=1, has_questionnaire=lambda i: False, finished=True)
    assert [n.get("seq") for n in step_tree.flat(tree)] == order
    assert [g["title"] for g in tree] == ["Part 1 of 1: Approach A = Sliders", "Final page"]
    part = tree[0]
    assert part["children"][0]["text"] == "Goal"                             # before the first list: a row of the part
    assert [g["title"] for g in part["children"][1:]] == ["Round 1", "Round 2", "Round 3"]
    assert part["children"][3]["summary"].endswith("finished the part early") and "finished early" in part["summary"]
    assert tree[1]["summary"] == "final questions answered \u00b7 finished the study after 0 minutes"
    assert step_tree.build([], [], rounds=3) == []


# ---- the rendered page ------------------------------------------------------------------------------------------------


def _page(app, pid):
    if "main.administration" not in app.view_functions:  # the minimal test app has no administration page to link to
        app.add_url_rule("/administration", "main.administration", lambda: "")
        app.jinja_env.globals.setdefault("csrf_token", lambda: "test-token")
    r = app.test_client().get("/sae_steering/results/participant/%d" % pid)
    assert r.status_code == 200, r.get_data(as_text=True)[:400]
    return r.get_data(as_text=True)


def test_the_page_holds_every_step_of_the_log_in_order_inside_the_outline(study):
    app, (p1, p2, _) = study
    for pid in (p1, p2):
        html = _page(app, pid)
        journey = app.test_client().get("/sae_steering/journey/%d" % pid).get_json()
        timeline = html[html.index('id="timeline"'):html.index("</main>")]
        assert [int(x) for x in re.findall(r'<li class="[^"]*" data-seq="(\d+)"', timeline)] == [t["seq"] for t in journey["timeline"]]
    html = _page(app, p1)
    assert html.count('<li class="grp part"') == 3 and html.count('<li class="grp round"') == 9
    assert html.count('<li class="grp final-list"') == 3 and html.count('<li class="grp questionnaire"') == 3
    assert '<li class="grp final-page"' in html and '<li class="grp start"' in html
    assert "Recorded for this step" in html and "Recorded for this list" in html
    assert 'id="open-all"' in html and 'id="close-all"' in html
    # participant 1 finished: only the last part is open
    assert re.findall(r'<li class="grp part" data-seq="\d+">\s*<details( open)?>', html) == ["", "", " open"]
    # the answers stay withheld while the study is open, in the outline and in the records
    assert "e1_easy_to_use" not in html and "25-34" not in html and "answers are shown here when the study is closed" in html
    # participant 2 left in part 2: that part is open and the page ends with where they stopped
    html = _page(app, p2)
    assert re.findall(r'<li class="grp part" data-seq="\d+">\s*<details( open)?>', html) == ["", " open"]
    assert html.count('<li class="stop"') == 1
    _set_active(False)
    assert "e1_easy_to_use 3" in _page(app, p1)                              # closed: the answers are in the step's line


def test_a_text_request_sent_with_the_main_button_is_a_request_and_an_undo_is_not():
    """The rule of the analysis script (study/analysis/load.py): every text event is a new request, whatever button sent
    it, except an earlier request that Undo put back."""
    def event(trigger, implicit=False, changed=True):
        return {"type": "text-steering-parsed", "payload": {"query": "more thrillers", "trigger": trigger,
                                                            "implicit": implicit, "changed": changed}}
    button, main, undo = event("button"), event("get-recommendations", implicit=True), event("undo")
    assert step_tree.step_class(button) == "steer" and step_tree.step_class(main) == "steer"
    assert step_tree.step_class(undo) == "request"
    assert step_tree.steering_words([button, main, undo]) == ["2 text requests"]
    assert step_tree.steering_words([event("get-recommendations", implicit=True, changed=False)]) == ["1 text request found nothing"]
    facts = rec.record(main)
    assert "sent with the main button" in json.dumps(facts) and "re-applied" not in json.dumps(facts)


def test_an_update_without_a_change_reads_in_plain_words():
    """2026-12-29: the page asks before an update that changes nothing. The researcher reads the question as a step of its
    own in the round's Steer group, and the round's summary names it; the list that follows says "nothing changed"."""
    asked = {"type": "ui-event", "payload": {"action": "no-change-asked", "source": "text", "trigger": "untouched"}}
    back = {"type": "ui-event", "payload": {"action": "no-change-asked", "source": "sliders", "trigger": "taken-back"}}
    assert step_tree.step_class(asked) == "steer"
    assert step_tree.steering_words([asked]) == ["asked about an update without a change"]
    assert step_tree.steering_words([asked, back]) == ["asked about an update without a change (2 times)"]
    # the question is no use of a control: a part or a steer step with nothing else still says "no control used"
    assert step_tree.control_words([asked, back]) == []
    assert step_tree.used_words([asked]) == ["no control used", "asked about an update without a change"]
    moved = {"type": "ui-event", "payload": {"action": "slider-change", "feature_id": 3}}
    assert step_tree.used_words([moved, asked]) == ["1 slider moved", "asked about an update without a change"]
    assert step_tree.used_words([]) == ["no control used"]
    # the records table: action, object (the interface), value (which sentence was shown)
    assert steps.describe(asked, {}) == ("pressed Update without a change (asked first)", "text", "untouched")
    # the participant's page
    words = pv._Words(CONF, [0, 1], ["A", "B"], "direct", TITLES, False, None)
    line = words(asked, T0)
    assert line["text"] == "Pressed Update without a change: the page asked first"
    assert line["detail"] == "nothing was moved, written or marked in the round"
    assert words(back, T0)["detail"] == "a change was taken back, or a text request found nothing"
    # the update that follows is its own step and says that nothing changed
    update = {"type": "feature-adjustment", "payload": {"steering_changed": False}}
    assert "nothing changed: the next list followed the same settings" in (words(update, T0)["detail"] or "")
