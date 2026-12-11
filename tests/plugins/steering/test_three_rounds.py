"""Three rounds of steering in each interface, with the study settings (eta 0.1322625, step_per_action on). numpy only.

The REAL functions run over three consecutive rounds, as the server chains them:

* sliders (S): the controller's rule (delta x SLIDER_AMPLIFICATION summed into the cumulative neuron values, keys with
  |value| <= 0.001 dropped, ``expand_feature_adjustments`` first), then ``LatentRuntime.cluster_values`` and
  ``ShareSteering.feature_shift`` (through ``LatentRuntime.rank``). The accumulation loop sits inline in
  ``iteration_controller.apply_feature_adjustment_iteration``, which cannot be called without the Flask request and
  the recommender, so ``_Sliders.move`` copies its three lines (the same constants); everything after it is the real code.
* text (T): ``text_requests.merge_clause`` / ``remove_clause`` (the chips) and ``text_bridge.request_step``.
* clicks (C): ``example_step.block_step`` over the marks of each committed request.

The reset route cannot be called here (it imports torch through the engine); the functions it calls to clear the
requests and the marks are tested, and the sliders' part of the route (three assignments of {}) is checked on the Mac.
Without the Flask stack:  python -m pytest -q --noconftest tests/plugins/steering/test_three_rounds.py"""

import itertools

import numpy as np
import pytest
from flask import Flask, session

from server.plugins.steering.constants import SLIDER_AMPLIFICATION
from server.plugins.steering.recommendation import example_step as es
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import text_bridge as tb
from server.plugins.steering.recommendation.semantic_registry import expand_feature_adjustments
from server.plugins.steering.service import example_marks
from server.plugins.steering.service import text_requests as tr
from tests.plugins.steering.test_latent_steering import _steering
from tests.plugins.steering.test_text_bridge import CFG, ITEM_IDS, _setup, _table

ETA = 0.1322625


def _norm(x):
    return float(np.linalg.norm(x))


# -- sliders ------------------------------------------------------------------------------------------------------


class _Sliders:
    """One participant's sliders over the rounds: the page's moves, the controller's rule, the runtime's rank."""

    def __init__(self):
        self.st = _steering()
        self.st.neuron_to_cluster = {n: c for c, ns in self.st.cluster_map.items() for n in ns}
        self.runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
        self.runtime.slider_scale = float(SLIDER_AMPLIFICATION)
        self.runtime.steering = self.st
        self.runtime.labels = {c: c for c in self.st.cluster_map}
        self.seed = np.random.default_rng(5).normal(size=self.st.items.shape[1]).astype(np.float32)
        self.cumulative = {}

    def move(self, **deltas):
        """The page sends the change of a slider; the controller adds delta x 2 to every neuron of the concept."""
        for key, val in expand_feature_adjustments(deltas, {c: [int(n) for n in ns] for c, ns in self.st.cluster_map.items()}).items():
            if abs(float(val)) > 0.001:
                self.cumulative[key] = round(float(self.cumulative.get(key, 0)) + float(val) * SLIDER_AMPLIFICATION, 4)

    def rank(self):
        acting = {k: v for k, v in self.cumulative.items() if abs(float(v)) > 0.001}
        return self.runtime.rank(self.seed, acting, 0.3, operator="latent-feature", beta=ETA, step_per_action=True)

    def step(self):
        return self.st.feature_shift(self.rank()["cluster_values"], ETA, True)


def test_sliders_a_small_move_gives_a_small_step_and_the_length_follows_the_position_over_three_rounds():
    """The participant moves one slider a little, then more, then to the end: the list moves by 1/4, 3/4, then a whole step."""
    s = _Sliders()
    lengths = []
    for delta in (0.25, 0.5, 0.25):
        s.move(c1=delta)
        out = s.rank()
        lengths.append(_norm(s.step()))
        h = s.st.user_state(np.asarray(s.seed, dtype=np.float64)).h
        np.testing.assert_allclose(out["scores"], s.st.items @ (h + s.step()), atol=1e-9)
    np.testing.assert_allclose(lengths, [0.25 * ETA, 0.75 * ETA, 1.0 * ETA], atol=1e-12)
    assert lengths[0] != pytest.approx(ETA)  # not the full step


def test_sliders_the_same_final_positions_in_any_order_of_moves_give_the_same_step():
    """Two people reach the same slider positions by different moves in different orders: they see the same list."""
    moves = [("c0", 0.5), ("c1", -0.25), ("c2", 0.75), ("c0", 0.25), ("c1", -0.5)]  # c0 .75, c1 -.75, c2 .75
    reference = None
    for order in itertools.permutations(range(len(moves))):
        s = _Sliders()
        for i in order:
            s.move(**{moves[i][0]: moves[i][1]})
        out = s.rank()
        if reference is None:
            reference = (dict(s.cumulative), out["scores"], s.step())
            assert _norm(reference[2]) == pytest.approx(ETA * 0.75, abs=1e-12)
            continue
        assert s.cumulative == reference[0]
        np.testing.assert_allclose(out["scores"], reference[1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(s.step(), reference[2], atol=1e-12, rtol=0)
    # one round with three sliders at once equals the same moves one by one
    all_at_once = _Sliders()
    all_at_once.move(c0=0.75, c1=-0.75, c2=0.75)
    np.testing.assert_allclose(all_at_once.step(), reference[2], atol=1e-12, rtol=0)


def test_sliders_all_back_to_zero_gives_no_step_and_the_first_list():
    """The participant moves three sliders over three rounds and drags them all back to 0: the list is the first list again."""
    s = _Sliders()
    first = s.rank()
    assert not np.any(s.step())
    s.move(c0=0.5)
    s.move(c1=-0.5, c2=0.25)
    s.move(c0=0.25)
    assert _norm(s.step()) > 0 and not np.array_equal(s.rank()["scores"], first["scores"])
    s.move(c0=-0.75, c1=0.5, c2=-0.25)
    out = s.rank()
    assert out["cluster_values"] == {} and _norm(s.step()) == 0
    np.testing.assert_array_equal(out["scores"], first["scores"])
    np.testing.assert_array_equal(np.argsort(-out["scores"], kind="stable"), np.argsort(-first["scores"], kind="stable"))


def test_sliders_less_is_one_step_of_length_eta_with_the_sign_reversed_over_three_rounds():
    """The participant drags a slider down in each of three rounds: always one step of length eta, the opposite of "more"."""
    more, less = _Sliders(), _Sliders()
    for delta in (1.0, 0.5, 0.5):  # the position stops at the end of the slider: -1, then -1 again (clipped)
        more.move(c1=delta)
        less.move(c1=-delta)
        assert _norm(less.step()) == pytest.approx(ETA, abs=1e-12)
        np.testing.assert_array_equal(less.step(), -more.step())
    assert np.dot(less.step(), more.step()) < 0


def test_sliders_several_at_once_are_one_step_of_eta_times_the_strongest_one_in_every_round():
    """Three sliders moved together: the list moves by one step, as far as the strongest slider alone would move it."""
    s = _Sliders()
    s.move(c0=1.0, c1=0.5)  # round 1: strongest 1.0
    assert _norm(s.step()) == pytest.approx(ETA, abs=1e-12)
    s.move(c2=-0.8)  # round 2: three sliders in force, strongest still 1.0
    assert _norm(s.step()) == pytest.approx(ETA, abs=1e-12)
    s.move(c0=-0.25)  # round 3: c0 .75, c1 .5, c2 -.8: strongest is .8
    assert _norm(s.step()) == pytest.approx(0.8 * ETA, abs=1e-12)
    assert _norm(s.step()) < sum(abs(v) for v in s.rank()["cluster_values"].values()) * ETA  # not the sum of the parts


# -- text ---------------------------------------------------------------------------------------------------------


class _Text:
    """One participant's requests over the rounds: the chips (merge_clause, remove_clause) and the bridge's step."""

    def __init__(self):
        self.ss, self.art, self.rows = _setup()
        self.table = _table(self.art)
        self.active = []

    def ask(self, query, sign=1):
        clause = {"phrase": ("more " if sign > 0 else "less ") + query, "query": query, "sign": sign, "count": 1}
        self.active = tr.merge_clause(self.active, clause)

    def step(self):
        cfg = {**CFG, "step_per_action": True}
        out = tb.request_step("", lambda q: self.table[q], self.art, self.ss.items, self.rows, cfg, ETA, clauses=self.active)
        return out["step"]


def test_text_every_clause_removed_gives_no_step_and_the_first_list():
    """The participant asks for two things, then removes both (by "less", then by the chip's x): the list is the first one."""
    t = _Text()
    assert _norm(t.step()) == 0  # no request in force: the first list
    t.ask("space")
    t.ask("comedy")
    assert _norm(t.step()) == pytest.approx(ETA, abs=1e-12)
    t.ask("space", -1)  # "less space" takes the count of "more space" back
    assert [e["query"] for e in t.active] == ["comedy"]
    assert _norm(t.step()) == pytest.approx(ETA, abs=1e-12)
    t.active, _ = tr.remove_clause(t.active, [], tr.clause_key({"query": "comedy"}))  # the chip's x
    assert t.active == [] and not np.any(t.step())


def test_text_less_is_one_step_of_length_eta_with_the_sign_reversed_over_three_rounds():
    """The participant types "less ..." in each of three rounds: one step of length eta, the opposite of the "more" run."""
    more, less = _Text(), _Text()
    for query in ("space", "romance", "comedy"):
        more.ask(query, 1)
        less.ask(query, -1)
        assert _norm(less.step()) == pytest.approx(ETA, abs=1e-12)
        np.testing.assert_allclose(less.step(), -more.step(), atol=1e-12)


def test_text_two_clauses_in_force_are_one_step_of_length_eta_in_every_round():
    """Two different clauses over three rounds: the list moves by one step, not two."""
    t = _Text()
    for query, expected in (("space", 1), ("romance", 1), ("comedy", 1)):
        t.ask(query)
        assert _norm(t.step()) == pytest.approx(expected * ETA, abs=1e-12)
    assert len(t.active) == 3


def test_text_a_repeated_clause_counts_twice_keeps_the_length_and_less_removes_one_count():
    """"more space" asked in two rounds is not a longer step (the count is a relative weight); "less space" takes one count back; again takes the last."""
    t = _Text()
    t.ask("space")
    assert _norm(t.step()) == pytest.approx(ETA, abs=1e-12)
    t.ask("space")
    assert t.active[0]["count"] == 2 and _norm(t.step()) == pytest.approx(ETA, abs=1e-12)
    t.ask("space", -1)
    assert t.active[0]["count"] == 1 and _norm(t.step()) == pytest.approx(ETA, abs=1e-12)
    t.ask("space", -1)
    assert t.active == [] and _norm(t.step()) == 0


# -- clicks -------------------------------------------------------------------------------------------------------


class _Clicks:
    """One participant's marks over the rounds: each committed request is one list of marks."""

    def __init__(self):
        ss, self.art, _rows = _setup()
        self.items = ss.items
        self.index_of = {m: i for i, m in enumerate(ITEM_IDS)}
        self.centre = ss.items.mean(axis=0)
        self.cfg = {"act": "dense", "k": 3, "nonneg": False, "dictionary": "unit", "top_n": 2, "step_per_action": True}
        self.rounds = []

    def request(self, *marks):
        self.rounds.append([{"movie_id": ITEM_IDS[i], "direction": d} for i, d in marks])

    def block(self):
        return es.block_step(self.rounds, self.items, self.index_of, self.centre, self.art, self.cfg, ETA)


def test_clicks_after_three_rounds_of_requests_the_block_step_is_eta_not_three_eta():
    """The participant marks movies in three rounds: the list moves by one step, not by one step per round."""
    c = _Clicks()
    for marks in ([(2, 1)], [(4, 1), (1, -1)], [(0, -1)]):
        c.request(*marks)
        assert _norm(c.block()["step"]) == pytest.approx(ETA, abs=1e-12)
    old = es.block_step(c.rounds, c.items, c.index_of, c.centre, c.art, {**c.cfg, "step_per_action": False}, ETA)
    assert _norm(old["step"]) != pytest.approx(ETA)  # without the setting every round would add its own step


def test_clicks_plus_and_minus_marks_together_are_one_step_of_eta_and_a_minus_is_the_reverse_of_a_plus():
    """Plus marks and minus marks in one request move the list by one step; a minus alone is the reverse of the same plus."""
    both = _Clicks()
    both.request((2, 1), (3, -1))
    assert _norm(both.block()["step"]) == pytest.approx(ETA, abs=1e-12)
    plus, minus = _Clicks(), _Clicks()
    for i in (2, 4, 0):  # three rounds, one mark each
        plus.request((i, 1))
        minus.request((i, -1))
        assert _norm(minus.block()["step"]) == pytest.approx(ETA, abs=1e-12)
        np.testing.assert_allclose(minus.block()["step"], -plus.block()["step"], atol=1e-12)


def test_clicks_a_mark_taken_back_gives_no_step_and_no_request_gives_the_first_list():
    """The participant marks a movie "more", later marks the same movie "less" (or never marks): the list is the first list."""
    c = _Clicks()
    assert not np.any(c.block()["step"])  # no request in force
    c.request((2, 1))
    assert _norm(c.block()["step"]) == pytest.approx(ETA, abs=1e-12)
    c.request((2, -1))  # the same movie, the other way: the two single-mark requests cancel exactly
    out = c.block()
    assert not np.any(out["step"]) and out["code"] == [] and out["action_scale"] == 0.0
    c.request()  # a request with no mark (a mark removed before "Get Recommendations") changes nothing
    assert not np.any(c.block()["step"])
    empty = _Clicks()
    empty.request()
    empty.request()
    assert not np.any(empty.block()["step"])


# -- same state, same step (addendum 8) -----------------------------------------------------------------------------


def _page(scores, seen, n):
    """The recommender's rule in numpy (sae_recommender.py masks the seen movies, then sorts by score): the top n."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [int(i) for i in order if int(i) not in seen][:n]


def test_the_same_control_state_gives_the_same_step_and_ranking_and_the_seen_movies_only_cut_the_page():
    """The step is a function of the control state (sliders, clauses with counts, click requests), not of how it was reached
    and not of what was shown. With another set of shown movies removed, the page differs, the order of the rest does not."""
    # sliders: the same positions reached in two histories
    a, b = _Sliders(), _Sliders()
    a.move(c0=0.5, c1=-0.25)
    a.move(c0=0.25)
    b.move(c1=-0.25)
    b.move(c0=0.75)
    np.testing.assert_allclose(a.step(), b.step(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.rank()["scores"], b.rank()["scores"], atol=1e-12, rtol=0)
    # text: the same clauses with the same counts, asked in another order and round split
    t1, t2 = _Text(), _Text()
    for q, sg in (("space", 1), ("comedy", 1), ("space", 1), ("romance", -1)):
        t1.ask(q, sg)
    for q, sg in (("romance", -1), ("space", 1), ("space", 1), ("comedy", 1)):
        t2.ask(q, sg)
    assert sorted((e["query"], e["sign"], e["count"]) for e in t1.active) == sorted((e["query"], e["sign"], e["count"]) for e in t2.active)
    np.testing.assert_allclose(t1.step(), t2.step(), atol=1e-12, rtol=0)
    assert _norm(t1.step()) == pytest.approx(ETA, abs=1e-12)
    # clicks: the same requests split over rounds in two ways keep the same state only if the requests are the same
    c1, c2 = _Clicks(), _Clicks()
    for marks in ([(2, 1)], [(4, 1), (1, -1)]):
        c1.request(*marks)
        c2.request(*marks)
    np.testing.assert_allclose(c1.block()["step"], c2.block()["step"], atol=1e-12, rtol=0)
    # the ranking from one step is the same for an identical candidate set, and seen movies cut the page, not the order
    for items, h, step in (
        (a.st.items, a.st.user_state(np.asarray(a.seed, dtype=np.float64)).h, a.step()),
        (t1.ss.items, np.random.default_rng(3).normal(size=t1.ss.items.shape[1]), t1.step()),
    ):
        scores = items @ (h + step)
        np.testing.assert_array_equal(scores, items @ (h + step.copy()))
        n = len(scores)
        full = _page(scores, set(), n)
        for seen in ({full[0]}, {full[1], full[3]}, set(full[:2]) | {full[-1]}):
            rest = _page(scores, seen, n)
            assert rest == [i for i in full if i not in seen]  # the order of the remaining movies is unchanged
        assert _page(scores, {full[0]}, 3) != _page(scores, set(), 3)  # another seen set: another page
        assert _page(scores, {full[0]}, 3) == full[1:4]


# -- reset --------------------------------------------------------------------------------------------------------


def test_reset_clears_the_requests_and_the_marks_and_the_slider_values_give_the_first_list():
    """"Reset all controls": chips, marks and slider positions are gone and the next list is the first list again."""
    app = Flask(__name__)
    app.secret_key = "test"
    with app.test_request_context():
        session["user_study_guid"] = "g1"
        text_requests_state = [{"phrase": "more space", "query": "space", "sign": 1, "count": 2}]
        tr.save(text_requests_state, {"text": "less comedy", "clauses": [{"query": "comedy", "sign": -1}]}, [{"id": "u1"}])
        example_marks.commit(1, [{"movie_id": ITEM_IDS[2], "direction": 1}])
        assert tr.active_clauses() and tr.draft_state()["clauses"] and example_marks.rounds()
        example_marks.clear()  # what routes/steering/actions.py reset_steering calls
        tr.clear()
        assert tr.active_clauses() == [] and tr.draft_state()["clauses"] == [] and tr.shown() == []
        assert example_marks.rounds() == []
    s = _Sliders()
    first = s.rank()
    s.move(c0=0.5, c2=-1.0)
    assert not np.array_equal(s.rank()["scores"], first["scores"])
    s.cumulative = {}  # the route: session["cumulative_adjustments"] = {}
    np.testing.assert_array_equal(s.rank()["scores"], first["scores"])
