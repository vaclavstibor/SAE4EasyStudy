"""Condition C ("clicks", recommendation/example_step.py): the step from marked movies. numpy only, toy data.

    d_g = mean of the marked movies' unit embeddings - mean of all movies;  step = sum_g s_g step_norm unit(d_g)
    accumulated over the block's requests; the bars are the text bridge's code of d_g (the same code path).
"""

import numpy as np
import pytest

from server.plugins.steering.recommendation import example_step as es
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import text_bridge as tb
from tests.plugins.steering.test_text_bridge import ITEM_IDS, _runtime, _setup, _table

CFG = {"act": "dense", "k": 3, "nonneg": False, "top_n": 2, "step_norm": None}


def _unit(x):
    return x / np.linalg.norm(x)


def _env():
    ss, art, rows = _setup()
    index_of = {m: i for i, m in enumerate(ITEM_IDS)}
    centre = ss.items.mean(axis=0)
    return ss, art, rows, index_of, centre


def _round(marks, cfg=None, step_norm=0.5):
    ss, art, _rows, index_of, centre = _env()
    return es.round_step(marks, ss.items, index_of, centre, art, {**CFG, **(cfg or {})}, step_norm), ss, art


def _d(ss, ids):
    return ss.items[[ITEM_IDS.index(m) for m in ids]].mean(axis=0) - ss.items.mean(axis=0)


def test_only_more_is_one_full_step_from_the_mean_of_all_toward_the_marked_movies():
    marks = [{"movie_id": 1002, "direction": 1}, {"movie_id": 1005, "direction": 1}]
    out, ss, _ = _round(marks)
    assert np.allclose(out["step"], 0.5 * _unit(_d(ss, [1002, 1005])))
    assert out["kind"] == "more-minus-all" and out["more_movie_ids"] == [1002, 1005] and out["less_movie_ids"] == []
    assert out["step_norm"] == pytest.approx(0.5) and out["step_norm_group"] == 0.5
    # one movie or three: the same full step, only the direction changes
    for ids in ([1002], [1002, 1005, 1009]):
        res, _, _ = _round([{"movie_id": m, "direction": 1} for m in ids])
        assert res["step_norm"] == pytest.approx(0.5)


def test_only_less_points_from_the_marked_movies_to_the_mean_of_all():
    out, ss, _ = _round([{"movie_id": 1011, "direction": -1}, {"movie_id": 1012, "direction": -1}])
    assert out["kind"] == "all-minus-less" and out["less_movie_ids"] == [1011, 1012]
    assert np.allclose(out["step"], -0.5 * _unit(_d(ss, [1011, 1012])))


def test_more_and_less_is_one_step_along_mean_more_minus_mean_less():
    marks = [{"movie_id": 1002, "direction": 1}, {"movie_id": 1011, "direction": -1}, {"movie_id": 1012, "direction": -1}]
    out, ss, _ = _round(marks)
    rows = lambda ids: ss.items[[ITEM_IDS.index(m) for m in ids]].mean(axis=0)  # noqa: E731
    assert out["kind"] == "more-minus-less"
    assert np.allclose(out["step"], 0.5 * _unit(rows([1002]) - rows([1011, 1012])))
    assert out["step_norm"] == pytest.approx(0.5)  # one full slider step per request, not one per side
    # the code is of that one direction; swapping more and less flips every coefficient
    swapped, _, _ = _round([{"movie_id": 1002, "direction": -1}, {"movie_id": 1011, "direction": 1},
                            {"movie_id": 1012, "direction": 1}])
    assert [c["atom_id"] for c in swapped["code"]] == [c["atom_id"] for c in out["code"]]
    assert np.allclose([c["coef"] for c in swapped["code"]], [-c["coef"] for c in out["code"]])
    assert np.allclose(swapped["step"], -out["step"])


def test_the_code_is_the_text_bridges_code_of_the_same_direction(monkeypatch):
    """The same code path: T's request_step coding a clause whose bridge output is d gives the same atoms and
    coefficients, and with act=coded the same step."""
    ss, art, rows, index_of, centre = _env()
    marks = [{"movie_id": 1003, "direction": 1}, {"movie_id": 1007, "direction": 1}]
    d = _d(ss, [1003, 1007])
    monkeypatch.setattr(tb, "bridge_linear", lambda q, art: d)
    t_cfg = {"form": "linear", "beta": None, "nonneg": False, "k": 3, "dictionary": "unit", "step_norm": None,
             "top_n": 2, "stoplist": ()}
    t_out = tb.request_step("more space", lambda q: _table(art)["space"], art, ss.items, rows, t_cfg, 0.5)
    coded = es.round_step(marks, ss.items, index_of, centre, art, {**CFG, "act": "coded"}, 0.5)
    assert [c["atom_id"] for c in coded["code"]] == [c["atom_id"] for c in t_out["code"]]
    assert np.allclose([c["coef"] for c in coded["code"]], [c["coef"] for c in t_out["code"]])
    assert np.allclose(coded["step"], t_out["step"])
    assert coded["residual"] == pytest.approx(t_out["clauses"][0]["residual"])
    # dense (the default) applies d itself; the code is the same, its weights are on the unit d
    dense = es.round_step(marks, ss.items, index_of, centre, art, CFG, 0.5)
    assert np.allclose(dense["step"], 0.5 * _unit(d))
    assert [c["atom_id"] for c in dense["code"]] == [c["atom_id"] for c in t_out["code"]]
    assert np.allclose([c["coef_raw"] for c in dense["code"]], [c["coef_raw"] for c in t_out["code"]])
    assert np.allclose([c["coef"] * np.linalg.norm(d) for c in dense["code"]], [c["coef_raw"] for c in t_out["code"]])


def test_marks_accumulate_over_the_block_like_slider_values():
    ss, art, _rows, index_of, centre = _env()
    r1 = [{"movie_id": 1002, "direction": 1}]
    r2 = [{"movie_id": 1020, "direction": -1}]
    out = es.block_step([r1, [], r2], ss.items, index_of, centre, art, CFG, 0.5)
    single = [es.round_step(r, ss.items, index_of, centre, art, CFG, 0.5)["step"] for r in (r1, r2)]
    assert np.allclose(out["step"], single[0] + single[1])
    assert len(out["rounds"]) == 3 and out["rounds"][1]["step_norm"] == 0.0 and out["rounds"][1]["kind"] == "none"
    assert len(out["code"]) == 2 * CFG["k"]  # each request coded on its own (as T codes each clause)


def test_unknown_movies_and_empty_rounds_change_nothing():
    out, _, _ = _round([{"movie_id": 7, "direction": 1}])  # 7 is not in the catalogue
    assert out["step_norm"] == 0.0 and out["code"] == [] and out["n_more_found"] == 0 and out["kind"] == "none"
    assert out["more_movie_ids"] == [7]  # logged as marked
    out, _, _ = _round([{"movie_id": 7, "direction": 1}, {"movie_id": 1003, "direction": -1}])
    assert out["kind"] == "all-minus-less"  # the side that is in the catalogue
    out, _, _ = _round([])
    assert out["step_norm"] == 0.0 and out["kind"] == "none" and out["code"] == []
    with pytest.raises(ValueError, match="act"):
        _round([{"movie_id": 1002, "direction": 1}], {"act": "both"})
    with pytest.raises(ValueError, match="dictionary"):
        _round([{"movie_id": 1002, "direction": 1}], {"dictionary": "decoder"})  # the toy artifact has unit atoms


def test_clean_marks_keeps_the_last_mark_per_movie_and_only_the_list_on_screen():
    raw = [{"movie_id": 1, "direction": 1}, {"movie_id": 2, "direction": -1}, {"movie_id": 1, "direction": -1},
           {"movie_id": 3, "direction": 1}, {"movie_id": 3, "direction": 0}, {"movie_id": "x", "direction": 1},
           {"movie_id": 4, "direction": 5}, {"movie_id": 9, "direction": 1}, None]
    assert es.clean_marks(raw, allowed=[1, 2, 3, 4]) == [{"movie_id": 2, "direction": -1}, {"movie_id": 1, "direction": -1}]
    assert {"movie_id": 9, "direction": 1} in es.clean_marks(raw)


def test_runtime_uses_the_text_bridge_atoms_and_step_norm_and_rank_applies_the_step(monkeypatch):
    ss, art, rows = _setup()
    runtime = _runtime(ss, art, rows, _table(art))
    runtime.index_of = {m: i for i, m in enumerate(ITEM_IDS)}
    beta = 2.15
    rounds = [[{"movie_id": 1002, "direction": 1}, {"movie_id": 1009, "direction": -1}]]
    out = runtime.example_step(rounds, CFG, beta)
    assert out["step_norm_group"] == pytest.approx(tb.default_step_norm(ss.centroids, beta))  # toy artifact: 0
    art.step_norm = 0.264525
    out = runtime.example_step(rounds, CFG, beta)
    assert out["step_norm_group"] == 0.264525 and len(out["shown"]) == CFG["top_n"]
    assert out["atom_kind"] == art.atom_kind
    assert runtime.example_step(rounds, {**CFG, "step_norm": 0.7}, beta)["step_norm_group"] == 0.7
    # the controller hands rank() step / beta; rank adds beta * that: h' = h + step (exactly)
    runtime.item_ids = list(range(ss.items.shape[0]))
    seed = np.random.default_rng(5).normal(size=ss.items.shape[1])
    state = ss.user_state(seed)
    got = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=beta, text_vector=out["step"] / beta)
    assert np.allclose(got["scores"], ss.scores(state, ss._edit_from_shift(state, out["step"])))


def test_the_study_defaults_are_the_text_bridges_frozen_code():
    from server.plugins.steering.constants import DEFAULT_EXAMPLE_STEP, DEFAULT_TEXT_BRIDGE

    assert DEFAULT_EXAMPLE_STEP["act"] == "dense"
    assert tuple(es.ACT_CHOICES) == tuple(__import__("server.plugins.steering.constants", fromlist=["x"]).EXAMPLE_STEP_ACTS)
    for key in ("k", "nonneg", "dictionary", "top_n", "step_norm"):
        assert DEFAULT_EXAMPLE_STEP[key] == DEFAULT_TEXT_BRIDGE[key]
    assert lr.LatentRuntime.example_step.__doc__
