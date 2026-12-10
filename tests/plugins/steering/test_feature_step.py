"""The SAE feature step (``latent-feature``, 2026-12-10) and the relative guard on fixed-length steps. numpy only.

    delta_h = eta_s * sum_c clip(v_c, -1, 1) * unit(sum_u p_cu d_u)

with p_c the concept's prototype weights over its units and d_u the unit decoder rows. The slider and the text step
are both steps along decoder directions of named units; the slider's weights come from the person, the text's from
the sentence. Without the Flask stack:  python -m pytest -q --noconftest tests/plugins/steering/test_feature_step.py"""

import numpy as np
import pytest

from server.plugins.steering import constants as C
from server.plugins.steering.recommendation import example_step as es
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import latent_steering as ls
from server.plugins.steering.recommendation import text_bridge as tb
from tests.plugins.steering.test_latent_steering import _steering
from tests.plugins.steering.test_text_bridge import CFG, ITEM_IDS, _artifact, _setup, _table

ETA = 0.1322625


def _unit_rows(st):
    """The same steering engine with unit-norm decoder rows (as the trained SAE has), so a code edit decodes exactly."""
    w = st.decoder_w / np.linalg.norm(st.decoder_w, axis=1, keepdims=True)
    return ls.ShareSteering(st.items, st.encoder_w, st.encoder_b, w, st.decoder_b, st.k, st.item_codes, st.cluster_map)


def _expected_direction(st, c):
    units = st.cluster_map[c]
    rows = st.decoder_w[units] / np.linalg.norm(st.decoder_w[units], axis=1, keepdims=True)
    p = st.prototypes[c]
    d = p @ rows
    return d / np.linalg.norm(d)


def _runtime(st):
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = st
    runtime.labels = {c: c for c in st.cluster_map}
    return runtime


def _seed(st, rng=5):
    return np.random.default_rng(rng).normal(size=st.items.shape[1]).astype(np.float32)


# -- registration and defaults -----------------------------------------------------------------------------------


def test_the_strategy_is_registered_beside_the_others_and_its_knob_is_slider_step_norm():
    assert "latent-feature" in C.SUPPORTED_RERANKING_STRATEGIES and "latent-feature" in C.LATENT_STRATEGIES
    for old in ("latent-centroid", "latent-encoder", "latent-additive", "latent-share"):
        assert old in C.LATENT_STRATEGIES
    assert C.LATENT_BETA_KNOBS["latent-feature"] == ("slider_step_norm", C.DEFAULT_SLIDER_STEP_NORM)
    assert C.default_latent_beta("latent-feature") == C.DEFAULT_SLIDER_STEP_NORM == 0.264525  # the artifact's step_norm
    assert C.default_latent_beta("latent-centroid") == 2.15 and C.default_latent_beta("latent-encoder") == 12.0123
    assert C.latent_beta("latent-feature", {"slider_step_norm": ETA}) == ETA


# -- the direction and the step ----------------------------------------------------------------------------------


def test_direction_is_the_unit_of_the_prototype_weighted_sum_of_unit_decoder_rows():
    st = _steering()
    for c in st.cluster_map:
        d = st.feature_direction(c)
        assert d.shape == (st.items.shape[1],)
        assert np.linalg.norm(d) == pytest.approx(1.0)
        np.testing.assert_allclose(d, _expected_direction(st, c), atol=1e-12)
    assert st.feature_direction("c1") is st.feature_direction("c1")  # built once


def test_the_length_is_eta_times_abs_v_and_v_is_clipped():
    st = _steering()
    for v in (1.0, 0.25, -0.6, -1.0):
        assert np.linalg.norm(st.feature_shift({"c1": v}, ETA)) == pytest.approx(ETA * abs(v))
    np.testing.assert_allclose(st.feature_shift({"c1": 7.0}, ETA), st.feature_shift({"c1": 1.0}, ETA))
    np.testing.assert_allclose(st.feature_shift({"c1": -7.0}, ETA), st.feature_shift({"c1": -1.0}, ETA))
    assert np.all(st.feature_shift({"c1": 1e-9, "nope": 1.0}, ETA) == 0)  # a value below 1e-6 and an unknown concept


def test_less_is_exactly_minus_more_and_two_sliders_add():
    st = _steering()
    np.testing.assert_array_equal(st.feature_shift({"c4": -0.7}, ETA), -st.feature_shift({"c4": 0.7}, ETA))
    both = st.feature_shift({"c1": 0.5, "c4": -0.8}, ETA)
    np.testing.assert_allclose(both, st.feature_shift({"c1": 0.5}, ETA) + st.feature_shift({"c4": -0.8}, ETA), atol=1e-15)
    np.testing.assert_allclose(st.feature_shift({"c1": 1.0}, 2 * ETA), 2 * st.feature_shift({"c1": 1.0}, ETA), atol=1e-15)


def test_zero_sliders_give_the_identical_ranking_and_the_scores_are_h_plus_the_step():
    st = _steering()
    runtime, seed = _runtime(st), _seed(st)
    plain = runtime.rank(seed, {}, 0.2, operator="latent-feature", beta=ETA)
    np.testing.assert_array_equal(plain["scores"], plain["base_scores"])
    assert plain["moved_share"] == 0.0
    state = st.user_state(np.asarray(seed, dtype=np.float64))
    out = runtime.rank(seed, {"2": 1.2, "3": 1.2}, 0.2, operator="latent-feature", beta=ETA)  # cumulative 2.4/2 -> 1
    expected = st.items @ (state.h + st.feature_shift(out["cluster_values"], ETA))
    np.testing.assert_allclose(out["scores"], expected, atol=1e-9)
    assert not np.array_equal(out["scores"], out["base_scores"])


def test_a_more_step_is_the_decode_of_a_non_negative_edit_on_the_concepts_units_and_less_is_not():
    st = _unit_rows(_steering())
    state = st.user_state(st.items[[1, 4, 7]].mean(axis=0))
    c = "c1"
    units = st.cluster_map[c]
    shift = st.feature_shift({c: 1.0}, ETA)
    # the code edit u on the concept's units: sigma * scale * u W_d = delta_h, with u_j = eta * p_j / (|D_c| sigma scale) >= 0
    D = st.prototypes[c] @ st.decoder_w[units]
    u = np.zeros(st.decoder_w.shape[0])
    u[units] = ETA * st.prototypes[c] / np.linalg.norm(D) / (state.sigma * state.scale)
    assert u.min() >= 0
    np.testing.assert_allclose(state.sigma * state.scale * (u @ st.decoder_w), shift, atol=1e-12)
    # the same step as the app applies it: through the operator (minimum-norm preimage of the step)
    z_new = st.edit_with_operator(state.z, {c: 1.0}, "latent-feature", beta=ETA, state=state)
    np.testing.assert_allclose(st.scores(state, z_new), st.items @ (state.h + shift), atol=1e-8)
    # "less" is minus the step: the edit -u is negative on the concept's units, so it is not a non-negative edit
    assert (-u).min() < 0 and np.linalg.norm(st.feature_shift({c: -1.0}, ETA) + shift) == 0


def test_unknown_operator_arguments_are_refused_and_the_old_operators_are_unchanged():
    st = _steering()
    state = st.user_state(st.items[[2, 5]].mean(axis=0))
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, {"c1": 1.0}, "latent-feature", state=state)  # beta missing
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, {"c1": 1.0}, "latent-feature", beta=ETA)  # state missing
    v = {"c1": 0.6, "c4": -1.0}
    np.testing.assert_array_equal(st.step_shift(v, "latent-centroid", 2.15, state), st.centroid_shift(v, 2.15))
    np.testing.assert_array_equal(st.step_shift(v, "latent-encoder", 12.0, state), st.encoder_shift(v, 12.0, state.sigma))
    np.testing.assert_array_equal(st.step_shift(v, "latent-feature", ETA, state), st.feature_shift(v, ETA))
    with pytest.raises(ValueError):
        st.step_shift(v, "latent-additive", 1.0, state)


def test_slider_and_text_steps_sum_in_the_same_place():
    st = _steering()
    runtime, seed = _runtime(st), _seed(st)
    state = st.user_state(np.asarray(seed, dtype=np.float64))
    text_step = np.random.default_rng(3).normal(size=st.items.shape[1])
    text_step *= ETA / np.linalg.norm(text_step)
    out = runtime.rank(seed, {"2": 2.0}, 0.2, operator="latent-feature", beta=ETA, text_vector=text_step / ETA)
    expected = st.items @ (state.h + st.feature_shift(out["cluster_values"], ETA) + text_step)
    np.testing.assert_allclose(out["scores"], expected, atol=1e-8)
    assert out["moved_share"] == pytest.approx(
        np.linalg.norm(st.feature_shift(out["cluster_values"], ETA) + text_step) / np.linalg.norm(state.h))
    assert "error" not in out["unit_effect"]


def test_a_cancelling_direction_gives_no_step():
    st = _steering()
    units = st.cluster_map["c1"]
    w = st.decoder_w.copy()
    w[units[1]] = -w[units[0]]  # two unit rows that cancel under equal prototype weights
    cancel = ls.ShareSteering(st.items, st.encoder_w, st.encoder_b, w, st.decoder_b, st.k, st.item_codes, st.cluster_map)
    cancel.prototypes["c1"] = np.array([0.5, 0.5, 0.0])
    assert np.all(cancel.feature_direction("c1") == 0) and np.all(cancel.feature_shift({"c1": 1.0}, ETA) == 0)


# -- the config -----------------------------------------------------------------------------------------------


def test_settings_carry_slider_step_norm_and_the_old_knobs_are_unchanged():
    from server.plugins.steering.study_config import get_reranking_settings

    strategy, params = get_reranking_settings({"reranking_strategy": "latent-feature", "slider_step_norm": ETA}, {})
    assert strategy == "latent-feature" and params["slider_step_norm"] == ETA
    assert get_reranking_settings({"reranking_strategy": "latent-feature"}, {})[1]["slider_step_norm"] == 0.264525
    assert get_reranking_settings({"reranking_strategy": "latent-feature", "slider_step_norm": 1.0},
                                  {"slider_step_norm": ETA})[1]["slider_step_norm"] == ETA  # the approach wins
    _, old = get_reranking_settings({"reranking_strategy": "latent-centroid"}, {})
    assert old["latent_centroid_beta"] == 2.15 and old["latent_encoder_beta"] == 12.0123


# -- the text step (unchanged mechanism) -----------------------------------------------------------------------


def _big_artifact(ss, n_atoms=40, **kw):
    art = _artifact(d_item=ss.items.shape[1], **kw)
    rng = np.random.default_rng(21)
    atoms = rng.normal(size=(n_atoms, ss.items.shape[1]))
    art.atoms = atoms / np.linalg.norm(atoms, axis=1, keepdims=True)
    art.atom_ids = np.array([f"u{j}" for j in range(n_atoms)])
    art.atom_labels = np.array([f"Label {j}" for j in range(n_atoms)])
    return art


def test_text_uses_at_most_20_units_per_clause_and_less_is_minus_more():
    ss = _steering(n_items=30, d=40)
    art = _big_artifact(ss)
    rows = tb.check_artifact(art, "fake-encoder", ITEM_IDS, ss.items.shape[1])
    table = _table(art)
    cfg = {**CFG, "k": 20}
    more = tb.request_step("more space", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    less = tb.request_step("less space", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    assert 0 < len(more["clauses"][0]["code"]) <= 20 and len(less["clauses"][0]["code"]) <= 20
    np.testing.assert_allclose(less["step"], -more["step"], atol=1e-15)
    assert np.linalg.norm(more["step"]) == pytest.approx(ETA)
    two = tb.request_step("more space, more comedy", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    assert all(len(c["code"]) <= 20 for c in two["clauses"])


def test_uniform_attention_gives_no_step_and_so_does_a_noise_direction():
    ss, art, rows = _setup(popularity=False, linear=False)
    table = _table(art)
    cfg = {**CFG, "form": "kernel", "beta": 0.0, "dictionary": "unit"}  # beta 0: uniform attention
    used = rows[rows >= 0]
    mean_used = np.asarray(ss.items[used], dtype=np.float64).mean(axis=0)
    art.centre = mean_used  # the artifact's centre equals the mean of the attended rows: f = 0
    out = tb.request_step("more space", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    assert np.linalg.norm(out["step"]) == 0
    # a centre that differs by rounding noise only (1e-9: above the absolute 1e-12 guard, far below the relative one)
    art.centre = mean_used + 1e-9 * np.random.default_rng(0).normal(size=mean_used.shape)
    out = tb.request_step("more space", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    assert np.linalg.norm(out["step"]) == 0 and out["clauses"][0]["code"] == []
    # a real direction of the same kind still gets its full step
    cfg["beta"] = 4.0
    art.centre = mean_used
    out = tb.request_step("more space", lambda q: table[q], art, ss.items, rows, cfg, ETA)
    assert np.linalg.norm(out["step"]) == pytest.approx(ETA)


# -- the relative guard --------------------------------------------------------------------------------------


def test_the_relative_guard_helpers():
    assert tb.REL_TOL == 1e-6
    assert tb.informative(1e-3, 1.0) and tb.informative(1e-5, 1.0)
    assert not tb.informative(1e-7, 1.0) and not tb.informative(1e-9, 1.0) and not tb.informative(0.0, 1.0)
    assert not tb.informative(1e-13, 1e-9) and tb.informative(1e-3, 1e-9)  # the scale matters
    assert tb.typical_norm(np.eye(5) * 2.0) == pytest.approx(2.0) and tb.typical_norm(np.zeros((0, 3))) == 1.0


def test_clicks_with_a_noise_difference_give_no_step_but_a_real_one_does():
    ss, art, _rows = _setup()
    index_of = {m: i for i, m in enumerate(ITEM_IDS)}
    cfg = {"act": "dense", "k": 3, "nonneg": False, "dictionary": "unit", "top_n": 2}
    items = ss.items
    marks = [{"movie_id": ITEM_IDS[2], "direction": 1}]
    # centre = the marked movie's vector up to 1e-9 noise: d is noise (above 1e-12, below 1e-6 of the unit items)
    centre = items[2] + 1e-9 * np.random.default_rng(1).normal(size=items.shape[1])
    out = es.round_step(marks, items, index_of, centre, art, cfg, ETA)
    assert np.linalg.norm(out["step"]) == 0 and out["code"] == []
    centre = items.mean(axis=0)
    out = es.round_step(marks, items, index_of, centre, art, cfg, ETA)
    assert np.linalg.norm(out["step"]) == pytest.approx(ETA)
    # the coded direction is also judged against d
    coded = es.round_step(marks, items, index_of, centre, art, {**cfg, "act": "coded"}, ETA)
    assert np.linalg.norm(coded["step"]) in (pytest.approx(ETA), 0.0)


def test_the_proposed_study_config_is_the_old_one_with_the_feature_step():
    import json
    from pathlib import Path

    qa = Path(__file__).resolve().parents[3] / "qa/configs"
    old = json.loads((qa / "study_s_t_c.json").read_text(encoding="utf-8"))
    new = json.loads((qa / "study_s_t_c_feature.json").read_text(encoding="utf-8"))
    assert "PROPOSAL" in new.pop("_comment")
    assert new.pop("slider_step_norm") == ETA and new.pop("reranking_strategy") == "latent-feature"
    old.pop("reranking_strategy")
    assert new["slider_pool"] == "not_mixed"
    models = {m["id"]: m for m in new["models"]}
    assert models["t"]["text_bridge"].pop("step_norm") == ETA and models["c"]["example_step"].pop("step_norm") == ETA
    assert new == old
