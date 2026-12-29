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


def test_clicks_per_action_give_one_step_from_all_requests_in_force():
    ss, art, _rows = _setup()
    index_of = {m: i for i, m in enumerate(ITEM_IDS)}
    cfg = {"act": "dense", "k": 3, "nonneg": False, "dictionary": "unit", "top_n": 2}
    items, centre = ss.items, ss.items.mean(axis=0)
    r1 = [{"movie_id": ITEM_IDS[2], "direction": 1}]
    r2 = [{"movie_id": ITEM_IDS[4], "direction": 1}, {"movie_id": ITEM_IDS[1], "direction": -1}]
    r3 = [{"movie_id": ITEM_IDS[0], "direction": -1}]
    one_old = es.block_step([r1], items, index_of, centre, art, cfg, ETA)
    one_new = es.block_step([r1], items, index_of, centre, art, {**cfg, "step_per_action": True}, ETA)
    assert np.allclose(one_old["step"], one_new["step"]) and one_new["action_scale"] == pytest.approx(1.0)
    old = es.block_step([r1, r2, r3], items, index_of, centre, art, cfg, ETA)
    new = es.block_step([r1, r2, r3], items, index_of, centre, art, {**cfg, "step_per_action": True}, ETA)
    assert not old["step_per_action"] and old["action_scale"] == 1.0
    assert np.linalg.norm(old["step"]) != pytest.approx(ETA)  # the old rule: every request adds its own step
    assert np.linalg.norm(new["step"]) == pytest.approx(ETA) and new["step_norm"] == pytest.approx(ETA)
    assert np.allclose(new["step"], ETA * old["step"] / np.linalg.norm(old["step"]))  # the direction of the sum
    assert new["action_scale"] == pytest.approx(ETA / np.linalg.norm(old["step"]))
    for a, b in zip(old["code"], new["code"]):  # the bars are scaled like the step
        assert b["coef"] == pytest.approx(a["coef"] * new["action_scale"])
    # the same marks with opposite signs cancel: no step and no bars
    r1_back = [{"movie_id": ITEM_IDS[2], "direction": -1}]
    gone = es.block_step([r1, r1_back], items, index_of, centre, art, {**cfg, "step_per_action": True}, ETA)
    assert np.linalg.norm(gone["step"]) == 0 and gone["code"] == [] and gone["action_scale"] == 0.0
    assert np.linalg.norm(es.block_step([], items, index_of, centre, art, {**cfg, "step_per_action": True}, ETA)["step"]) == 0


def test_the_proposed_study_config_is_the_old_one_with_the_feature_step():
    import json
    from pathlib import Path

    qa = Path(__file__).resolve().parents[3] / "qa/configs"
    old = json.loads((qa / "study_s_t_c.json").read_text(encoding="utf-8"))
    new = json.loads((qa / "study_s_t_c_feature.json").read_text(encoding="utf-8"))
    comment = new.pop("_comment")
    assert "Step approved on 2026-12-10" in comment and "fixes this file by its checksum" in comment
    assert new.pop("num_sliders") == 16  # the code's default made explicit
    assert new.pop("slider_step_norm") == ETA and new.pop("reranking_strategy") == "latent-feature"
    assert new.pop("step_per_action") is True
    old.pop("reranking_strategy")
    # no goal step in the intended study (author, 2026-12-13): the flag and the one sentence of the introduction that named it
    goal_li = "<li>Write down one short goal. It is the same for all three approaches.</li>"
    assert new.pop("require_goal") is False and old.pop("require_goal") is True
    assert goal_li not in new["text_overrides"]["study_intro"]
    old["text_overrides"]["study_intro"] = old["text_overrides"]["study_intro"].replace(goal_li, "")
    # the slider catalogue of the intended study (author, 2026-12-13); the earlier one is study_s_t_c_feature_224.json
    assert new.pop("slider_pool") == "intervention_aware" and old.pop("slider_pool") == "not_mixed"
    # every list recommends only among the movies with reviews (author, 2026-12-25); the old configuration: all movies
    assert new.pop("candidate_movies") == "reviewed" and "candidate_movies" not in old
    # the code's default made explicit (2026-12-27: the file is frozen by checksum)
    assert new.pop("prefill_starting_selection") is True and "prefill_starting_selection" not in old
    models = {m["id"]: m for m in new["models"]}
    assert models["t"]["text_bridge"].pop("step_norm") == ETA and models["c"]["example_step"].pop("step_norm") == ETA
    # the word is "accumulate" in the file, after the normaliser and in the route (test below)
    assert new["text_steering"].pop("composition_mode") == "accumulate" == models["t"].pop("text_composition_mode")
    old["text_steering"].pop("composition_mode")
    for m in old["models"]:
        m.pop("text_composition_mode", None)
    # the approaches are shown under their names (supervisor and author, 2026-12-28): the option, the three names and the
    # one sentence of the introduction that names them; nothing else of the file differs
    assert new.pop("approach_naming") == "names" and "approach_naming" not in old
    assert [m["name"] for m in new["models"]] == ["Slider Approach", "Textual Approach", "Example Approach"]
    for m, earlier_m in zip(new["models"], old["models"]):
        m["name"] = earlier_m["name"]
    named = "The approaches are called the Slider Approach, the Textual Approach and the Example Approach."
    lettered = "The approaches are called Approach A, Approach B and Approach C."
    assert named in new["text_overrides"]["study_intro"] and lettered in old["text_overrides"]["study_intro"]
    # the announced time (author, 2026-12-29): 25 to 30 minutes in the study's file; the earlier files keep 30 to 35
    assert new.pop("time_estimate") == "about 25 to 30 minutes" and old.pop("time_estimate") == "about 30 to 35 minutes"
    assert "It takes about 25 to 30 minutes." in new["text_overrides"]["study_intro"]
    # two sentences on the task and the catalogue (author, 2026-12-29), in the study's file only
    note = ("<p>This is a recommender, not a search engine: you are not looking for one particular movie. "
            "We are interested in what each approach recommends once you have told it what you want. "
            "The catalogue of movies is limited, so a title you know may be missing; this is by design, so please do "
            "not let it put you off.</p>")
    assert new["text_overrides"]["study_intro"].count(note) == 1
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(note, "")
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(
        "It takes about 25 to 30 minutes.", "It takes about 30 to 35 minutes.")
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(named, lettered)
    assert new == old


def test_the_config_with_the_earlier_catalogue_differs_in_the_catalogue_only():
    import json
    from pathlib import Path

    qa = Path(__file__).resolve().parents[3] / "qa/configs"
    new = json.loads((qa / "study_s_t_c_feature.json").read_text(encoding="utf-8"))
    earlier = json.loads((qa / "study_s_t_c_feature_224.json").read_text(encoding="utf-8"))
    new.pop("_comment"), earlier.pop("_comment")
    assert new.pop("slider_pool") == "intervention_aware" and earlier.pop("slider_pool") == "not_mixed"
    # and, since 2026-12-25, in the candidates: the earlier configuration recommends among all movies, as it did
    assert new.pop("candidate_movies") == "reviewed" and "candidate_movies" not in earlier
    # written out in the study's file only; the earlier file gets the same value from the default
    assert new.pop("prefill_starting_selection") is True and "prefill_starting_selection" not in earlier
    # the approaches are shown under their names (supervisor and author, 2026-12-28): the option, the three names and the
    # one sentence of the introduction that names them; nothing else of the file differs
    assert new.pop("approach_naming") == "names" and "approach_naming" not in earlier
    assert [m["name"] for m in new["models"]] == ["Slider Approach", "Textual Approach", "Example Approach"]
    for m, earlier_m in zip(new["models"], earlier["models"]):
        m["name"] = earlier_m["name"]
    named = "The approaches are called the Slider Approach, the Textual Approach and the Example Approach."
    lettered = "The approaches are called Approach A, Approach B and Approach C."
    assert named in new["text_overrides"]["study_intro"] and lettered in earlier["text_overrides"]["study_intro"]
    # the announced time (author, 2026-12-29): 25 to 30 minutes in the study's file; the earlier files keep 30 to 35
    assert new.pop("time_estimate") == "about 25 to 30 minutes" and earlier.pop("time_estimate") == "about 30 to 35 minutes"
    assert "It takes about 25 to 30 minutes." in new["text_overrides"]["study_intro"]
    # two sentences on the task and the catalogue (author, 2026-12-29), in the study's file only
    note = ("<p>This is a recommender, not a search engine: you are not looking for one particular movie. "
            "We are interested in what each approach recommends once you have told it what you want. "
            "The catalogue of movies is limited, so a title you know may be missing; this is by design, so please do "
            "not let it put you off.</p>")
    assert new["text_overrides"]["study_intro"].count(note) == 1
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(note, "")
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(
        "It takes about 25 to 30 minutes.", "It takes about 30 to 35 minutes.")
    new["text_overrides"]["study_intro"] = new["text_overrides"]["study_intro"].replace(named, lettered)
    assert new == earlier


def test_the_written_prefill_key_changes_nothing_the_application_reads():
    import json
    from pathlib import Path

    from server.plugins.steering.study_config import normalize_study_config

    written = json.loads((Path(__file__).resolve().parents[3] / "qa/configs/study_s_t_c_feature.json").read_text(
        encoding="utf-8"))
    without = {k: v for k, v in written.items() if k != "prefill_starting_selection"}
    assert len(without) == len(written) - 1
    assert normalize_study_config(written) == normalize_study_config(without)


# -- strength per user action (step_per_action; 2026-12-10) -------------------------------------------------------
#
# One action = one step: length eta * (the strongest part), direction = the unit vector of the signed sum of the parts.
# Default off keeps every part at a full step of its own (the old rule).


def _unit_of(x):
    return x / np.linalg.norm(x)


def test_per_action_sliders_one_part_is_the_old_rule():
    st = _steering()
    for v in (1.0, 0.25, -0.6, 7.0):
        np.testing.assert_allclose(st.feature_shift({"c1": v}, ETA, True), st.feature_shift({"c1": v}, ETA), atol=1e-15)


def test_per_action_sliders_k_parts_have_the_strongest_length_and_the_signed_sum_direction():
    st = _steering()
    vals = {"c0": 1.0, "c1": -0.5, "c2": 0.25}
    shift = st.feature_shift(vals, ETA, True)
    assert np.linalg.norm(shift) == pytest.approx(ETA * 1.0)  # the strongest part, not the sum of lengths
    raw = sum(v * st.feature_direction(c) for c, v in vals.items())
    np.testing.assert_allclose(shift / np.linalg.norm(shift), _unit_of(raw), atol=1e-12)
    old = st.feature_shift(vals, ETA)  # the default rule is longer and has the same direction
    assert np.linalg.norm(old) > np.linalg.norm(shift)
    np.testing.assert_allclose(old / np.linalg.norm(old), shift / np.linalg.norm(shift), atol=1e-12)
    # two full sliders: eta, not up to 2 eta
    two = st.feature_shift({"c0": 1.0, "c1": 1.0}, ETA, True)
    assert np.linalg.norm(two) == pytest.approx(ETA)


def test_per_action_sliders_cancelling_parts_give_no_step():
    st = _steering()
    st._feature_dirs["a"] = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
    st._feature_dirs["b"] = -st._feature_dirs["a"]
    st.cluster_map = {**st.cluster_map, "a": [0], "b": [1]}
    assert np.all(st.feature_shift({"a": 1.0, "b": 1.0}, ETA, True) == 0)
    assert np.linalg.norm(st.feature_shift({"a": 1.0, "b": 1.0}, ETA)) == 0  # the old rule cancels too
    # a part without a direction does not set the length
    st._feature_dirs["z"] = np.zeros(8)
    st.cluster_map["z"] = [2]
    assert np.linalg.norm(st.feature_shift({"a": 0.3, "z": 1.0}, ETA, True)) == pytest.approx(ETA * 0.3)


def test_per_action_flows_through_the_step_and_the_edit_and_the_default_is_unchanged():
    st = _unit_rows(_steering())
    vals = {"c0": 1.0, "c1": -0.5}
    state = st.user_state(_seed(st).astype(np.float64))
    np.testing.assert_allclose(st.step_shift(vals, "latent-feature", ETA, state), st.feature_shift(vals, ETA), atol=1e-15)
    np.testing.assert_allclose(st.step_shift(vals, "latent-feature", ETA, state, True), st.feature_shift(vals, ETA, True),
                               atol=1e-15)
    z_old = st.edit_with_operator(state.z, vals, "latent-feature", beta=ETA, state=state)
    z_off = st.edit_with_operator(state.z, vals, "latent-feature", beta=ETA, state=state, per_action=False)
    z_on = st.edit_with_operator(state.z, vals, "latent-feature", beta=ETA, state=state, per_action=True)
    np.testing.assert_array_equal(z_old, z_off)
    assert not np.allclose(z_on, z_off)


def test_rank_reports_the_per_action_step_length():
    st = _steering()
    runtime = _runtime(st)
    st.centroids = getattr(st, "centroids", None)
    seed = _seed(st)
    state = st.user_state(np.asarray(seed, dtype=np.float64))
    # two sliders at full: neuron values are v * slider_scale on every neuron of the concept
    adj = {}
    st_map = {}
    for c in ("c0", "c1"):
        for u in st.cluster_map[c]:
            adj[u] = 2.0
            st_map[u] = c
    runtime.steering = st
    st.neuron_to_cluster = st_map
    on = runtime.rank(seed, adj, 0.3, operator="latent-feature", beta=ETA, step_per_action=True)
    off = runtime.rank(seed, adj, 0.3, operator="latent-feature", beta=ETA)
    hn = np.linalg.norm(state.h)
    assert on["moved_share"] == pytest.approx(ETA / hn)
    assert off["moved_share"] > on["moved_share"]
    one = runtime.rank(seed, {u: 2.0 for u in st.cluster_map["c0"]} | {}, 0.3, operator="latent-feature", beta=ETA,
                       step_per_action=True)
    assert one["moved_share"] == pytest.approx(ETA / hn)


def _clause(query, sign=1, count=1):
    return {"phrase": query, "query": query, "sign": sign, "count": count}


def _text_step(clauses, per_action, ss, art, rows, table):
    cfg = {**CFG, "step_per_action": per_action}
    return tb.request_step("", lambda q: table[q], art, ss.items, rows, cfg, ETA, clauses=clauses)


def test_per_action_text_one_clause_is_the_old_rule_and_the_flag_is_reported():
    ss, art, rows = _setup()
    table = _table(art)
    for cl in ([_clause("space")], [_clause("space", -1, 1)]):
        off = _text_step(cl, False, ss, art, rows, table)
        on = _text_step(cl, True, ss, art, rows, table)
        np.testing.assert_allclose(on["step"], off["step"], atol=1e-12)
        assert on["step_per_action"] is True and off["step_per_action"] is False
        for a, b in zip(on["code"], off["code"]):
            assert a["coef"] == pytest.approx(b["coef"])


def test_per_action_text_k_clauses_length_is_eta_and_direction_the_count_weighted_signed_sum():
    ss, art, rows = _setup()
    table = _table(art)
    cl = [_clause("space", 1, 1), _clause("romance", -1, 2), _clause("comedy", 1, 3)]
    one = {q: _text_step([_clause(q)], False, ss, art, rows, table)["step"] / ETA for q in table}
    expected = 1 * one["space"] - 2 * one["romance"] + 3 * one["comedy"]
    on = _text_step(cl, True, ss, art, rows, table)
    off = _text_step(cl, False, ss, art, rows, table)
    assert np.linalg.norm(on["step"]) == pytest.approx(ETA)  # eta, whatever the counts (they are relative weights)
    np.testing.assert_allclose(on["step"] / np.linalg.norm(on["step"]), _unit_of(expected), atol=1e-12)
    np.testing.assert_allclose(off["step"], ETA * expected, atol=1e-12)  # the default rule is unchanged
    # the bars describe the step that is applied: step = eta * sum coef * atom
    applied = sum(c["coef"] * art.atoms[list(art.atom_ids).index(c["atom_id"])] for c in on["code"]) * ETA
    if CFG["dictionary"] == "unit":
        np.testing.assert_allclose(applied, on["step"], atol=1e-9)
    assert on["action_scale"] == pytest.approx(1.0 / np.linalg.norm(expected))
    # equal counts, many clauses: still one clause's length at most
    three = _text_step([_clause(q) for q in table], True, ss, art, rows, table)
    assert np.linalg.norm(three["step"]) <= ETA + 1e-12


def test_per_action_text_cancelling_clauses_give_no_step_and_no_bars():
    ss, art, rows = _setup()
    table = _table(art)
    table["space2"] = table["space"]  # the same direction under another query
    cl = [_clause("space", 1, 1), _clause("space2", -1, 1)]
    off = _text_step(cl, False, ss, art, rows, table)
    on = _text_step(cl, True, ss, art, rows, table)
    assert np.linalg.norm(off["step"]) < 1e-9
    assert np.linalg.norm(on["step"]) == 0 and on["code"] == [] and all(c["code"] == [] for c in on["clauses"])


def test_the_default_settings_keep_the_old_rule_and_the_proposed_config_sets_the_flag():
    import json
    from pathlib import Path

    from server.plugins.steering.study_config import get_reranking_settings

    assert get_reranking_settings({"reranking_strategy": "latent-feature"}, {})[1]["step_per_action"] is False
    assert get_reranking_settings({"reranking_strategy": "latent-feature", "step_per_action": True}, {})[1][
        "step_per_action"] is True
    assert get_reranking_settings({"reranking_strategy": "latent-feature", "step_per_action": True},
                                  {"step_per_action": False})[1]["step_per_action"] is False  # the approach wins
    qa = Path(__file__).resolve().parents[3] / "qa/configs"
    new = json.loads((qa / "study_s_t_c_feature.json").read_text(encoding="utf-8"))
    old = json.loads((qa / "study_s_t_c.json").read_text(encoding="utf-8"))
    assert new["step_per_action"] is True and "step_per_action" not in old


def test_per_action_text_a_repeated_clause_has_the_same_step_for_count_1_2_3():
    """Text budget (addendum 8): one clause asked again changes nothing in the step; its length stays eta."""
    ss, art, rows = _setup()
    table = _table(art)
    steps = [_text_step([_clause("space", 1, n)], True, ss, art, rows, table) for n in (1, 2, 3)]
    for out in steps:
        assert np.linalg.norm(out["step"]) == pytest.approx(ETA, abs=1e-12)
        np.testing.assert_allclose(out["step"], steps[0]["step"], atol=1e-12)
        assert out["clauses"][0]["count"] in (1, 2, 3)
        # the bars show the step that is applied: the same amounts for any count
        assert [c["coef"] for c in out["code"]] == pytest.approx([c["coef"] for c in steps[0]["code"]])
    less = [_text_step([_clause("space", -1, n)], True, ss, art, rows, table)["step"] for n in (1, 3)]
    np.testing.assert_allclose(less[1], less[0], atol=1e-12)
    np.testing.assert_allclose(less[0], -steps[0]["step"], atol=1e-12)


def test_per_action_text_counts_are_relative_weights_between_clauses():
    """Counts (2, 1): length eta; the direction lies between the equal-weight one and the first clause alone."""
    ss, art, rows = _setup()
    table = _table(art)
    unit = {q: _unit_of(_text_step([_clause(q)], True, ss, art, rows, table)["step"]) for q in ("space", "romance")}
    equal = _text_step([_clause("space"), _clause("romance")], True, ss, art, rows, table)["step"]
    skew = _text_step([_clause("space", 1, 2), _clause("romance", 1, 1)], True, ss, art, rows, table)["step"]
    first = _text_step([_clause("space")], True, ss, art, rows, table)["step"]
    assert np.linalg.norm(skew) == pytest.approx(ETA, abs=1e-12) and np.linalg.norm(equal) == pytest.approx(ETA, abs=1e-12)
    np.testing.assert_allclose(_unit_of(skew), _unit_of(2 * unit["space"] + unit["romance"]), atol=1e-12)
    cos = lambda a, b: float(_unit_of(a) @ _unit_of(b))
    assert cos(skew, first) > cos(equal, first)  # closer to the first clause than the equal weights are
    assert cos(skew, first) < 1 - 1e-6  # but not the first clause alone
    # the same clause asked "more" and "less" cancels: no step
    cancel = _text_step([_clause("space", 1, 1), _clause("space", -1, 1)], True, ss, art, rows, table)
    assert np.linalg.norm(cancel["step"]) == 0


def test_composition_mode_is_one_word_in_the_file_after_the_normaliser_and_in_the_route():
    """Addendum 8: the study config says "accumulate"; the normaliser keeps it; the route runs the bridge with it."""
    import json
    from pathlib import Path

    from server.plugins.steering.routes.steering import actions
    from server.plugins.steering.study_config import normalize_study_config

    raw = json.loads((Path(__file__).resolve().parents[3] / "qa/configs/study_s_t_c_feature.json").read_text(encoding="utf-8"))
    conf = normalize_study_config(raw)
    t = {m["id"]: m for m in conf["models"]}["t"]
    in_file = (raw["text_steering"]["composition_mode"], [m for m in raw["models"] if m["id"] == "t"][0]["text_composition_mode"])
    assert in_file == ("accumulate", "accumulate")
    assert conf["text_steering"]["composition_mode"] == t["text_composition_mode"] == "accumulate"
    assert actions._text_composition_mode(t, conf["text_steering"], bridge=True) == "accumulate"
    # the bridge accumulates whatever an older config said; the older text paths keep their behaviour
    assert actions._text_composition_mode({"text_composition_mode": "replace"}, {}, bridge=True) == "accumulate"
    assert actions._text_composition_mode(t, conf["text_steering"], bridge=False) == "replace"
    assert actions._text_composition_mode({"text_composition_mode": "add"}, {}, bridge=False) == "add"
    assert actions._compose_text_adjustments("accumulate", {"a": 0.3}, {"b": 0.2}) == {"b": 0.2}  # as before
    assert normalize_study_config({"text_steering": {"composition_mode": "replace"}})["text_steering"]["composition_mode"] == "replace"
