"""Tests for ``text_evidence = "text-bridge"`` (docs/equations.md §17): sentence -> vector -> bridge -> OMP code ->
step. numpy only, toy artifacts, the sentence encoder stubbed (no model download).

Without the Flask stack installed run:  python -m pytest -q --noconftest tests/plugins/steering/test_text_bridge.py"""

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import text_bridge as tb
from tests.plugins.steering.test_latent_steering import _steering

N_ITEMS, D_ITEM, D_TEXT, N_ATOMS = 30, 8, 6, 14
ITEM_IDS = list(range(1000, 1000 + N_ITEMS))
CFG = {"form": "linear", "beta": None, "nonneg": False, "k": 3, "dictionary": "unit", "step_norm": None, "top_n": 2,
       "stoplist": ("movies", "please", "of")}


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _artifact(seed=3, popularity=True, kernel=True, linear=True, encoder="fake-encoder", d_item=D_ITEM):
    rng = np.random.default_rng(seed)
    n = 12
    return tb.TextBridgeArtifact(
        encoder=encoder,
        neutral=rng.normal(size=D_TEXT) * 0.1,
        atoms=_unit(rng.normal(size=(N_ATOMS, d_item))),
        atom_kind="unit",
        atom_ids=np.array([f"u{j}" for j in range(N_ATOMS)]),
        atom_labels=np.array([f"Label {j}" for j in range(N_ATOMS)]),
        W=rng.normal(size=(D_TEXT, d_item)) if linear else None,
        popularity=_unit(rng.normal(size=d_item)) if popularity else None,
        x=_unit(rng.normal(size=(n, D_TEXT))).astype(np.float32) if kernel else None,
        movie_ids=np.array(ITEM_IDS[3:3 + n - 1] + [7]) if kernel else None,  # 7 is not in the catalogue
        meta="toy",
    )


def _table(art, seed=9):
    rng = np.random.default_rng(seed)
    return {w: rng.normal(size=D_TEXT) for w in ("space", "romance", "comedy")}


def _setup(**kw):
    ss = _steering()
    art = _artifact(d_item=ss.items.shape[1], **kw)
    rows = tb.check_artifact(art, "fake-encoder", ITEM_IDS, ss.items.shape[1])
    return ss, art, rows


def _step(text, art, ss, rows, table, cfg=None, step_norm=1.0):
    return tb.request_step(text, lambda q: table[q], art, ss.items, rows, {**CFG, **(cfg or {})}, step_norm)


# -- parsing -> vectors -> bridge (both forms) --------------------------------------------------


def test_parse_signs_and_intensity_words_are_ignored():
    ss, art, rows = _setup()
    table = _table(art)
    a = _step("more space", art, ss, rows, table)
    assert [(c["query"], c["sign"]) for c in a["clauses"]] == [("space", 1)]
    for text in ("a bit of space", "very much space", "slightly more space"):  # no intensity tuning
        assert np.allclose(_step(text, art, ss, rows, table)["f"], a["f"])
    b = _step("less space but comedy", art, ss, rows, table)
    assert [(c["query"], c["sign"]) for c in b["clauses"]] == [("space", -1), ("comedy", 1)]
    assert _step("", art, ss, rows, table)["clauses"] == [] and _step("please", art, ss, rows, table)["clauses"] == []


def test_a_list_after_less_is_lowered_and_the_noun_love_is_embedded():
    """What is embedded and with which sign (study author, 2026-12-25): the sign holds over a comma list, the
    verb "love" is dropped like "want", the noun "love" stays in the embedded words; the phrase is as typed."""
    from server.plugins.steering.constants import DEFAULT_TEXT_BRIDGE

    stop = tuple(DEFAULT_TEXT_BRIDGE["stoplist"])  # the study's stoplist

    def read(text):
        return [(c["query"], c["sign"]) for c in tb.parse_clauses(text, stop)]

    assert read("less romance, violence and gore") == [("romance", -1), ("violence", -1), ("gore", -1)]
    assert read("more feel-good comedies, less romance") == [("feel good comedies", 1), ("romance", -1)]
    assert read("a love story") == [("love story", 1)]
    assert read("no romance, a bit of comedy") == [("romance", -1), ("comedy", 1)]  # a quantity opens a new request
    assert read("no love stories") == [("love stories", -1)]
    assert read("I love dark thrillers") == [("dark thrillers", 1)]
    assert read("I don't love horror") == [("horror", -1)]
    assert [c["phrase"] for c in tb.parse_clauses("I love dark thrillers", stop)] == ["I love dark thrillers"]


def test_linear_bridge_formula_and_popularity_projection():
    ss, art, rows = _setup()
    table = _table(art)
    q = tb.centre_query(table["space"], art.neutral)
    f = tb.bridge_linear(q, art)
    p = art.popularity
    raw = art.W.T @ q
    assert np.allclose(f, raw - (raw @ p) * p) and abs(f @ p) < 1e-12
    art.popularity = None
    assert np.allclose(tb.bridge_linear(q, art), raw)


def test_kernel_bridge_is_the_cross_attention_difference_in_means():
    ss, art, rows = _setup()
    table = _table(art)
    q = tb.centre_query(table["romance"], art.neutral)
    got = tb.bridge_kernel(q, art, ss.items, rows, beta=2.0)
    use = [i for i in range(len(rows)) if rows[i] >= 0]
    s = np.array([float(art.x[i].astype(np.float64) @ q) for i in use])
    z = 2.0 * (s - s.mean()) / s.std()  # z-scored cosines: a query-dependent temperature
    w = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    E_use = np.array([ss.items[rows[i]] for i in use])
    want = w @ E_use - E_use.mean(axis=0)  # centred on the keyed movies' mean (no centre stored)
    if art.popularity is not None:
        p = art.popularity / np.linalg.norm(art.popularity)
        want = want - (want @ p) * p
    assert np.allclose(got, want) and rows[-1] == -1  # movies outside the catalogue never count
    art.centre = np.full(ss.items.shape[1], 0.01)  # a stored centre replaces the keyed mean
    got2 = tb.bridge_kernel(q, art, ss.items, rows, beta=2.0)
    want2 = w @ E_use - art.centre
    if art.popularity is not None:
        want2 = want2 - (want2 @ p) * p
    assert np.allclose(got2, want2)


def test_parse_clauses_is_unicode_safe_and_equal_on_ascii():
    from server.plugins.steering.recommendation.text_centroid import parse_phrases
    for t in ("less violence, more romance", "dark gritty crime thrillers", "romantic comedies but no musicals",
              "sci-fi without action"):
        assert [(c["query"], c["sign"]) for c in tb.parse_clauses(t)] == [(c["query"], c["sign"]) for c in parse_phrases(t)]
    # No English cue word, so the comma only lists words (2026-12-01 comma rule); accents survive.
    assert [c["query"] for c in tb.parse_clauses("méně násilí, více romantiky")] == ["méně násilí více romantiky"]


def test_nonneg_omp_codes_are_positive_and_recover_a_positive_mix():
    rng = np.random.default_rng(0)
    D = _unit(rng.normal(size=(40, 16)))
    y = 1.5 * D[3] + 0.5 * D[17]
    res = tb.omp_nonneg(D, y, 4)
    assert {3, 17} <= set(res["support"]) and (np.asarray(res["coef"]) > 0).all()
    assert np.linalg.norm(res["residual"]) < 1e-8
    assert np.allclose(tb.nnls(D[[3, 17]].T, y), [1.5, 0.5])


def test_linear_bridge_makes_negation_and_clause_sum_exact():
    ss, art, rows = _setup()
    table = _table(art)
    one = lambda t: _step(t, art, ss, rows, table)["f"]
    assert np.allclose(one("less space"), -one("space"))  # negation: exact
    assert np.allclose(one("no space"), -one("space"))
    assert np.allclose(one("space and comedy"), one("space") + one("comedy"))  # clauses add: exact
    assert np.allclose(one("space but less romance"), one("space") - one("romance"))
    assert np.allclose(one("space") + one("less space"), 0.0)


def test_kernel_bridge_negation_is_exact_but_clause_composition_is_not_a_single_clause():
    ss, art, rows = _setup()
    table = _table(art)
    cfg = {"form": "kernel", "dictionary": "dense"}
    one = lambda t: _step(t, art, ss, rows, table, cfg)["f"]
    assert np.allclose(one("less space"), -one("space"))  # the sign is applied after the bridge
    assert np.allclose(one("space and comedy"), one("space") + one("comedy"))  # clauses add after the bridge
    # but the kernel is not linear in the sentence vector: f(q1 + q2) != f(q1) + f(q2)
    q1, q2 = (tb.centre_query(table[w], art.neutral) for w in ("space", "comedy"))
    k = lambda q: tb.bridge_kernel(q, art, ss.items, rows, 5.0)
    assert not np.allclose(k(_unit(q1 + q2)), k(q1) + k(q2))
    lin = lambda q: tb.bridge_linear(q, art)
    assert np.allclose(lin(q1 + q2), lin(q1) + lin(q2))  # the linear bridge is


def test_the_artifact_form_must_exist():
    ss, art, rows = _setup(kernel=False)
    with pytest.raises(ValueError, match="no kernel bridge"):
        _step("space", art, ss, rows, _table(art), {"form": "kernel"})
    ss, art, rows = _setup(linear=False)
    with pytest.raises(ValueError, match="no linear bridge"):
        _step("space", art, ss, rows, _table(art))
    with pytest.raises(ValueError, match="atoms are 'unit'"):
        _step("space", art, ss, rows, _table(art), {"form": "kernel", "dictionary": "concept"})


# -- OMP ----------------------------------------------------------------------------------------


def test_omp_recovers_a_planted_three_sparse_combination_exactly():
    rng = np.random.default_rng(0)
    atoms = _unit(rng.normal(size=(40, 32)))
    coefs = {5: 1.5, 17: -2.0, 31: 0.7}
    f = sum(c * atoms[j] for j, c in coefs.items())
    out = tb.omp(atoms, f, k=3)
    assert sorted(out["support"]) == [5, 17, 31]
    assert np.allclose({j: c for j, c in zip(out["support"], out["coef"])}[17], -2.0)
    for j, c in zip(out["support"], out["coef"]):
        assert c == pytest.approx(coefs[j], abs=1e-9)
    assert np.linalg.norm(out["residual"]) < 1e-9
    assert tb.omp(atoms, f, k=10)["support"] == out["support"]  # stops when the residual is 0


def test_omp_residual_is_non_increasing_and_orthogonal_to_the_support():
    rng = np.random.default_rng(1)
    atoms = _unit(rng.normal(size=(25, 12)))
    f = rng.normal(size=12)
    out = tb.omp(atoms, f, k=6)
    norms = out["residual_norms"]
    assert len(norms) == 7 and all(b <= a + 1e-12 for a, b in zip(norms, norms[1:])) and norms[-1] < norms[0]
    assert len(set(out["support"])) == 6
    assert np.allclose(atoms[out["support"]] @ out["residual"], 0.0, atol=1e-10)
    # the least-squares refit: the coefficients are the best on the support
    best, *_ = np.linalg.lstsq(atoms[out["support"]].T, f, rcond=None)
    assert np.allclose(out["coef"], best)
    assert tb.omp(atoms, np.zeros(12), 3)["support"] == []


def test_omp_picks_by_absolute_correlation():
    atoms = np.eye(4)
    f = np.array([0.1, -3.0, 2.0, 0.0])
    assert tb.omp(atoms, f, 2)["support"] == [1, 2]


# -- step, UI, config, logging -------------------------------------------------------------------


def test_step_has_the_requested_norm_and_the_code_direction():
    ss, art, rows = _setup()
    table = _table(art)
    out = _step("more space", art, ss, rows, table, step_norm=2.5)
    D = sum(c["coef_raw"] * art.atoms[int(c["atom_id"][1:])] for c in out["code"])  # the OMP code of f
    unit_step = sum(c["coef"] * art.atoms[int(c["atom_id"][1:])] for c in out["code"])  # the displayed weights
    assert np.linalg.norm(out["step"]) == pytest.approx(2.5)  # one clause = one full slider step
    assert np.allclose(out["step"], 2.5 * D / np.linalg.norm(D))
    assert np.allclose(out["step"], 2.5 * unit_step)  # the bars are the atoms' shares of the applied step
    assert len(out["code"]) == CFG["k"]
    res = np.linalg.norm(out["f"] - D) / np.linalg.norm(out["f"])
    assert out["residual"] == pytest.approx(res) and 0 < out["residual"] < 1
    dense = _step("more space", art, ss, rows, table, {"dictionary": "dense"}, step_norm=2.5)
    assert np.allclose(dense["step"], 2.5 * out["f"] / np.linalg.norm(out["f"])) and dense["code"] == []
    empty = _step("", art, ss, rows, table, step_norm=2.5)
    assert np.allclose(empty["step"], 0.0) and empty["step_norm"] == 0.0 and empty["residual"] == 0.0
    # two clauses: each is coded on its own and moves one step with its sign; the steps add
    two = _step("space but less romance", art, ss, rows, table, step_norm=2.5)
    a = _step("space", art, ss, rows, table, step_norm=2.5)["step"]
    b = _step("romance", art, ss, rows, table, step_norm=2.5)["step"]
    assert np.allclose(two["step"], a - b) and len(two["clauses"]) == 2


def test_top_shown_is_by_absolute_coefficient():
    code = [{"atom_id": "a", "coef": 0.1}, {"atom_id": "b", "coef": -2.0}, {"atom_id": "c", "coef": 1.0}]
    assert [c["coef"] for c in tb.top_shown(code, 2)] == [-2.0, 1.0]


def test_top_shown_adds_an_atom_coded_by_two_clauses():
    code = [{"atom_id": "a", "coef": 1.0}, {"atom_id": "b", "coef": 0.5}, {"atom_id": "a", "coef": -0.25}]
    got = tb.top_shown(code, 5)
    assert [(c["atom_id"], c["coef"]) for c in got] == [("a", 0.75), ("b", 0.5)]


def test_clauses_are_coded_each_on_their_own_and_the_code_is_clause_signed():
    ss, art, rows = _setup()
    table = _table(art)
    out = _step("more space but less romance", art, ss, rows, table, {"form": "kernel", "beta": 1.0})
    assert [c["sign"] for c in out["clauses"]] == [1, -1]
    assert out["code"] == out["clauses"][0]["code"] + out["clauses"][1]["code"]
    solo = _step("romance", art, ss, rows, table, {"form": "kernel", "beta": 1.0})["clauses"][0]["code"]
    assert [(c["atom_id"], -c["coef"]) for c in out["clauses"][1]["code"]] == [(c["atom_id"], c["coef"]) for c in solo]
    assert out["beta"] == 1.0 and out["k"] == CFG["k"] and out["nonneg"] is False


def test_the_frozen_defaults_are_the_freeze():
    from server.plugins.steering.constants import DEFAULT_TEXT_BRIDGE as d

    assert (d["form"], d["dictionary"], d["k"], d["nonneg"], d["top_n"]) == ("kernel", "decoder", 20, False, 5)
    assert d["beta"] is None and d["step_norm"] is None  # both come from the artifact
    art = Path(lr.__file__).resolve().parents[1] / "data" / "text_bridge_Qwen3-Embedding-0.6B.npz"
    if art.exists():
        a = tb.TextBridgeArtifact.load(str(art))
        assert (a.beta, a.k, a.nonneg, a.atom_kind, a.query_prompt) == (1.0, 20, False, "decoder", False)
        assert a.step_norm == pytest.approx(0.264525)


def test_artifact_save_load_round_trip(tmp_path):
    art = _artifact()
    path = str(tmp_path / "text_bridge_fake-encoder.npz")
    art.save(path)
    got = tb.TextBridgeArtifact.load(path)
    for name in ("neutral", "W", "popularity", "movie_ids"):
        assert np.allclose(getattr(got, name), getattr(art, name))
    assert np.allclose(got.x, art.x) and np.allclose(got.atoms, art.atoms)
    assert list(got.atom_ids) == list(art.atom_ids) and list(got.atom_labels) == list(art.atom_labels)
    assert got.atom_kind == "unit" and got.encoder == "fake-encoder" and got.meta == "toy" and got.forms() == ["linear", "kernel"]
    only = _artifact(kernel=False, popularity=False)
    only.save(path)
    again = tb.TextBridgeArtifact.load(path)
    assert again.x is None and again.popularity is None and again.forms() == ["linear"]
    assert tb.artifact_path("d", "org/Qwen3-Embedding-0.6B").endswith("text_bridge_Qwen3-Embedding-0.6B.npz")
    with pytest.raises(ValueError):
        _artifact(linear=False, kernel=False).save(path)


def test_artifact_checks_encoder_dimension_and_catalogue():
    art = _artifact()
    with pytest.raises(ValueError, match="built with fake-encoder"):
        tb.check_artifact(art, "other", ITEM_IDS, D_ITEM)
    with pytest.raises(ValueError, match="dimension"):
        tb.check_artifact(art, "fake-encoder", ITEM_IDS, D_ITEM + 1)
    art.movie_ids = np.arange(len(art.x)) + 5
    with pytest.raises(ValueError, match="no movie"):
        tb.check_artifact(art, "fake-encoder", ITEM_IDS, D_ITEM)


def test_default_step_norm_is_one_full_slider_step():
    ss = _steering()
    assert tb.default_step_norm(ss.centroids, 2.15) == pytest.approx(2.15 * np.median(np.linalg.norm(ss.centroids, axis=1)))


def _flask_stub(monkeypatch):
    """study_config imports flask.session; the config maths needs none of it."""
    try:
        import flask  # noqa: F401
    except ImportError:
        stub = types.ModuleType("flask")
        stub.session = {}
        monkeypatch.setitem(sys.modules, "flask", stub)
        sys.modules.pop("server.plugins.steering.study_config", None)


def test_config_validation(monkeypatch):
    _flask_stub(monkeypatch)
    from server.plugins.steering.constants import DEFAULT_TEXT_BRIDGE
    from server.plugins.steering.study_config import normalize_study_config, normalize_text_bridge

    assert normalize_text_bridge(None) == {**DEFAULT_TEXT_BRIDGE, "stoplist": tuple(DEFAULT_TEXT_BRIDGE["stoplist"])}
    got = normalize_text_bridge({"form": " Kernel ", "beta": "7", "nonneg": True, "k": "4", "dictionary": "Decoder", "step_norm": "0.5",
                                 "top_n": 3, "stoplist": "The, Movies please", "unknown": 1})
    assert got["form"] == "kernel" and got["beta"] == 7.0 and got["nonneg"] is True and got["k"] == 4 and got["dictionary"] == "decoder"
    assert got["step_norm"] == 0.5 and got["top_n"] == 3 and got["stoplist"] == ("the", "movies", "please") and "unknown" not in got
    bad = normalize_text_bridge({"form": "x", "beta": -1, "nonneg": "yes", "k": 0, "dictionary": "y", "step_norm": 0, "top_n": "a"})
    d = DEFAULT_TEXT_BRIDGE
    assert (bad["form"], bad["beta"], bad["nonneg"], bad["k"], bad["dictionary"], bad["step_norm"], bad["top_n"]) == (
        d["form"], d["beta"], d["nonneg"], d["k"], d["dictionary"], d["step_norm"], d["top_n"])
    assert normalize_text_bridge({"step_norm": None})["step_norm"] is None
    conf = normalize_study_config(
        {"text_evidence": "text-bridge", "text_bridge": {"k": 8, "form": "kernel"},
         "models": [{"id": "a", "text_bridge": {"k": 2}}, {"id": "b", "text_evidence": "t1"}]}
    )
    assert conf["text_evidence"] == "text-bridge"
    a, b = conf["models"]
    assert a["text_bridge"]["k"] == 2 and a["text_bridge"]["form"] == "kernel" and b["text_bridge"]["k"] == 8
    # the study keeps its current text method unless it asks for the bridge
    assert normalize_study_config({})["text_evidence"] != "text-bridge"


# -- runtime, grounded text, logging ------------------------------------------------------------


def _runtime(ss, art, rows, table):
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.steering = ss
    runtime.text_encoder = "fake-encoder"
    runtime.item_ids = ITEM_IDS
    runtime.cluster_map = ss.cluster_map
    runtime.slider_scale = 2.0
    runtime._text_bridge = (art, rows)
    runtime._embed_fn = lambda texts, prefix: np.stack([table[t] for t in texts])
    runtime.labels = {}
    runtime.descriptions = {}
    return runtime


def test_runtime_default_step_norm_and_rank_applies_the_step(monkeypatch):
    ss, art, rows = _setup()
    table = _table(art)
    runtime = _runtime(ss, art, rows, table)
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    beta = 2.15
    out = runtime.text_bridge("more space", CFG, beta)
    assert out["step_norm"] == pytest.approx(tb.default_step_norm(ss.centroids, beta))
    assert np.linalg.norm(out["step"]) == pytest.approx(out["step_norm"]) and len(out["shown"]) == CFG["top_n"]
    assert runtime.text_bridge("more space", {**CFG, "step_norm": 0.7}, beta)["step_norm"] == pytest.approx(0.7)
    # the controller hands rank() step / beta; rank adds beta * that: h' = h + step (exactly)
    rng = np.random.default_rng(5)
    runtime.item_ids = list(range(ss.items.shape[0]))
    seed = rng.normal(size=ss.items.shape[1])
    state = ss.user_state(seed)
    got = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=beta, text_vector=out["step"] / beta)
    assert np.allclose(got["scores"], ss.scores(state, ss._edit_from_shift(state, out["step"])))
    assert got["moved_share"] == pytest.approx(out["step_norm"] / np.linalg.norm(state.h))


def test_runtime_refuses_a_missing_artifact(tmp_path):
    ss, art, rows = _setup()
    runtime = _runtime(ss, art, rows, {})
    runtime._text_bridge = None
    runtime.text_map_cache = str(tmp_path / "cache.npz")
    with pytest.raises(FileNotFoundError, match="build_text_bridge_artifact.py"):
        runtime.text_bridge("space", CFG, 2.15)


def _text_grounded(monkeypatch, runtime):
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.sae_recommender", stub)
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)
    mod = importlib.import_module("server.plugins.steering.modalities.text_grounded")
    monkeypatch.setattr(mod, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    return mod


def test_apply_shows_the_code_read_only_and_logs_the_required_fields(monkeypatch):
    ss, art, rows = _setup()
    table = _table(art)
    runtime = _runtime(ss, art, rows, table)
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    mod = _text_grounded(monkeypatch, runtime)
    model = {"text_evidence": "text-bridge", "text_bridge": CFG}
    conf = {"reranking_strategy": "latent-centroid"}
    res = mod.apply_grounded_text("more space but less romance", active_model=model, conf=conf)
    assert res.adjustments == {} and res.features == []  # the sliders are not set
    meta = res.metadata
    assert meta["display_only"] is True and meta["display_adjustments"] == {} and meta["matched"] == 2
    log = meta["text_bridge"]
    assert [(c["query"], c["sign"]) for c in log["clauses"]] == [("space", 1), ("romance", -1)]
    assert len(log["code"]) == CFG["k"] * len(log["clauses"]) and {"atom_id", "label", "coef"} <= set(log["code"][0])
    assert 0 < log["residual"] < 1 and log["step_norm"] > 0 and set(log["latency_ms"]) == {"embed", "bridge", "omp"}
    assert log["form"] == "linear" and log["dictionary"] == "unit" and log["k"] == CFG["k"]
    assert log["beta"] is None and log["nonneg"] is False  # the linear form has no beta
    shown = meta["text_bridge_shown"]
    assert len(shown) == CFG["top_n"] and {"id", "label", "coef", "atoms"} == set(shown[0])
    assert abs(shown[0]["coef"]) >= abs(shown[1]["coef"])
    assert mod.text_centroid_acts_as_vector(conf, model) is True
    # no step operator: the bridge refuses (there is no slider path)
    with pytest.raises(ValueError, match="latent-centroid or latent-encoder"):
        mod.apply_grounded_text("more space", active_model=model, conf={"reranking_strategy": "latent-share"})
    assert mod.apply_grounded_text("please", active_model=model, conf=conf).metadata["matched"] == 0


def test_the_logged_fields_are_registered_with_the_text_event():
    root = Path(lr.__file__).resolve().parents[1] / "service"  # read the source: importing it needs Flask
    assert '"text_bridge"' in (root / "event_types.py").read_text()
    assert 'resolved.metadata.get("text_bridge")' in (root / "audit.py").read_text()


def test_info_and_kind_are_known(tmp_path):
    assert lr.text_evidence_info("text-bridge", data_dir=str(tmp_path), encoder="")["available"] is False
    info = lr.text_evidence_info("text-bridge", data_dir=str(tmp_path), encoder="x/fake-encoder")
    assert info["available"] is False and "build_text_bridge_artifact.py" in info["message"]
    _artifact(encoder="x/fake-encoder").save(str(tmp_path / "text_bridge_fake-encoder.npz"))
    info = lr.text_evidence_info("text-bridge", data_dir=str(tmp_path), encoder="x/fake-encoder")
    assert info["available"] is True and info["forms"] == ["linear", "kernel"] and info["n_atoms"] == N_ATOMS
    assert lr.text_evidence_info("text-bridge", data_dir=str(tmp_path), encoder="other")["available"] is False


def test_the_builder_is_the_one_the_app_names():
    """The builder was rewritten for the freeze (build(B, out), parity(...)): it reads the bench's frozen files and
    writes the .npz the app loads. Its output is checked by test_the_frozen_defaults_are_the_freeze (shipped artifact)."""
    path = Path(__file__).resolve().parents[4] / "bench-taste" / "build_text_bridge_artifact.py"
    if not path.exists():
        pytest.skip("the thesis repo's bench-taste is not next to the app")
    assert path.name == Path(tb.ARTIFACT_BUILDER).name
    src = path.read_text()
    assert "def build(" in src and "def parity(" in src


def test_the_study_config_t_condition_is_the_frozen_text_bridge(monkeypatch):
    """qa/configs/study_s_vs_t.json: T = text-bridge with the frozen knobs (test_study_configs.py needs Flask)."""
    import json

    _flask_stub(monkeypatch)
    from server.plugins.steering.study_config import normalize_study_config

    path = Path(lr.__file__).resolve().parents[4] / "qa" / "configs" / "study_s_vs_t.json"
    conf = normalize_study_config(json.loads(path.read_text(encoding="utf-8")))
    t = [m for m in conf["models"] if m["id"] == "t"][0]
    tbk = t["text_bridge"]
    assert t["text_evidence"] == "text-bridge" and t["enabled_modalities"] == ["text", "reset"]
    assert (tbk["form"], tbk["k"], tbk["nonneg"], tbk["dictionary"], tbk["top_n"]) == ("kernel", 20, False, "decoder", 5)
    assert tbk["beta"] is None and tbk["step_norm"] is None


def test_top_shown_merges_atoms_that_share_a_concept_label():
    code = [{"atom_id": "u1", "label": "A", "coef": 0.4}, {"atom_id": "u2", "label": "A", "coef": 0.3},
            {"atom_id": "u3", "label": "B", "coef": -0.5}, {"atom_id": "u4", "label": "C", "coef": 0.1}]
    shown = tb.top_shown(code, 2)
    assert [(c["label"], round(c["coef"], 6)) for c in shown] == [("A", 0.7), ("B", -0.5)]
    assert shown[0]["atoms"] == ["u1", "u2"]


def test_parse_clauses_drops_apostrophe_fragments_and_normalises_nfd():
    import unicodedata
    # no "t" fragment; the frozen method has no stoplist, so "i" stays (as in the thesis's illustrations)
    assert [(c["query"], c["sign"]) for c in tb.parse_clauses("I don't want violence")] == [("i violence", -1)]
    nfd = unicodedata.normalize("NFD", "méně násilí")
    assert [c["query"] for c in tb.parse_clauses(nfd)] == ["méně násilí"]


# -- the conditional pool (exploratory, OFF in the study; docs/TEXT_BRIDGE.md, app session 2026-11-19) ---------


def _attention(q, art, ss, rows, beta):
    use = [i for i in range(len(rows)) if rows[i] >= 0]
    s = np.array([float(art.x[i].astype(np.float64) @ q) for i in use])
    z = beta * (s - s.mean()) / s.std()
    w = np.exp(z - z.max())
    return w / w.sum(), np.array([ss.items[rows[i]] for i in use])


def test_conditional_pool_matches_the_formula():
    """B's weights are B's attention within A's pool, renormalised; B's vector is the B-within-A mean minus A's mean."""
    ss, art, rows = _setup()
    table = _table(art)
    cfg = {"form": "kernel", "beta": 2.0, "conditional_pool": True}
    out = _step("space without romance", art, ss, rows, table, cfg)
    assert [(c["query"], c["sign"], c["pool"]) for c in out["clauses"]] == [("space", 1, "all"), ("romance", -1, "clause 1")]
    assert out["conditional_pool"] is True
    qa = tb.centre_query(table["space"], art.neutral)
    qb = tb.centre_query(table["romance"], art.neutral)
    wa, E = _attention(qa, art, ss, rows, 2.0)
    wb, _ = _attention(qb, art, ss, rows, 2.0)
    w_ba = wa * wb / (wa * wb).sum()
    p = _unit(art.popularity)
    fa = wa @ E - E.mean(axis=0)
    fa = fa - (fa @ p) * p
    fb = w_ba @ E - wa @ E
    fb = fb - (fb @ p) * p
    assert np.allclose(out["f"], fa - fb)  # the clause signs: + space, - romance-within-space
    # the first clause is the ordinary kernel bridge; the second differs from the unconditional one
    assert np.allclose(tb.bridge_kernel(qa, art, ss.items, rows, 2.0), fa)
    assert not np.allclose(tb.bridge_kernel(qb, art, ss.items, rows, 2.0), fb)


def test_conditional_pool_is_off_by_default_and_changes_nothing_then():
    from server.plugins.steering.constants import DEFAULT_TEXT_BRIDGE

    assert DEFAULT_TEXT_BRIDGE["conditional_pool"] is False
    ss, art, rows = _setup()
    table = _table(art)
    off = _step("space without romance", art, ss, rows, table, {"form": "kernel", "beta": 2.0})
    want = (tb.bridge_kernel(tb.centre_query(table["space"], art.neutral), art, ss.items, rows, 2.0)
            - tb.bridge_kernel(tb.centre_query(table["romance"], art.neutral), art, ss.items, rows, 2.0))
    assert np.allclose(off["f"], want) and off["conditional_pool"] is False
    assert {c["pool"] for c in off["clauses"]} == {"all"}
    # a single clause and the linear form are never conditioned
    one = _step("space", art, ss, rows, table, {"form": "kernel", "beta": 2.0, "conditional_pool": True})
    assert np.allclose(one["f"], want + tb.bridge_kernel(tb.centre_query(table["romance"], art.neutral), art, ss.items, rows, 2.0))
    lin = _step("space without romance", art, ss, rows, table, {"conditional_pool": True})
    assert lin["conditional_pool"] is False


def test_conditional_pool_is_a_config_switch_and_off_in_the_study(monkeypatch):
    import json

    _flask_stub(monkeypatch)
    from server.plugins.steering.study_config import normalize_text_bridge

    assert normalize_text_bridge({"conditional_pool": True})["conditional_pool"] is True
    assert normalize_text_bridge({"conditional_pool": "yes"})["conditional_pool"] is False  # bool only
    assert normalize_text_bridge(None)["conditional_pool"] is False
    path = Path(lr.__file__).resolve().parents[4] / "qa" / "configs" / "study_s_vs_t.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    t = [m for m in raw["models"] if m["id"] == "t"][0]
    assert t["text_bridge"]["conditional_pool"] is False


def test_conditional_pool_is_logged(monkeypatch):
    src = (Path(lr.__file__).resolve().parents[1] / "modalities" / "text_grounded.py").read_text(encoding="utf-8")
    assert '"conditional_pool": bool(out.get("conditional_pool", False))' in src
    assert '"pool": c.get("pool", "all")' in src


# ---- 2026-12-28: a single text is embedded once per server start (rehearsal on the server: a list request with text
# embedded the block's clauses again, about 5 s each) ---------------------------------------------------------------


def _counting_encoder():
    calls = []

    def encode(texts):
        calls.append(list(texts))
        return np.array([[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts], dtype=np.float32)

    return encode, calls


def test_a_single_text_is_embedded_once_and_the_kept_numbers_are_the_first_call():
    encode, calls = _counting_encoder()
    remembered = lr.remember_single_texts(encode)
    first = remembered(["more feel-good comedies"])
    again = remembered(["more feel-good comedies"])
    assert calls == [["more feel-good comedies"]]
    assert again.dtype == first.dtype and again.shape == first.shape == (1, 2) and np.array_equal(again, first)
    # the caller's array is its own: changing it changes neither the kept result nor the first caller's
    again[0, 0] = -1.0
    first[0, 1] = -2.0
    assert np.array_equal(remembered(["more feel-good comedies"]), encode(["more feel-good comedies"]))
    # another text, or the same text with another prefix, is another embedding
    remembered(["query: more feel-good comedies"])
    assert calls[-1] == ["query: more feel-good comedies"]


def test_a_batch_is_neither_kept_nor_served_from_memory():
    encode, calls = _counting_encoder()
    remembered = lr.remember_single_texts(encode)
    remembered(["a"])
    out = remembered(["a", "b"])   # a batch goes to the encoder as it is, also when one of its texts is known
    assert calls == [["a"], ["a", "b"]] and out.shape == (2, 2)
    remembered(["b"])              # and a text seen only inside a batch was not kept
    assert calls[-1] == ["b"] and len(calls) == 3
    assert remembered([]).shape[0] == 0 and calls[-1] == []


def test_the_memory_is_bounded_and_drops_the_text_used_longest_ago():
    encode, calls = _counting_encoder()
    remembered = lr.remember_single_texts(encode, size=2)
    for text in ("a", "b", "a"):                                  # "a" was used last: "b" is the oldest
        remembered([text])
    remembered(["c"])                                            # over the size: "b" leaves
    n = len(calls)
    remembered(["a"])
    remembered(["c"])
    assert len(calls) == n
    remembered(["b"])
    assert len(calls) == n + 1


def test_the_runtime_embeds_through_the_memory():
    """The sentence encoder of the runtime is wrapped once, where it is built (the lock holds the lookup too)."""
    src = Path(lr.__file__).read_text(encoding="utf-8")
    body = src[src.index("    def _embedder(self):"):]
    body = body[: body.index("\n    def ", 10)]
    assert "encode = remember_single_texts(" in body
    assert body.index("with _ENCODER_LOCK:\n                            return _encode(") > body.index("def _embed(")
    assert "_model.encode(" in body and body.count("_model.encode(") == 1
