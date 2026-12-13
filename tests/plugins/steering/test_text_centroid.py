"""Tests for design A, ``text_evidence = "text-centroid"`` (docs/equations.md §16): the request's vector
is the weighted mean of the chosen movies' ELSA embeddings minus the catalogue mean, signed and scaled by
the parser, read back onto the concepts; numpy only, synthetic artifact."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import text_centroid as tc
from tests.plugins.steering.test_latent_steering import _steering

N_ITEMS, D_TEXT = 30, 5
ITEM_IDS = list(range(1000, 1000 + N_ITEMS))
ARTIFACT_IDS = [1003, 1004, 1005, 1010, 1011, 1012, 1020, 1021, 7]  # 7 is not in the catalogue
CFG = {"k": 2, "weights": "uniform", "softmax_tau": 0.05, "stoplist": ("movies", "please", "of"),
       "snap_to_sliders": False, "readback_top": 5, "evidence_movies": 3}


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _artifact(seed=1, neutral=None, source="reviews", encoder="fake-encoder"):
    rng = np.random.default_rng(seed)
    v = _unit(rng.normal(size=(len(ARTIFACT_IDS), D_TEXT)))
    neutral = np.zeros(D_TEXT, np.float32) if neutral is None else neutral
    return tc.TextCentroidArtifact(np.array(ARTIFACT_IDS), v.astype(np.float32), neutral, source, encoder)


def _setup(neutral=None):
    ss = _steering()
    art = _artifact(neutral=neutral)
    rows = tc.check_artifact(art, "fake-encoder", ITEM_IDS)
    return ss, art, rows


def _query_for(art, j, offset=0.0):
    """A query embedding whose centred, normalised form is exactly the vector of artifact movie j."""
    return art.vectors[j] + art.neutral + offset


def _formula(ss, art, rows, q, k, weights=None):
    """The thesis formula written out: no helper of the module."""
    qc = (np.asarray(q, np.float64) - art.neutral)
    qc /= np.linalg.norm(qc)
    usable = [j for j in range(len(rows)) if rows[j] >= 0]
    cos = {j: float(art.vectors[j].astype(np.float64) @ qc) for j in usable}
    top = sorted(usable, key=lambda j: (-cos[j], j))[:k]
    w = np.ones(k) / k if weights is None else weights(np.array([cos[j] for j in top]))
    e = ss.items
    return sum(wi * e[rows[j]] for wi, j in zip(w, top)) - e.mean(axis=0), [int(rows[j]) for j in top]


def test_phrase_vector_is_the_weighted_mean_of_the_chosen_items_minus_the_catalogue_mean():
    ss, art, rows = _setup()
    q = _query_for(art, 3, offset=0.0)
    d, cat_rows, w, cos = tc.phrase_vector(q, art, rows, ss.items, CFG)
    expected, expected_rows = _formula(ss, art, rows, q, CFG["k"])
    assert cat_rows.tolist() == expected_rows
    assert cat_rows[0] == rows[3]  # the query is movie 3's own vector: it comes first
    assert np.allclose(d, expected)
    assert np.isclose(w.sum(), 1.0) and np.all(np.diff(cos) <= 1e-12)


def test_the_neutral_embedding_centres_the_query():
    neutral = np.array([0.3, -0.2, 0.5, 0.1, -0.4], np.float32)
    ss, art, rows = _setup(neutral=neutral)
    for j in range(len(ARTIFACT_IDS)):  # a query that is movie j's text plus the neutral comes back as j
        assert tc.top_k_movies(_query_for(art, j), art, 3)[0][0] == j


def test_softmax_weights_follow_the_cosines():
    ss, art, rows = _setup()
    q = _query_for(art, 2)
    cfg = {**CFG, "k": 3, "weights": "softmax", "softmax_tau": 0.1}
    d, cat_rows, w, cos = tc.phrase_vector(q, art, rows, ss.items, cfg)
    expected, _ = _formula(ss, art, rows, q, 3, weights=lambda c: np.exp(c / 0.1) / np.exp(c / 0.1).sum())
    assert np.allclose(d, expected) and w[0] > w[1] > w[2]


def test_movies_outside_the_catalogue_are_never_chosen():
    ss, art, rows = _setup()
    assert rows[-1] == -1
    d, cat_rows, _, _ = tc.phrase_vector(_query_for(art, len(ARTIFACT_IDS) - 1), art, rows, ss.items, {**CFG, "k": 50})
    assert (cat_rows >= 0).all() and len(cat_rows) == len(ARTIFACT_IDS) - 1


def test_parse_phrases_sign_intensity_and_stoplist():
    got = tc.parse_phrases("more space please but no romance at all, a bit of comedy", CFG["stoplist"])
    by_query = {p["query"]: p for p in got}
    assert by_query["space"]["sign"] == +1 and by_query["space"]["intensity"] == 1.0
    assert by_query["romance"]["sign"] == -1 and by_query["romance"]["negated"] is True
    assert by_query["comedy"]["sign"] == +1 and by_query["comedy"]["intensity"] == 0.5
    assert tc.parse_phrases("less romance and violence", ())[1]["sign"] == -1
    assert [p["query"] for p in tc.parse_phrases("very much space movies", CFG["stoplist"])] == ["space"]
    assert tc.parse_phrases("more", ()) == [] and tc.parse_phrases("", ()) == []


def test_request_vector_signs_and_scales_each_phrase():
    ss, art, rows = _setup()
    table = {"space": _query_for(art, 0), "romance": _query_for(art, 4), "comedy": _query_for(art, 6)}
    embed = lambda q: table[q]

    def vec(text):
        return tc.request_vector(text, embed, art, rows, ss.items, CFG)

    one = vec("space")
    d_space, _, _, _ = tc.phrase_vector(table["space"], art, rows, ss.items, CFG)
    assert np.allclose(one["vector"], d_space)
    assert np.allclose(vec("less space")["vector"], -d_space)  # sign from the cue word
    assert np.allclose(vec("a bit of space")["vector"], 0.5 * d_space)  # intensity
    assert np.allclose(vec("very space")["vector"], d_space)  # strengthening words are ignored (<= 1)
    assert tc.parse_phrases("really much more space", ())[0]["intensity"] == 1.0
    assert np.allclose(vec("no space at all")["vector"], -d_space)  # negation: a full step away
    both = vec("space but less romance")
    d_rom = tc.phrase_vector(table["romance"], art, rows, ss.items, CFG)[0]
    assert np.allclose(both["vector"], d_space - d_rom)  # clauses add
    assert [p["coef"] for p in both["phrases"]] == [1.0, -1.0]
    assert np.allclose(vec("")["vector"], 0.0) and vec("please")["phrases"] == []


def test_evidence_lists_the_chosen_movies_in_rank_order():
    ss, art, rows = _setup()
    out = tc.request_vector("space", lambda q: _query_for(art, 5), art, rows, ss.items, CFG)
    ev = out["phrases"][0]["rows"]
    assert ev[0] == int(rows[5]) and len(ev) == CFG["k"]
    assert out["phrases"][0]["weights"].sum() == pytest.approx(1.0)


def test_read_back_is_the_least_squares_coefficient_on_the_concept_centroids():
    ss = _steering()
    # a vector that is exactly 0.5 of concept c1's centroid: read-back finds c1 = 0.5 and nothing else big
    j = ss.centroid_ids.index("c1")
    d = 0.5 * ss.centroids[j]
    rb = tc.read_back(d, ss.centroids, ss.centroid_ids, top=3)
    assert rb["values"]["c1"] == pytest.approx(0.5)
    assert all(abs(x) <= 1.0 and round(x / 0.05) * 0.05 == pytest.approx(x) for x in rb["values"].values())
    assert len(rb["values"]) <= 3
    assert 0.0 <= abs(rb["fidelity"]) <= 1.0
    assert tc.read_back(np.zeros_like(d), ss.centroids, ss.centroid_ids)["values"] == {}


def test_read_back_clips_to_the_slider_range():
    ss = _steering()
    rb = tc.read_back(10.0 * ss.centroids[0], ss.centroids, ss.centroid_ids, top=1)
    assert rb["values"][ss.centroid_ids[0]] == 1.0


def test_artifact_checks_encoder_and_catalogue(tmp_path):
    art = _artifact()
    path = str(tmp_path / "tc.npz")
    art.save(path)
    back = tc.TextCentroidArtifact.load(path)
    assert back.source == "reviews" and back.encoder == "fake-encoder"
    assert np.array_equal(back.movie_ids, art.movie_ids) and np.allclose(back.vectors, art.vectors)
    with pytest.raises(ValueError, match="built with fake-encoder"):
        tc.check_artifact(back, "other-encoder", ITEM_IDS)
    with pytest.raises(ValueError, match="no movie"):
        tc.check_artifact(back, "fake-encoder", [1, 2, 3])
    assert tc.artifact_path("d", "BAAI/bge-small-en-v1.5").endswith("text_centroid_bge-small-en-v1.5.npz")


# -- the runtime: step, snap, config ----------------------------------------------------------


def _runtime(tmp_path, ss, art, text_table):
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.steering = ss
    runtime.text_encoder = "fake-encoder"
    runtime.item_ids = ITEM_IDS
    runtime.index_of = {m: i for i, m in enumerate(ITEM_IDS)}
    runtime.cluster_map = ss.cluster_map
    runtime.slider_scale = 2.0
    runtime._titles = {m: f"Movie {m}" for m in ITEM_IDS}
    runtime._text_centroid = (art, tc.check_artifact(art, "fake-encoder", ITEM_IDS))
    runtime._embed_fn = lambda texts, prefix: np.stack([text_table[t] for t in texts])
    return runtime


def test_runtime_vector_evidence_and_read_back(tmp_path, monkeypatch):
    ss, art, rows = _setup()
    runtime = _runtime(tmp_path, ss, art, {"space": _query_for(art, 0), "romance": _query_for(art, 4)})
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    out = runtime.text_centroid("space but less romance", CFG)
    direct = tc.request_vector("space but less romance", lambda q: {"space": _query_for(art, 0), "romance": _query_for(art, 4)}[q],
                               art, rows, ss.items, CFG)
    assert np.allclose(out["vector"], direct["vector"])
    ev = out["phrases"][0]["evidence"]
    assert ev[0] == {"movie_id": ITEM_IDS[rows[0]], "title": f"Movie {ITEM_IDS[rows[0]]}"} and len(ev) == CFG["k"]
    assert out["source"] == "reviews" and set(out["read_back"]) <= set(ss.centroid_ids)


def test_runtime_refuses_an_artifact_of_the_other_source(tmp_path):
    ss, art, rows = _setup()
    runtime = _runtime(tmp_path, ss, art, {})
    with pytest.raises(ValueError, match="holds 'reviews'"):
        runtime.text_centroid("space", {**CFG, "source": "doc"})


def test_rank_adds_beta_times_the_vector_to_the_centroid_step():
    ss = _steering()
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.steering, runtime.slider_scale = ss, 2.0
    runtime.item_ids = list(range(ss.items.shape[0]))
    rng = np.random.default_rng(5)
    seed = rng.normal(size=ss.items.shape[1])
    vec = rng.normal(size=ss.items.shape[1])
    beta = 2.15
    state = ss.user_state(seed)
    got = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=beta, text_vector=vec)
    # exact: the step is decoded as one edit, so the scores rank by <e_i, h + beta * vec>
    want = ss.scores(state, ss._edit_from_shift(state, beta * vec))
    assert np.allclose(got["scores"], want)
    assert got["moved_share"] == pytest.approx(np.linalg.norm(beta * vec) / np.linalg.norm(state.h))
    # with a slider the two steps add
    value = {"c1": 0.4}
    neuron_adj = {int(n): 0.4 * 2.0 for n in ss.cluster_map["c1"]}
    both = runtime.rank(seed, neuron_adj, 0.2, operator="latent-centroid", beta=beta, text_vector=vec)
    shift = ss.centroid_shift(value, beta) + beta * vec
    assert np.allclose(both["scores"], ss.scores(state, ss._edit_from_shift(state, shift)))
    # no text vector: unchanged; a non-step operator ignores it
    plain = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=beta)
    assert np.allclose(plain["scores"], plain["base_scores"])
    share = runtime.rank(seed, {}, 0.2, operator="latent-share", text_vector=vec)
    assert np.allclose(share["scores"], share["base_scores"])


def _text_grounded(monkeypatch, runtime):
    """text_grounded imports the torch recommender: stub it, and the runtime lookup."""
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.sae_recommender", stub)
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)
    mod = importlib.import_module("server.plugins.steering.modalities.text_grounded")
    monkeypatch.setattr(mod, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    return mod


def _grounded_runtime(tmp_path, monkeypatch):
    ss, art, rows = _setup()
    table = {"space": _query_for(art, 0), "romance": _query_for(art, 4)}
    runtime = _runtime(tmp_path, ss, art, table)
    runtime.labels = {c: f"Concept {c}" for c in ss.centroid_ids}
    runtime.descriptions = {}
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    return runtime, ss


def test_apply_shows_the_read_back_read_only_and_the_vector_acts(tmp_path, monkeypatch):
    runtime, ss = _grounded_runtime(tmp_path, monkeypatch)
    mod = _text_grounded(monkeypatch, runtime)
    model = {"text_evidence": "text-centroid", "text_centroid": CFG}
    conf = {"reranking_strategy": "latent-centroid"}
    res = mod.apply_grounded_text("more space", active_model=model, conf=conf)
    assert res.adjustments == {}  # the sliders do not act: the vector does
    assert res.metadata["display_only"] is True and res.metadata["matched"] == 1
    assert res.metadata["display_adjustments"] and {f["id"] for f in res.features} == set(res.metadata["display_adjustments"])
    seg = res.metadata["segments"][0]
    assert seg["kind"] == "text-centroid" and len(seg["evidence"]) == CFG["k"]
    log = res.metadata["text_centroid"]
    assert log["snap_to_sliders"] is False and len(log["phrases"][0]["evidence_movie_ids"]) == CFG["k"]
    assert mod.text_centroid_acts_as_vector(conf, model) is True


def test_snap_to_sliders_applies_the_read_back_through_the_centroid_step(tmp_path, monkeypatch):
    runtime, ss = _grounded_runtime(tmp_path, monkeypatch)
    mod = _text_grounded(monkeypatch, runtime)
    model = {"text_evidence": "text-centroid", "text_centroid": {**CFG, "snap_to_sliders": True}}
    conf = {"reranking_strategy": "latent-centroid"}
    res = mod.apply_grounded_text("more space", active_model=model, conf=conf)
    shown = res.metadata["display_adjustments"]
    assert res.adjustments == shown and shown  # the read-back values ARE the adjustments
    assert res.metadata["display_only"] is False and mod.text_centroid_acts_as_vector(conf, model) is False
    # they act through the normal centroid step: delta_h = beta * sum v_c delta_c
    beta = 2.15
    want = beta * sum(v * ss.centroids[ss.centroid_ids.index(c)] for c, v in shown.items())
    assert np.allclose(ss.centroid_shift(shown, beta), want)
    # a strategy without a vector step also snaps
    other = {"reranking_strategy": "latent-share"}
    assert mod.text_centroid_acts_as_vector(other, {"text_evidence": "text-centroid", "text_centroid": CFG}) is False
    assert mod.apply_grounded_text("more space", active_model=model, conf=other).adjustments == shown
    # and other kinds are not design A
    assert mod.text_centroid_acts_as_vector(conf, {"text_evidence": "t0"}) is False


def test_text_centroid_info_and_kind_are_known(tmp_path):
    assert lr.text_evidence_info("text-centroid", data_dir=str(tmp_path), encoder="")["available"] is False
    info = lr.text_evidence_info("text-centroid", data_dir=str(tmp_path), encoder="x/fake-encoder")
    assert info["available"] is False and "build_text_centroid_artifact.py" in info["message"]
    _artifact(encoder="x/fake-encoder").save(str(tmp_path / "text_centroid_fake-encoder.npz"))
    info = lr.text_evidence_info("text-centroid", data_dir=str(tmp_path), encoder="x/fake-encoder")
    assert info["available"] is True and info["n_movies"] == len(ARTIFACT_IDS) and info["source"] == "reviews"
    assert lr.text_evidence_info("text-centroid", data_dir=str(tmp_path), encoder="other")["available"] is False


def test_config_normalisation():
    from server.plugins.steering.constants import DEFAULT_TEXT_CENTROID
    from server.plugins.steering.study_config import normalize_study_config, normalize_text_centroid

    assert normalize_text_centroid(None) == {**DEFAULT_TEXT_CENTROID, "stoplist": tuple(DEFAULT_TEXT_CENTROID["stoplist"])}
    got = normalize_text_centroid(
        {"k": "10", "source": " DOC ", "weights": "Softmax", "softmax_tau": 0.2, "snap_to_sliders": "true",
         "stoplist": "The, Movies please", "readback_top": 3, "evidence_movies": 4, "unknown": 1}
    )
    assert got["k"] == 10 and got["source"] == "doc" and got["weights"] == "softmax" and got["softmax_tau"] == 0.2
    assert got["snap_to_sliders"] is True and got["stoplist"] == ("the", "movies", "please")
    assert got["readback_top"] == 3 and got["evidence_movies"] == 4 and "unknown" not in got
    bad = normalize_text_centroid({"k": 0, "source": "plots", "weights": "x", "softmax_tau": -1, "readback_top": "a"})
    assert bad["k"] == DEFAULT_TEXT_CENTROID["k"] and bad["source"] == "reviews" and bad["weights"] == "uniform"
    assert bad["softmax_tau"] == DEFAULT_TEXT_CENTROID["softmax_tau"] and bad["readback_top"] == 5
    # study level, approach level over it; the kind itself is accepted
    conf = normalize_study_config(
        {"text_evidence": "text-centroid", "text_centroid": {"k": 30, "source": "doc"},
         "models": [{"id": "a", "text_centroid": {"k": 7}}, {"id": "b", "text_evidence": "t1"}]}
    )
    assert conf["text_evidence"] == "text-centroid"
    a, b = conf["models"]
    assert a["text_evidence"] == "text-centroid" and a["text_centroid"]["k"] == 7 and a["text_centroid"]["source"] == "doc"
    assert b["text_evidence"] == "t1" and b["text_centroid"]["k"] == 30
    assert normalize_study_config({"text_evidence": "bogus"})["text_evidence"] != "bogus"


# -- the builder ------------------------------------------------------------------------------


def _builder():
    path = Path(__file__).resolve().parents[4] / "bench-taste" / "build_text_centroid_artifact.py"
    if not path.exists():
        pytest.skip("the thesis repo's bench-taste is not next to the app")
    spec = importlib.util.spec_from_file_location("build_text_centroid_artifact", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_builder_makes_centred_unit_vectors_from_reviews_and_docs():
    b = _builder()
    rng = np.random.default_rng(3)
    emb = {
        "movie_ids": np.array([11, 12, 13, 14]),
        "reviews": rng.normal(size=(4, 6)).astype(np.float16),
        "has_reviews": np.array([True, False, True, True]),
        "concept_label": rng.normal(size=(3, 6)).astype(np.float32),
        "model": np.array("org/enc"),
    }
    ids, vec, neutral, encoder = b.build("reviews", emb)
    assert ids.tolist() == [11, 13, 14] and encoder == "org/enc"  # movies without reviews are dropped
    assert np.allclose(np.linalg.norm(vec, axis=1), 1.0, atol=1e-5)
    raw = emb["reviews"][emb["has_reviews"]].astype(np.float64)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    centred = raw - raw.mean(axis=0)
    assert np.allclose(vec, centred / np.linalg.norm(centred, axis=1, keepdims=True), atol=1e-5)
    assert np.allclose(neutral, emb["concept_label"].mean(axis=0), atol=1e-6)
    doc = {"ids": np.array([5, 6, 7]), "doc_full": rng.normal(size=(3, 6)), "labels": rng.normal(size=(2, 6))}
    ids, vec, neutral, encoder = b.build("doc", doc, "org/enc")
    assert ids.tolist() == [5, 6, 7] and vec.shape == (3, 6) and encoder == "org/enc"
    with pytest.raises(SystemExit):
        b.build("doc", doc)


def test_the_builder_output_loads_in_the_app(tmp_path):
    b = _builder()
    rng = np.random.default_rng(4)
    emb = {"ids": np.array(ITEM_IDS[:6]), "doc_full": rng.normal(size=(6, 4)), "labels": rng.normal(size=(2, 4))}
    ids, vec, neutral, encoder = b.build("doc", emb, "fake-encoder")
    path = str(tmp_path / "text_centroid_fake-encoder.npz")
    np.savez(path, movie_ids=ids, vectors=vec, neutral=neutral, source=np.array("doc"), encoder=np.array(encoder))
    art = tc.TextCentroidArtifact.load(path)
    assert art.source == "doc" and (tc.check_artifact(art, "fake-encoder", ITEM_IDS) >= 0).all()
