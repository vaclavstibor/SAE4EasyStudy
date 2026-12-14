"""Tests for the text evidence T0-T2 (docs/equations.md §14): the evidence map,
the runtime's per-kind grounders, the ``text_evidence`` config key, the stats
the create page shows and the create form."""

import importlib.util
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import latent_steering as ls
from tests.plugins.steering.test_latent_steering import _bow, _write_csvs

SOURCES = ["text", "genres", "plot", "tags", "tags_even", "reviews"]
STATS = {
    "n_reviews_corpus": 2624608,
    "n_supporting_movies": 3,
    "n_reviews_used": 25,
    "concepts_with_20": 0,
    "min_supporting": 1,
}


def _write_artifact(path, prototypes, has, supporting, weight, item_ids, cluster_ids,
                    encoder="fake-encoder", query_mean=None):
    d = prototypes.shape[-1]
    np.savez(
        path,
        cluster_ids=np.array(cluster_ids),
        sources=np.array(SOURCES),
        prototypes=prototypes.astype(np.float32),
        has=has,
        query_mean=np.zeros(d, np.float32) if query_mean is None else query_mean,
        supporting=np.asarray(supporting, dtype=np.int64),
        supporting_weight=np.asarray(weight, dtype=np.float32),
        item_ids=np.asarray(item_ids, dtype=np.int64),
        encoder=np.array(encoder),
        stats_json=np.array(json.dumps({**STATS, "encoder": encoder})),
    )
    return str(path)


def _random_artifact(tmp_path, seed=0, n_c=5, d=6, path=None, encoder="fake-encoder"):
    rng = np.random.default_rng(seed)
    prototypes = rng.normal(size=(len(SOURCES), n_c, d))
    has = np.ones((len(SOURCES), n_c), dtype=bool)
    has[SOURCES.index("reviews"), [1, 3]] = False  # two concepts without reviews
    prototypes[~has] = 0.0
    supporting = [[2, 0, -1]] * n_c
    weight = [[0.5, 2.0, 0.0]] * n_c
    return _write_artifact(
        path or tmp_path / "evidence.npz", prototypes, has, supporting, weight, [10, 20, 30],
        [f"c{j}" for j in range(n_c)], encoder=encoder,
        query_mean=rng.normal(size=d).astype(np.float32),
    ), prototypes, has


def _expected(q, prototypes, has, query_mean, sources):
    """eq. tx-score, written out source by source."""
    v = q - query_mean
    v = v / np.linalg.norm(v)
    total = np.zeros(prototypes.shape[1])
    for s in sources:
        a = SOURCES.index(s)
        cos = np.array([
            p @ v / np.linalg.norm(p) if h else 0.0 for p, h in zip(prototypes[a], has[a])
        ])
        z = np.zeros_like(cos)
        z[has[a]] = (cos[has[a]] - cos[has[a]].mean()) / cos[has[a]].std()
        total += z
    return total


@pytest.mark.parametrize("variant", ["t0", "t1", "t2"])
def test_evidence_map_sums_the_standardised_cosines_of_its_sources(tmp_path, variant):
    path, prototypes, has = _random_artifact(tmp_path)
    m = ls.EvidenceConceptMap.load(path, variant)
    assert m.sources == list(ls.EVIDENCE_VARIANTS[variant])
    q = np.random.default_rng(5).normal(size=prototypes.shape[-1])
    query_mean = np.load(path)["query_mean"]
    expected = _expected(q, prototypes, has, query_mean, m.sources)
    np.testing.assert_allclose(m.score(q, 1), expected, atol=1e-5)
    # Independent of the phrase's sign; lift is the same score.
    np.testing.assert_array_equal(m.score(q, -1), m.score(q, 1))
    np.testing.assert_array_equal(m.lift(q), m.score(q, 1))


def test_a_concept_without_a_source_scores_zero_there(tmp_path):
    path, prototypes, has = _random_artifact(tmp_path)
    m = ls.EvidenceConceptMap.load(path, "t2")
    z = m.source_scores(np.random.default_rng(6).normal(size=prototypes.shape[-1]))
    reviews = z[m.sources.index("reviews")]
    assert reviews[1] == 0.0 and reviews[3] == 0.0
    # Standardised over the concepts that have reviews only.
    kept = reviews[[0, 2, 4]]
    assert kept.mean() == pytest.approx(0.0, abs=1e-9) and kept.std() == pytest.approx(1.0)
    for row in z[:-1]:  # the other sources: every concept
        assert row.mean() == pytest.approx(0.0, abs=1e-9) and row.std() == pytest.approx(1.0)


def test_tags_even_replaces_tags_for_the_benchmark(tmp_path):
    path, prototypes, has = _random_artifact(tmp_path)
    assert ls.EvidenceConceptMap.load(path, "t1", tags_even=True).sources == [
        "text", "genres", "plot", "tags_even"
    ]
    assert ls.EvidenceConceptMap.load(path, "t0", tags_even=True).sources == ["text"]
    q = np.random.default_rng(7).normal(size=prototypes.shape[-1])
    even = ls.EvidenceConceptMap.load(path, "t2", tags_even=True)
    expected = _expected(q, prototypes, has, np.load(path)["query_mean"], even.sources)
    np.testing.assert_allclose(even.score(q, 1), expected, atol=1e-5)
    with pytest.raises(ValueError):
        ls.EvidenceConceptMap.load(path, "t3")


def test_evidence_is_the_best_concepts_heaviest_supporting_movies(tmp_path):
    d = 2
    prototypes = np.zeros((len(SOURCES), 2, d))
    prototypes[0] = [[1.0, 0.0], [0.0, 1.0]]
    has = np.zeros((len(SOURCES), 2), dtype=bool)
    has[0] = True
    supporting = [[0, 1, -1, -1], [2, 0, 3, -1]]
    weight = [[1.0, 3.0, 0.0, 0.0], [0.5, 2.5, 1.5, 0.0]]
    path = _write_artifact(tmp_path / "ev.npz", prototypes, has, supporting, weight,
                           [10, 20, 30, 40], ["a", "b"])
    m = ls.EvidenceConceptMap.load(path, "t0")
    assert m.evidence(np.array([0.1, 1.0]), k=3) == [0, 3, 2]  # concept b, by weight
    assert m.evidence(np.array([1.0, 0.1]), k=3) == [1, 0]  # padding is skipped
    # Supporting rows are translated into another catalogue's rows by movie id.
    remapped = ls.EvidenceConceptMap.load(path, "t0", item_ids=[40, 10, 30])
    assert remapped.evidence(np.array([0.1, 1.0]), k=3) == [1, 0, 2]
    assert remapped.evidence(np.array([1.0, 0.1]), k=3) == [1]  # movie 20 is not in it


# -- the runtime: one grounder per kind ------------------------------------------------------

LABELS = {"space": "Space Adventures", "romance": "Romantic Stories", "misc": "Misc"}


def _space_artifact(tmp_path, encoder="fake-encoder", cluster_ids=("space", "romance", "misc")):
    texts = {"space": "space star station", "romance": "love letter heart", "misc": "sci"}
    d = len(_bow("x"))
    prototypes = np.zeros((len(SOURCES), 3, d))
    has = np.zeros((len(SOURCES), 3), dtype=bool)
    text = np.stack([_bow(texts[c]) for c in ("space", "romance", "misc")])
    prototypes[0], has[0] = text - text.mean(0), True
    prototypes[SOURCES.index("tags")] = text - text.mean(0)
    has[SOURCES.index("tags")] = True
    # Artifact rows in another order than the runtime's catalogue (ids 4, 3, 2, 1).
    supporting = [[3, 2], [0, 1], [1, -1]]
    weight = [[2.0, 1.0], [2.0, 1.0], [1.0, 0.0]]
    return _write_artifact(
        tmp_path / "text_map_evidence.npz", prototypes, has, supporting, weight, [4, 3, 2, 1],
        list(cluster_ids), encoder=encoder,
    )


def _runtime(tmp_path, monkeypatch, encoder="fake-encoder", kind="prototype"):
    loads = []

    class FakeEncoder:
        def __init__(self, name, device="cpu"):
            loads.append(name)

        def encode(self, texts, batch_size=64, normalize_embeddings=True):
            return np.stack([_bow(t) for t in texts])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeEncoder)
    )
    monkeypatch.setattr(lr, "_EMBED_FNS", {})  # the encoder cache is shared by the runtimes: start each test empty
    tags, movies = _write_csvs(tmp_path)
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.text_encoder = encoder
    runtime.text_map_kind = kind
    runtime.cluster_map = {"space": [0], "romance": [1], "misc": [2]}
    runtime.labels = LABELS
    runtime.item_ids = [1, 2, 3, 4]
    runtime.item_codes = np.array(
        [[2.0, 0.0, 0.1], [1.5, 0.0, 0.2], [0.0, 2.0, 0.1], [0.0, 1.8, 0.3]]
    )
    runtime.concepts = ls.concept_matrix(runtime.item_codes, runtime.cluster_map)
    runtime.movies_csv, runtime.tags_csv = movies, tags
    runtime.plots_csv = str(tmp_path / "plots.csv")
    runtime.text_map_cache = str(tmp_path / "text_map")
    runtime.index_cache = str(tmp_path / "text_index.npz")
    runtime._index_grounder, runtime._grounders, runtime._embed_fn = None, {}, None
    runtime._titles, runtime._lock = None, threading.Lock()
    return runtime, loads


def test_runtime_keeps_one_grounder_per_kind(tmp_path, monkeypatch):
    _space_artifact(tmp_path)
    runtime, loads = _runtime(tmp_path, monkeypatch)
    t0, t1 = runtime.grounder_for("t0"), runtime.grounder_for("t1")
    assert t0 is not t1 and runtime.grounder_for("T1") is t1
    assert isinstance(t1.text_map, ls.EvidenceConceptMap)
    assert t0.text_map.sources == ["text"]
    assert t1.text_map.sources == list(ls.EVIDENCE_VARIANTS["t1"])
    prototype = runtime.grounder_for("prototype")
    assert isinstance(prototype.text_map, ls.PrototypeConceptMap)
    assert runtime.grounder is prototype  # the default kind: STEERING_TEXT_MAP
    # The kinds share the tag index and the encoder.
    assert t0._rows is t1._rows is prototype._rows
    assert loads == ["fake-encoder"]
    with pytest.raises(ValueError):
        runtime.grounder_for("t9")


def test_runtime_grounds_with_the_requested_kind(tmp_path, monkeypatch):
    _space_artifact(tmp_path)
    runtime, _ = _runtime(tmp_path, monkeypatch)
    phrase = runtime.ground("more space", kind="t1")[0]
    assert phrase["kind"] == "text"
    assert max(phrase["clusters"], key=phrase["clusters"].get) == "space"
    # The heaviest supporting movies of the best concept, as titles.
    titles = [m["title"] for m in phrase["evidence"]]
    assert titles == ["Star Voyage (1999)", "Space Station (2001)"]
    less = runtime.ground("no love stories", kind="t0")[0]["clusters"]
    assert min(less, key=less.get) == "romance"


def test_runtime_names_the_builder_when_the_artifact_is_missing(tmp_path, monkeypatch):
    runtime, _ = _runtime(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="build_evidence_map.py"):
        runtime.grounder_for("t2")


def test_runtime_rejects_an_artifact_of_another_encoder_or_other_concepts(tmp_path, monkeypatch):
    _space_artifact(tmp_path, encoder="other-encoder")
    runtime, _ = _runtime(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="other-encoder"):
        runtime.grounder_for("t1")
    _space_artifact(tmp_path, cluster_ids=("romance", "space", "misc"))
    with pytest.raises(ValueError, match="other concepts"):
        runtime.grounder_for("t1")


def test_runtime_without_an_encoder(tmp_path, monkeypatch):
    runtime, loads = _runtime(tmp_path, monkeypatch, encoder=None)
    assert runtime.grounder_for("fusion") is runtime.grounder_for("words")  # TF-IDF for both
    assert runtime.grounder_for("fusion").text_map is None and loads == []
    with pytest.raises(ValueError, match="STEERING_TEXT_ENCODER"):
        runtime.grounder_for("t0")


# -- the stats the create page shows -----------------------------------------------------------


def _stats_dir(tmp_path):
    prefix = lr.text_map_cache_prefix(str(tmp_path), "TopKSAE-1024", "ml-32m-filtered", "org/enc")
    _random_artifact(tmp_path, path=f"{prefix}_evidence.npz", encoder="org/enc")
    return str(tmp_path)


def test_text_evidence_info_reports_the_artifact_stats(tmp_path):
    data_dir = _stats_dir(tmp_path)
    info = lr.text_evidence_info("t2", data_dir=data_dir, encoder="org/enc")
    assert info["available"] is True and info["kind"] == "t2"
    assert info["sources"] == ["text", "genres", "plot", "tags", "reviews"]
    assert info["n_reviews_used"] == 25 and info["n_reviews_corpus"] == 2624608
    assert info["n_concepts"] == 5
    assert lr.text_evidence_info("t0", data_dir=data_dir, encoder="org/enc")["sources"] == ["text"]


def test_text_evidence_info_when_the_artifact_is_missing_or_unusable(tmp_path):
    info = lr.text_evidence_info("t1", data_dir=str(tmp_path), encoder="org/enc")
    assert info["available"] is False and "build_evidence_map.py" in info["message"]
    data_dir = _stats_dir(tmp_path)
    other = lr.text_evidence_info("t1", data_dir=data_dir, encoder="org/other")
    assert other["available"] is False
    no_encoder = lr.text_evidence_info("t1", data_dir=data_dir, encoder="")
    assert no_encoder["available"] is False and "STEERING_TEXT_ENCODER" in no_encoder["message"]
    fusion = lr.text_evidence_info("fusion", data_dir=data_dir, encoder="org/enc")
    assert fusion == {"kind": "fusion", "encoder": "org/enc", "sources": [], "available": True}
    with pytest.raises(ValueError):
        lr.text_evidence_info("t7", data_dir=data_dir, encoder="org/enc")


def test_text_evidence_info_defaults_to_steering_text_map(tmp_path, monkeypatch):
    monkeypatch.setenv("STEERING_TEXT_MAP", "t0")
    assert lr.text_evidence_info(None, data_dir=str(tmp_path), encoder="")["kind"] == "t0"
    monkeypatch.setenv("STEERING_TEXT_MAP", "bogus")
    assert lr.text_evidence_info("", data_dir=str(tmp_path), encoder="")["kind"] == "fusion"


# -- the config key --------------------------------------------------------------------------


@pytest.fixture()
def study_config(monkeypatch):
    if importlib.util.find_spec("flask") is None:
        # study_config needs only flask.session; a numpy-only environment gets a stand-in.
        monkeypatch.setitem(sys.modules, "flask", types.SimpleNamespace(session={}))
        monkeypatch.delitem(sys.modules, "server.plugins.steering.study_config", raising=False)
    from server.plugins.steering import study_config

    return study_config


def _conf(study=None, approaches=(None, None)):
    conf = {"models": [{"id": f"a{j}"} for j in range(len(approaches))]}
    if study is not None:
        conf["text_evidence"] = study
    for model, kind in zip(conf["models"], approaches):
        if kind is not None:
            model["text_evidence"] = kind
    return conf


def test_text_evidence_approach_beats_study_beats_default(study_config, monkeypatch):
    monkeypatch.delenv("STEERING_TEXT_MAP", raising=False)
    conf = study_config.normalize_study_config(_conf())
    assert conf["text_evidence"] == "fusion"
    assert [m["text_evidence"] for m in conf["models"]] == ["fusion", "fusion"]
    monkeypatch.setenv("STEERING_TEXT_MAP", "prototype")
    conf = study_config.normalize_study_config(_conf())
    assert [m["text_evidence"] for m in conf["models"]] == ["prototype", "prototype"]
    conf = study_config.normalize_study_config(_conf("T1", ("t2", None)))
    assert conf["text_evidence"] == "t1"
    assert [m["text_evidence"] for m in conf["models"]] == ["t2", "t1"]
    # Unknown or empty values fall back one level.
    conf = study_config.normalize_study_config(_conf("bogus", ("", "t9")))
    assert conf["text_evidence"] == "prototype"
    assert [m["text_evidence"] for m in conf["models"]] == ["prototype", "prototype"]
    # Normalising twice changes nothing.
    again = study_config.normalize_study_config(conf)
    assert [m["text_evidence"] for m in again["models"]] == ["prototype", "prototype"]


# -- the create form ---------------------------------------------------------------------------

TEMPLATE = (
    Path(__file__).resolve().parents[3]
    / "server/plugins/steering/templates/sae_steering_create.html"
)


def test_create_form_offers_latent_centroid_and_text_evidence():
    html = TEMPLATE.read_text(encoding="utf-8")
    # the study's step comes first, the direct latent step second; legacy options stay available in their own group
    assert '<option value="latent-feature" selected>' in html
    assert html.index('<option value="latent-centroid">') < html.index('<optgroup label="Legacy')
    assert '<option value="text-bridge" selected>' in html
    assert 'id="text-evidence"' in html
    for kind in ("fusion", "t0", "t1", "t2", "text-centroid"):
        assert f'<option value="{kind}">' in html
    for legacy in ("latent-perturbation", "constrained-subset", "fusion", "t1", "t2"):
        assert html.index(f'<option value="{legacy}">') > html.index('<optgroup label="Legacy')
    assert '<details class="legacy-settings' in html  # the settings of earlier studies and demos: one collapsed block
    # The text method is chosen once and sent with every approach that has text (UI fix 2026-11-28).
    assert "['text-evidence', 'text_evidence', el => el.value]" in html
    assert "model.text_evidence = form.text_evidence;" in html
    assert 'url_for("sae_steering.text_evidence_stats")' in html
