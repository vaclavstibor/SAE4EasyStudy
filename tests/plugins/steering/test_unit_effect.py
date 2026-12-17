"""The unit-effect record (``debug.unit_effect``, 2026-12-09): what a steering step did to the participant's SAE
reading, built where the three interfaces meet (``LatentRuntime.rank``). numpy only, random weights.

What these tests guard first: nothing a participant sees changes (scores bit-identical with and without the record),
the record never travels to the browser, and a failure in the record never breaks a list."""

import base64
import json
import os
import sys
import threading
import time
import types

import numpy as np
import pytest

from server.plugins.steering.recommendation import artifact_identity as ai
from server.plugins.steering.recommendation import latent_runtime as lr
from server.plugins.steering.recommendation import unit_effect as ue
from server.plugins.steering.results.unit_line import NOT_RECORDED, unit_line
from tests.plugins.steering.test_latent_steering import _steering

LABELS = {"c0": "Zero", "c1": "One", **{f"c{j}": f"Concept {j}" for j in range(2, 9)}}
BETA = 2.15


def _runtime(ss=None):
    runtime = lr.LatentRuntime.__new__(lr.LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = ss or _steering()
    runtime.labels = dict(LABELS)
    return runtime


def _seed(ss, rng=5):
    return np.random.default_rng(rng).normal(size=ss.items.shape[1]).astype(np.float32)


def _decode(text):
    return np.frombuffer(base64.b64decode(text), dtype="<f4").astype(np.float64)


def _units(rows):
    return {int(u): float(v) for u, v in rows}


# every way a list can be steered: nothing, sliders (cumulative values 2.4 = 1.2 x 2 act clipped at 1), a text step, a
# click step (both arrive as text_vector = step / beta), and sliders plus a step
def _cases(ss):
    step = np.random.default_rng(11).normal(size=ss.items.shape[1]) * 0.3
    return {
        "none": ({}, None),
        "slider": ({"2": 1.2, "3": 1.2, "4": 1.2, "7": -2.0}, None),
        "clipped": ({"2": 2.4, "3": 2.4, "4": 2.4}, None),
        "text": ({}, step / BETA),
        "click": ({}, 0.5 * step / BETA),
        "slider+text": ({"2": 1.2, "3": 1.2, "4": 1.2}, step / BETA),
    }


def test_scores_are_bit_identical_to_the_formula_the_ranker_always_used():
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    for operator in ("latent-centroid", "latent-encoder", "latent-share", "latent-additive"):
        for name, (adjustments, vector) in _cases(ss).items():
            if vector is not None and operator not in ("latent-centroid", "latent-encoder"):
                continue
            with_record = runtime.rank(seed, adjustments, 0.2, operator=operator, beta=BETA, text_vector=vector)
            assert "error" not in with_record["unit_effect"], (operator, name)
            # rank() with the record is the same as the formula the ranker has always used
            state = ss.user_state(np.asarray(seed, dtype=np.float64))
            values = runtime.cluster_values(adjustments)
            z_new = ss.edit_with_operator(state.z, values, operator, alpha_max=0.2, beta=BETA, state=state) if values else state.z
            if vector is not None:
                base_shift = ss.step_shift(values, operator, BETA, state) if values else np.zeros_like(state.h)
                z_new = ss._edit_from_shift(state, base_shift + BETA * np.asarray(vector, dtype=np.float64))
            assert np.array_equal(with_record["scores"], ss.scores(state, z_new)), (operator, name)
            assert np.array_equal(with_record["base_scores"], ss.scores(state)), (operator, name)


def test_scores_are_identical_with_and_without_the_record(monkeypatch):
    """The same inputs ranked with the record and with the builder removed: every array equal, no tolerance."""
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    for operator in ("latent-centroid", "latent-encoder", "latent-share", "latent-additive"):
        for name, (adjustments, vector) in _cases(ss).items():
            if vector is not None and operator not in ("latent-centroid", "latent-encoder"):
                continue
            kw = dict(operator=operator, beta=BETA, text_vector=vector)
            seed_before = np.array(seed, copy=True)
            with_record = runtime.rank(seed, adjustments, 0.2, **kw)
            assert "error" not in with_record["unit_effect"], (operator, name)
            monkeypatch.setattr(lr, "safe_unit_effect", lambda *a, **k: None)
            without = runtime.rank(seed, adjustments, 0.2, **kw)
            monkeypatch.undo()
            assert without["unit_effect"] is None
            for key in ("scores", "base_scores"):
                assert np.array_equal(with_record[key], without[key]), (operator, name, key)
            assert with_record["cluster_values"] == without["cluster_values"] and with_record["moved_share"] == without["moved_share"]
            assert np.array_equal(seed, seed_before)


def test_a_failing_record_is_an_error_record_and_the_list_is_unchanged(monkeypatch):
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    good = runtime.rank(seed, {"2": 1.2, "3": 1.2}, 0.2, operator="latent-centroid", beta=BETA)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(ue, "unit_effect", boom)
    bad = runtime.rank(seed, {"2": 1.2, "3": 1.2}, 0.2, operator="latent-centroid", beta=BETA)
    assert bad["unit_effect"] == {"error": "RuntimeError: boom"}
    assert np.array_equal(bad["scores"], good["scores"]) and np.array_equal(bad["base_scores"], good["base_scores"])
    assert bad["moved_share"] == good["moved_share"] and bad["cluster_values"] == good["cluster_values"]
    monkeypatch.undo()
    # a runtime built without labels (the older tests build it by hand) still gives a record
    plain = lr.LatentRuntime.__new__(lr.LatentRuntime)
    plain.slider_scale, plain.steering = 2.0, ss
    assert "error" not in plain.rank(seed, {}, 0.2, operator="latent-centroid", beta=BETA)["unit_effect"]


def test_a_record_the_event_log_would_refuse_becomes_an_error_record():
    ss = _steering()
    state = ss.user_state(_seed(ss).astype(np.float64))
    state.h = state.h * np.nan  # NaN does not survive JSON; the event log refuses it
    out = ue.safe_unit_effect(ss, LABELS, state, state.z, operator="latent-centroid", moved_share=0.0)
    assert list(out) == ["error"] and out["error"].startswith("ValueError")


@pytest.mark.parametrize("operator", ["latent-centroid", "latent-encoder", "latent-share", "latent-additive"])
def test_the_record_recomputes_the_scores_and_the_readings(operator):
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    for name, (adjustments, vector) in _cases(ss).items():
        if vector is not None and operator not in ("latent-centroid", "latent-encoder"):
            continue
        ranked = runtime.rank(seed, adjustments, 0.2, operator=operator, beta=BETA, text_vector=vector)
        rec = ranked["unit_effect"]
        h, delta = _decode(rec["h_f32_b64"]), _decode(rec["delta_h_f32_b64"])
        assert rec["operator"] == operator and rec["scores_from"] == "h + delta_h" and rec["version"] == 1
        np.testing.assert_allclose(h, np.asarray(seed, dtype=np.float64), rtol=0, atol=0)  # float32 in, float32 out
        # the scores of the list are items @ (h + delta_h): exactly what the record lets one recompute (float32 storage)
        np.testing.assert_allclose(ss.items @ (h + delta), ranked["scores"], rtol=0, atol=2e-5)
        # the two readings are the SAE's own code of h and of h + delta_h
        z0 = ss.user_state(h).z
        z1 = ss.user_state(h + delta).z
        assert _units(rec["z_before"]) == {int(i): pytest.approx(float(z0[i]), abs=1e-5) for i in np.flatnonzero(z0)}
        assert _units(rec["z_after"]) == {int(i): pytest.approx(float(z1[i]), abs=1e-5) for i in np.flatnonzero(z1)}, (operator, name)
        if name == "none":
            assert rec["z_after"] == rec["z_before"] and rec["step_zero"]
        assert len(rec["z_before"]) <= ss.k and len(rec["z_after"]) <= ss.k
        # the norms; for the step operators the ratio IS moved_share
        assert rec["norms"]["h"] == pytest.approx(np.linalg.norm(h), abs=1e-5)
        assert rec["norms"]["delta_h"] == pytest.approx(np.linalg.norm(delta), abs=1e-5)
        assert rec["norms"]["moved_share"] == pytest.approx(ranked["moved_share"], abs=1e-6)
        if operator in ("latent-centroid", "latent-encoder"):
            assert rec["norms"]["ratio"] == pytest.approx(ranked["moved_share"], abs=1e-5), name
        json.dumps(rec, allow_nan=False)


def test_no_steering_gives_a_zero_step_and_the_same_reading_twice():
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    rec = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=BETA)["unit_effect"]
    assert rec["step_zero"] is True and not np.any(_decode(rec["delta_h_f32_b64"]))
    assert rec["z_before"] == rec["z_after"] and rec["gained"] == [] and rec["lost"] == []
    assert rec["n_became_active"] == rec["n_became_inactive"] == 0
    assert rec["by_concept"] == {"up": [], "down": []} and rec["norms"]["delta_h"] == 0.0 and rec["norms"]["ratio"] == 0.0
    # a text step of zero length (a clause that coded to nothing) is also no step
    zero = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=BETA, text_vector=np.zeros(len(seed)))
    assert zero["unit_effect"]["step_zero"] is True
    # and a reset: after the controller cleared everything the request is the same as no steering
    again = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=BETA)["unit_effect"]
    assert again == rec


def test_the_summaries_are_the_difference_of_the_two_readings():
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    rec = runtime.rank(seed, {"2": 2.0, "3": 2.0, "4": 2.0, "7": -2.0, "9": 1.0}, 0.2, operator="latent-centroid",
                       beta=3.0)["unit_effect"]
    before, after = _units(rec["z_before"]), _units(rec["z_after"])
    diff = {u: after.get(u, 0.0) - before.get(u, 0.0) for u in set(before) | set(after)}
    diff = {u: d for u, d in diff.items() if abs(d) > 1e-9}
    assert diff, "the step must move the reading for this test to mean anything"
    up = sorted((u for u in diff if diff[u] > 0), key=lambda u: -diff[u])[:20]
    down = sorted((u for u in diff if diff[u] < 0), key=lambda u: diff[u])[:20]
    assert [r["unit"] for r in rec["gained"]] == up and [r["unit"] for r in rec["lost"]] == down
    for row in rec["gained"] + rec["lost"]:
        assert row["diff"] == pytest.approx(row["after"] - row["before"], abs=2e-6)
        concept = ss.neuron_to_cluster.get(row["unit"])
        assert row["concept"] == concept and row["label"] == LABELS.get(concept)
    assert rec["n_became_active"] == sum(1 for u in diff if before.get(u, 0.0) == 0 and after.get(u, 0.0) != 0)
    assert rec["n_became_inactive"] == sum(1 for u in diff if before.get(u, 0.0) != 0 and after.get(u, 0.0) == 0)
    # the concepts of the toy map hold every unit that can move (units 0..11), none twice: the per-concept sums add up
    total = sum(diff.values())
    assert sum(r["diff"] for r in rec["by_concept"]["up"] + rec["by_concept"]["down"]) == pytest.approx(total, abs=1e-5)
    for row in rec["by_concept"]["up"]:
        assert row["diff"] > 0 and row["label"] == LABELS[row["concept"]]
    assert [r["diff"] for r in rec["by_concept"]["up"]] == sorted((r["diff"] for r in rec["by_concept"]["up"]), reverse=True)


def test_at_most_20_units_and_10_concepts_and_a_unit_in_no_concept():
    ss = _steering(n_items=60, d=16, d_s=64, k=40)
    ss.neuron_to_cluster = {u: f"k{u // 2}" for u in range(60)}  # 30 concepts; units 60..63 are in none
    runtime = _runtime(ss)
    runtime.labels = {f"k{j}": f"K{j}" for j in range(30)}
    state = ss.user_state(_seed(ss))
    z_new = state.z + np.random.default_rng(1).normal(size=64) * 3
    rec = ue.unit_effect(ss, runtime.labels, state, z_new, operator="latent-centroid", moved_share=0.1)
    assert len(rec["gained"]) <= 20 and len(rec["lost"]) <= 20
    assert len(rec["by_concept"]["up"]) <= 10 and len(rec["by_concept"]["down"]) <= 10
    ss.neuron_to_cluster = {}
    rec = ue.unit_effect(ss, runtime.labels, state, z_new, operator="latent-centroid", moved_share=0.1)
    assert all(r["concept"] is None and r["label"] is None for r in rec["gained"] + rec["lost"])


def test_slider_values_that_acted_are_the_clipped_ones():
    """A concept pushed to 0.6 twice is stored as 2.4 per unit but acts as 1.0; the record's step is the acting one."""
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    ranked = runtime.rank(seed, {"2": 2.4, "3": 2.4, "4": 2.4}, 0.2, operator="latent-centroid", beta=BETA)
    assert ranked["cluster_values"] == {"c1": 1.0}  # the existing debug field is after the clipping
    delta = _decode(ranked["unit_effect"]["delta_h_f32_b64"])
    np.testing.assert_allclose(delta, ss.centroid_shift({"c1": 1.0}, BETA), atol=2e-6)
    assert not np.allclose(delta, 1.2 * ss.centroid_shift({"c1": 1.0}, BETA), atol=1e-3)  # not the unclipped 1.2


def test_the_record_does_not_change_what_it_is_given():
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    state = ss.user_state(np.asarray(seed, dtype=np.float64))
    z, h = state.z.copy(), state.h.copy()
    z_new = state.z + 0.3 * np.random.default_rng(2).random(state.z.shape)
    z_new_copy = z_new.copy()
    ue.unit_effect(ss, LABELS, state, z_new, operator="latent-share", moved_share=0.2)
    assert np.array_equal(state.z, z) and np.array_equal(state.h, h) and np.array_equal(z_new, z_new_copy)


def test_text_acting_holds_the_code_of_all_clauses_and_no_text():
    from tests.plugins.steering.test_text_bridge import CFG, _runtime as bridge_runtime, _setup, _table

    ss, art, rows = _setup()
    runtime = bridge_runtime(ss, art, rows, _table(art))
    runtime.item_ids = list(range(ss.items.shape[0]))
    clauses = [
        {"phrase": "secret space words", "query": "space", "sign": 1, "count": 2},
        {"phrase": "secret romance words", "query": "romance", "sign": -1, "count": 1},
    ]
    old = lr.encoder_prefixes
    lr.encoder_prefixes = lambda enc: ("", "")
    try:
        out = runtime.text_bridge("ignored", CFG, BETA, clauses=clauses)
    finally:
        lr.encoder_prefixes = old
    acting = ue.text_acting(out)
    assert acting["clauses"] == [[1, 2], [-1, 1]] and acting["atom_kind"] == out["atom_kind"]
    assert len(acting["code"]) <= len(out["code"])  # summed per unit
    for atom, coef in acting["code"]:
        assert coef == pytest.approx(sum(c["coef"] for c in out["code"] if c["atom_id"] == atom), abs=1e-6)
    # the counts are applied: the first clause's weights are those of count 2
    assert max(abs(c) for _a, c in acting["code"]) > 0
    blob = json.dumps(acting)
    assert "secret" not in blob and "space" not in blob and "romance" not in blob
    # the absolute step of the text is recoverable from the record: step_norm * sum(coef * atom) is the clause step
    assert acting["step_norm"] == pytest.approx(out["step_norm_clause"], abs=1e-6) and acting["step_norm"] > 0
    recovered = acting["step_norm"] * sum(c * art.atoms[int(a[1:])] for a, c in acting["code"])
    assert np.allclose(recovered, out["step"], atol=1e-5 * max(1.0, np.linalg.norm(out["step"])))
    assert ue.text_acting({"code": [], "step_norm_clause": None})["step_norm"] is None
    assert ue.text_acting({"vector": [1.0]}) is None  # design A has no code
    assert ue._atom("unit_17") == 17 and ue._atom("u3") == "u3"


def test_with_text_vector_hands_the_acting_code_to_the_ranker(monkeypatch):
    from tests.plugins.steering.test_text_bridge import CFG, _runtime as bridge_runtime, _setup, _table

    ss, art, rows = _setup()
    runtime = bridge_runtime(ss, art, rows, _table(art))
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.sae_recommender", stub)
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)
    monkeypatch.setattr(lr, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    from server.plugins.steering.service import iteration_controller as ic

    conf = {"reranking_strategy": "latent-centroid"}
    model = {"text_evidence": "text-bridge", "text_bridge": CFG}
    params = ic._with_text_vector({"latent_centroid_beta": BETA}, conf, model, "more space",
                                  clauses=[{"phrase": "space", "query": "space", "sign": 1, "count": 3}])
    assert len(params["text_vector"]) == ss.items.shape[1]
    assert params["text_acting"]["clauses"] == [[1, 3]] and params["text_acting"]["code"]
    assert "space" not in json.dumps(params["text_acting"])
    assert ic._with_text_vector({}, conf, model, "") == {}  # no request: params untouched


def test_the_browser_gets_the_debug_without_the_record_and_the_original_keeps_it():
    debug = {"a": 1, "unit_effect": {"x": 1}}
    both = {"model_a": dict(debug), "model_b": {"b": 2, "unit_effect": {"y": 2}}}
    assert ue.without_unit_effect(debug) == {"a": 1} and "unit_effect" in debug
    assert ue.without_unit_effect(both) == {"model_a": {"a": 1}, "model_b": {"b": 2}}
    assert "unit_effect" in both["model_a"] and "unit_effect" in both["model_b"]
    assert ue.without_unit_effect({}) == {} and ue.without_unit_effect(None) is None


def test_with_context_adds_identity_and_text_and_never_raises():
    base = {"version": 1, "operator": "latent-centroid"}
    out = ue.with_context(base, {"code": []}, lambda: {"status": "pending"})
    # an operator that ignores text_vector has no text step: the record does not claim one
    assert "text" not in ue.with_context({"operator": "latent-share"}, {"code": []}, lambda: {})
    assert out["identity"] == {"status": "pending"} and out["text"] == {"code": []} and "identity" not in base
    assert "text" not in ue.with_context(base, None, lambda: {"status": "pending"})
    assert ue.with_context(None, None, lambda: {}) is None
    err = {"error": "X: y"}
    assert ue.with_context(err, {"code": []}, lambda: {}) is err

    def boom():
        raise OSError("disk")

    assert ue.with_context(base, None, boom)["identity"]["status"] == "error"


# -- the identity ----------------------------------------------------------------------------------------------------


def _fake_tree(tmp_path):
    plugin = tmp_path / "plugin"
    for sub in ("data", "models", "slider_pools"):
        (plugin / sub).mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "real_embeddings.pt").write_bytes(b"embeddings")
    os.symlink(outside / "real_embeddings.pt", plugin / "data" / "item_embeddings.pt")
    (plugin / "data" / "semantic_merged_M.json").write_text('{"clusters": []}')
    (plugin / "models" / "M.ckpt").write_bytes(b"checkpoint")
    (plugin / "slider_pools" / "not_mixed_M.json").write_text("{}")
    (plugin / "data" / "text_bridge_enc.npz").write_bytes(b"bridge")
    return plugin


def test_identity_hashes_the_resolved_file_and_names_what_is_missing(tmp_path):
    import hashlib

    plugin = _fake_tree(tmp_path)
    got = ai.describe_file(str(plugin / "data" / "item_embeddings.pt"))
    assert got == {"file": "item_embeddings.pt", "resolved": "real_embeddings.pt",
                   "resolved_dir": str((tmp_path / "outside").resolve()), "size": 10,
                   "sha256": hashlib.sha256(b"embeddings").hexdigest()}
    assert ai.describe_file(str(plugin / "data" / "nope.pt")) == {"file": "nope.pt", "status": "missing"}
    ident = ai.collect("M", data_dir=str(plugin / "data"), models_dir=str(plugin / "models"),
                       pools_dir=str(plugin / "slider_pools"), encoder="org/enc", app_dir=str(plugin))
    files = ident["files"]
    assert ident["status"] == "ready" and ident["sentence_encoder"] == {"name": "org/enc", "revision": None}
    assert files["sae_checkpoint"]["sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert files["item_embeddings"]["resolved"] == "real_embeddings.pt"
    assert files["concept_map"]["file"] == "semantic_merged_M.json" and files["item_sae_features"]["status"] == "missing"
    assert "slider_pool:not_mixed" in files and files["text_bridge:text_bridge_enc.npz"]["size"] == 6
    json.dumps(ident, allow_nan=False)


def test_the_commit_is_read_from_the_git_files_also_in_a_work_tree(tmp_path, monkeypatch):
    sha = "a" * 40
    repo = tmp_path / "repo"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / ".git" / "refs" / "heads" / "main").write_text(sha + "\n")
    (repo / "app" / "deep").mkdir(parents=True)
    assert ai.read_commit(str(repo / "app" / "deep")) == {"commit": sha, "branch": "main", "source": ".git"}
    # a work tree: .git is a file, HEAD in its own directory, the branch's ref in the common directory
    wt = tmp_path / "wt"
    gitdir = repo / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/feature\n")
    (gitdir / "commondir").write_text("../..\n")
    (repo / ".git" / "packed-refs").write_text("# pack-refs\n%s refs/heads/feature\n" % ("b" * 40))
    wt.mkdir()
    (wt / ".git").write_text("gitdir: %s\n" % gitdir)
    assert ai.read_commit(str(wt)) == {"commit": "b" * 40, "branch": "feature", "source": ".git"}
    (gitdir / "HEAD").write_text("c" * 40 + "\n")  # a detached HEAD
    assert ai.read_commit(str(wt))["commit"] == "c" * 40
    # no .git at all: the environment variable of an image built without it, else null
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.setattr(ai.os.path, "dirname", lambda p: p)  # stop the search at once
    monkeypatch.setenv("APP_COMMIT", "d" * 40)
    assert ai.read_commit(str(bare))["commit"] == "d" * 40
    monkeypatch.delenv("APP_COMMIT")
    assert ai.read_commit(str(bare))["commit"] is None


def test_current_never_hashes_in_the_caller_and_becomes_ready(tmp_path, monkeypatch):
    plugin = _fake_tree(tmp_path)
    ai._reset_for_tests()
    gate = threading.Event()
    real = ai.sha256_of

    def slow(path):
        gate.wait(5)
        return real(path)

    monkeypatch.setattr(ai, "sha256_of", slow)
    recommender = types.SimpleNamespace(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"))
    monkeypatch.setattr(ai, "_paths", lambda r: dict(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"),
                                                     pools_dir=str(plugin / "slider_pools"), encoder=None,
                                                     app_dir=str(plugin)))
    t0 = time.perf_counter()
    assert ai.current(recommender, "M") == {"status": "pending"}  # the hashing is blocked: the call must not wait for it
    assert ai.current(recommender, "M") == {"status": "pending"}
    assert time.perf_counter() - t0 < 1.0
    gate.set()
    for _ in range(100):
        got = ai.current(recommender, "M")
        if got.get("status") == "ready":
            break
        time.sleep(0.05)
    assert got["status"] == "ready" and got["files"]["sae_checkpoint"]["size"] == 10
    ai._reset_for_tests()


def test_the_manifest_carries_the_identity(tmp_path, monkeypatch):
    from server.platform.eventlog import export

    plugin = _fake_tree(tmp_path)
    ai._reset_for_tests()
    monkeypatch.setattr(ai, "_paths", lambda r: dict(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"),
                                                     pools_dir=str(plugin / "slider_pools"), encoder=None,
                                                     app_dir=str(plugin)))
    from server.plugins.steering.service import export_spec  # noqa: F401  (registers the section)

    assert "app_identity" in export.registered_manifest_sections()
    section = export.manifest_sections()["app_identity"]
    assert section["models"]["TopKSAE-1024"]["status"] == "ready" and "hashed by the process" in section["note"]
    json.dumps(section, allow_nan=False)
    ai._reset_for_tests()


# -- the dashboard line ----------------------------------------------------------------------------------------------


def _payload(rec):
    return {"debug": {"unit_effect": rec}} if rec is not None else {"debug": {}}


def test_the_dashboard_line_reads_the_record_or_says_it_is_missing():
    runtime = _runtime()
    ss, seed = runtime.steering, _seed(runtime.steering)
    rec = runtime.rank(seed, {"2": 2.0, "3": 2.0, "4": 2.0}, 0.2, operator="latent-centroid", beta=3.0)["unit_effect"]
    line = unit_line(_payload(rec))
    assert line.startswith("SAE units, whole step of the block so far, up: ") and "; down: " in line and "step |delta_h|/|h| " in line
    assert rec["gained"][0]["label"] in line and str(rec["gained"][0]["unit"]) in line
    zero = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=3.0)["unit_effect"]
    assert unit_line(_payload(zero)) == "SAE units: step zero"
    for missing in (_payload(None), _payload({"error": "X: y"}), {}, None, {"debug": None}, {"debug": {"unit_effect": "?"}}):
        assert unit_line(missing) == NOT_RECORDED


def test_the_step_list_and_the_participant_page_show_the_line():
    from server.plugins.steering.results import steps

    runtime = _runtime()
    seed = _seed(runtime.steering)
    rec = runtime.rank(seed, {"2": 2.0, "3": 2.0, "4": 2.0}, 0.2, operator="latent-centroid", beta=3.0)["unit_effect"]
    base = {"type": "recommendations-shown", "approach_index": 0, "approach_id": "s", "iteration": 1, "source": "server",
            "seq": 1, "server_ts": None, "client_ts": None}
    for payload, expect in (({"list_number": 2, "items": [{"movie_id": 1}], "debug": {"unit_effect": rec}}, "SAE units, whole step of the block so far, up: "),
                            ({"list_number": 2, "items": [{"movie_id": 1}], "debug": {}}, NOT_RECORDED)):
        action, obj, value = steps.describe({**base, "payload": payload}, {"lists": {}, "rounds": 3})
        assert action == "list shown" and expect in value


# -- the flow: stored, not sent to the browser -----------------------------------------------------------------------


def test_the_audit_stores_the_record_and_the_browser_response_has_none(tmp_path, monkeypatch):
    from server.platform.eventlog.models import StudyEvent
    from server.plugins.steering.persistence.models import SaeRecommendationSet
    from server.plugins.steering.service import iteration_controller as ic
    from tests.plugins.steering.flow_env import adjust, client_for, close, make_flow, show_first_list

    settings = {"models": [{"id": "s", "name": "S", "base": "elsa", "sae": "TopKSAE-1024", "steering_mode": "sliders",
                            "enabled_modalities": ["sliders", "reset"], "selection_signal_weight": 0}],
                "comparison_mode": "sequential", "enable_comparison": True, "randomize_approach_order": False,
                "reranking_strategy": "latent-centroid", "num_iterations": 3, "num_recommendations": 20,
                "selection_signal_weight": 0}
    app, pid, calls, ctx = make_flow(tmp_path, monkeypatch, settings)
    try:
        plain = ic.generate_steered_recommendations_for_model
        record = {"version": 1, "operator": "latent-centroid", "step_zero": False, "gained": [], "lost": []}

        def with_record(*args, **kwargs):
            payload = plain(*args, **kwargs)
            payload["debug"] = {"reranking_strategy": "latent-centroid", "unit_effect": dict(record)}
            return payload

        monkeypatch.setattr(ic, "generate_steered_recommendations_for_model", with_record)
        client = client_for(app, pid, phase=0)
        show_first_list(client, calls)
        data = adjust(client, adjustments={"cluster_1": 0.5})
        assert data["debug_insights"] == {"reranking_strategy": "latent-centroid"}  # the browser: no record
        assert "unit_effect" not in json.dumps(data)
        shown = [e.payload for e in StudyEvent.query.filter_by(participation_id=pid, type="recommendations-shown")]
        assert shown and all(p["debug"]["unit_effect"] == record for p in shown)  # the log: the record, whole
        sets = SaeRecommendationSet.query.filter_by(participation_id=pid).all()
        assert sets and all(s.debug_payload["unit_effect"] == record for s in sets)
    finally:
        close(ctx)


def test_the_recommender_adds_identity_and_text_only_when_the_runtime_gave_a_record(monkeypatch):
    """Needs torch (the recommender module imports it): run on the Mac."""
    pytest.importorskip("torch")
    from tests.plugins.steering.test_blending import _StubLatentRuntime, _latent_route

    ai._reset_for_tests()
    monkeypatch.setattr(ai, "current", lambda recommender, model_id: {"status": "pending"})
    payload, _calls = _latent_route(monkeypatch, "latent-centroid", {"text_acting": {"code": [[3, 0.5]], "clauses": [[1, 1]]}})
    assert "unit_effect" not in payload["debug"]  # the stub's rank gives no record: the keys stay as they were

    class Recording(_StubLatentRuntime):
        def rank(self, *a, **k):
            out = super().rank(*a, **k)
            # as the runtime's own record, which names its operator: the text is added only for an operator that takes a
            # text step (with_context), so a record without one never gets it
            out["unit_effect"] = {"version": 1, "operator": k.get("operator")}
            return out

    stub = Recording()
    monkeypatch.setattr("server.plugins.steering.recommendation.latent_runtime.get_latent_runtime", lambda *a, **k: stub)
    from tests.plugins.steering.test_blending import _recommender_with_decoder

    payload = _recommender_with_decoder().get_recommendations(
        feature_adjustments={0: 2.0}, n_items=3, exclude_items=[], allowed_ids={101, 102, 103},
        seed_embedding=np.array([1.0, 0.0], dtype=np.float32), reranking_strategy="latent-centroid",
        reranking_params={"text_acting": {"code": [[3, 0.5]], "clauses": [[1, 1]]}}, return_debug=True,
    )
    assert payload["debug"]["unit_effect"] == {"version": 1, "operator": "latent-centroid",
                                               "identity": {"status": "pending"},
                                               "text": {"code": [[3, 0.5]], "clauses": [[1, 1]]}}


# -- review of 2026-12-09: findings of the two reviewers ---------------------------------------------------------------


def test_a_failing_text_acting_does_not_break_the_text_request(monkeypatch):
    from tests.plugins.steering.test_text_bridge import CFG, _runtime as bridge_runtime, _setup, _table

    ss, art, rows = _setup()
    runtime = bridge_runtime(ss, art, rows, _table(art))
    monkeypatch.setattr(lr, "encoder_prefixes", lambda enc: ("", ""))
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: object()
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.sae_recommender", stub)
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)
    monkeypatch.setattr(lr, "get_latent_runtime", lambda rec, model_id, catalogue=None: runtime)
    from server.plugins.steering.service import iteration_controller as ic

    def boom(out):
        raise RuntimeError("boom")

    monkeypatch.setattr(ic, "text_acting", boom)
    params = ic._with_text_vector({"latent_centroid_beta": BETA}, {"reranking_strategy": "latent-centroid"},
                                  {"text_evidence": "text-bridge", "text_bridge": CFG}, "more space",
                                  clauses=[{"phrase": "space", "query": "space", "sign": 1, "count": 1}])
    assert len(params["text_vector"]) == ss.items.shape[1] and params["text_acting"] is None


def test_the_identity_names_the_code_the_gram_matrix_and_where_a_link_points(tmp_path):
    plugin = _fake_tree(tmp_path)
    (plugin / "data" / "concept_gram_M_ds.npz").write_bytes(b"gram")
    (plugin / "a.py").write_text("x = 1\n")
    kw = dict(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"), pools_dir=str(plugin / "slider_pools"),
              encoder=None, app_dir=str(plugin))
    first = ai.collect("M", **kw)
    assert first["files"]["concept_gram:concept_gram_M_ds.npz"]["size"] == 4
    assert first["files"]["item_embeddings"]["resolved_dir"] == str((tmp_path / "outside").resolve())
    code = first["app"]["code"]
    assert code["n_files"] >= 1 and len(code["sha256"]) == 64
    (plugin / "a.py").write_text("x = 2\n")  # a changed working file changes the digest although HEAD does not move
    assert ai.collect("M", **kw)["app"]["code"]["sha256"] != code["sha256"]
    assert ai.code_digest(str(plugin)) == ai.code_digest(str(plugin))
    (plugin / ".venv39" / "lib").mkdir(parents=True)
    (plugin / ".venv39" / "lib" / "lib.py").write_text("y = 1\n")  # a virtual environment is not the application
    assert ai.code_digest(str(plugin)) == ai.code_digest(str(plugin)) and ai.code_digest(str(plugin))["n_files"] == code["n_files"]


def test_a_failed_hashing_is_tried_again_and_a_thread_that_does_not_start_is_not_remembered(tmp_path, monkeypatch):
    plugin = _fake_tree(tmp_path)
    ai._reset_for_tests()
    paths = dict(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"), pools_dir=str(plugin / "slider_pools"),
                 encoder=None, app_dir=str(plugin))
    monkeypatch.setattr(ai, "_paths", lambda r: paths)
    # a thread that cannot start leaves the key free
    real_thread = threading.Thread

    class Broken:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("no threads")

    monkeypatch.setattr(ai.threading, "Thread", Broken)
    assert ai.current(None, "M") == {"status": "pending"} and not ai._STARTED
    monkeypatch.setattr(ai.threading, "Thread", real_thread)
    # an error result: no path in the text, the same answer within the minute, a new try after it
    monkeypatch.setattr(ai, "collect", lambda *a, **k: (_ for _ in ()).throw(OSError("/secret/place")))
    ai.current(None, "M")
    for _ in range(100):
        got = ai.current(None, "M")
        if got.get("status") == "error":
            break
        time.sleep(0.02)
    assert got["status"] == "error" and got["error"] == "OSError" and "secret" not in json.dumps(got)
    got["error"] = "changed"  # a caller cannot change what the next list gets
    assert ai.current(None, "M")["error"] == "OSError"
    monkeypatch.undo()
    monkeypatch.setattr(ai, "_paths", lambda r: paths)
    key = (os.getpid(), "M")
    ai._RESULTS[key]["at"] = time.time() - ai.RETRY_AFTER - 1
    assert ai.current(None, "M") == {"status": "pending"}  # the old error is dropped, a new hashing runs
    for _ in range(200):
        got = ai.current(None, "M")
        if got.get("status") == "ready":
            break
        time.sleep(0.02)
    assert got["status"] == "ready"
    ai._reset_for_tests()


def test_a_forked_worker_starts_the_hashing_at_once(tmp_path, monkeypatch):
    plugin = _fake_tree(tmp_path)
    ai._reset_for_tests()
    from server.plugins.steering import constants

    monkeypatch.setattr(ai, "_paths", lambda r: dict(data_dir=str(plugin / "data"), models_dir=str(plugin / "models"),
                                                     pools_dir=str(plugin / "slider_pools"), encoder=None, app_dir=str(plugin)))
    held = ai._LOCK
    held.acquire()  # a lock held by another thread at the moment of the fork must not freeze the child
    try:
        ai._after_fork_in_child()
    finally:
        held.release()
    model = constants.DEFAULT_TOPK_SAE_MODEL_ID
    for _ in range(200):
        got = ai.current(None, model)
        if got.get("status") in ("ready", "error"):
            break
        time.sleep(0.02)
    assert got["status"] in ("ready", "error")  # not pending: the thread was started by the hook
    ai._reset_for_tests()


def test_compare_lists_refuses_to_say_identical_when_nothing_was_compared(tmp_path, capsys):
    import importlib.util
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "compare_lists", os.path.join(os.path.dirname(__file__), "..", "..", "..", "qa", "compare_lists.py"))
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)
    for name in ("a", "b"):
        (tmp_path / name / "private").mkdir(parents=True)
        with zipfile.ZipFile(tmp_path / name / "export.zip", "w") as z:
            z.writestr("events.jsonl", "")
        (tmp_path / name / "private" / "id_map.csv").write_text("participant_code,prolific_pid\n")
    assert cl.main(str(tmp_path / "a"), str(tmp_path / "b")) == 1
    assert "NOTHING COMPARED" in capsys.readouterr().out
