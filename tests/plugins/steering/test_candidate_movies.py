"""Which movies a list may recommend (``candidate_movies``, study author 2026-12-25).

"all" (the default) is the whole catalogue. "reviewed" keeps only the movies that have reviews (the movies of the
text-bridge artefact), in every approach, because every list is built by one function
(recommendation/service.py, generate_steered_recommendations_for_model). Checked here: the setting's reading, the
allowed set and its record, the loud failures (no artefact, no encoder name, a mistyped value, no fallback list), and
that the study's preset asks for it. Runs without torch: the recommender is a stub."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from flask import Flask

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    _imdb = types.ModuleType("imdb")
    _imdb.Cinemagoer = object
    sys.modules["imdb"] = _imdb

from server.plugins.steering.recommendation import service  # noqa: E402
from server.plugins.steering.recommendation import text_bridge as tb  # noqa: E402
from server.plugins.steering.study_config import CANDIDATE_MOVIES, candidate_movies_of, get_reranking_settings  # noqa: E402
from server.plugins.steering.study_presets import load_study_presets, study_setup_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CATALOGUE = [1, 2, 3, 4, 5, 6]
REVIEWED = [2, 4, 6, 99]  # 99 is not in the catalogue


def _artefact(tmp_path, monkeypatch, ids=REVIEWED, encoder="org/enc-x"):
    path = tmp_path / "text_bridge_enc-x.npz"
    np.savez(path, movie_ids=np.asarray(ids, dtype=np.int64), encoder=np.array(encoder))
    from server.plugins.steering.recommendation import latent_runtime

    monkeypatch.setattr(latent_runtime, "DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STEERING_TEXT_ENCODER", encoder)
    return path


# ---- the setting ------------------------------------------------------------------------------------------


def test_the_setting_is_all_unless_the_study_asks_for_reviewed():
    assert CANDIDATE_MOVIES == ("all", "reviewed")
    assert candidate_movies_of({}) == "all" and candidate_movies_of(None) == "all"
    assert candidate_movies_of({"candidate_movies": ""}) == "all"
    assert candidate_movies_of({"candidate_movies": " Reviewed "}) == "reviewed"


def test_a_mistyped_setting_raises_and_never_means_all():
    with pytest.raises(ValueError, match="candidate_movies"):
        candidate_movies_of({"candidate_movies": "reviewd"})
    with pytest.raises(ValueError, match="candidate_movies"):
        get_reranking_settings({"candidate_movies": "6666"}, {})


def test_the_setting_travels_with_the_reranking_parameters_and_is_study_level():
    assert get_reranking_settings({}, {})[1]["candidate_movies"] == "all"
    assert get_reranking_settings({"candidate_movies": "reviewed"}, {})[1]["candidate_movies"] == "reviewed"
    # an approach cannot set it for itself: the approaches of one study rank the same candidates
    assert get_reranking_settings({}, {"candidate_movies": "reviewed"})[1]["candidate_movies"] == "all"


# ---- the allowed set --------------------------------------------------------------------------------------


def test_all_allows_the_whole_catalogue():
    for params in (None, {}, {"candidate_movies": "all"}):
        allowed, record = service.allowed_movie_ids(CATALOGUE, params)
        assert allowed == set(CATALOGUE)
        assert record == {"setting": "all", "catalogue": 6, "allowed": 6}


def test_reviewed_allows_only_catalogue_movies_with_reviews():
    allowed, record = service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "reviewed"}, reviewed_ids=REVIEWED)
    assert allowed == {2, 4, 6}
    assert record == {"setting": "reviewed", "catalogue": 6, "allowed": 3}


def test_reviewed_reads_the_text_bridge_artefact_of_the_servers_encoder(tmp_path, monkeypatch):
    path = _artefact(tmp_path, monkeypatch)
    assert tb.reviewed_movie_ids(str(path)) == frozenset(REVIEWED)
    allowed, record = service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "reviewed"})
    assert allowed == {2, 4, 6} and record["allowed"] == 3


def test_reviewed_fails_loudly_without_the_artefact_or_the_encoder_name(tmp_path, monkeypatch):
    path = _artefact(tmp_path, monkeypatch)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "reviewed"})
    monkeypatch.delenv("STEERING_TEXT_ENCODER")
    with pytest.raises(RuntimeError, match="STEERING_TEXT_ENCODER"):
        service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "reviewed"})


def test_reviewed_fails_loudly_when_nothing_is_left_or_the_file_has_no_review_keys(tmp_path):
    with pytest.raises(RuntimeError, match="no catalogue movie"):
        service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "reviewed"}, reviewed_ids=[98, 99])
    with pytest.raises(ValueError, match="unknown candidate_movies"):
        service.allowed_movie_ids(CATALOGUE, {"candidate_movies": "some"})
    bare = tmp_path / "text_bridge_bare.npz"
    np.savez(bare, encoder=np.array("x"))
    with pytest.raises(ValueError, match="movie_ids"):
        tb.reviewed_movie_ids(str(bare))
    empty = tmp_path / "text_bridge_empty.npz"
    np.savez(empty, movie_ids=np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError, match="no movie"):
        tb.reviewed_movie_ids(str(empty))


# ---- the list ---------------------------------------------------------------------------------------------


class _Loader:
    def __init__(self):
        self.movies_df_indexed = pd.DataFrame(
            {"title": ["Movie %d" % m for m in CATALOGUE], "genres": ["Drama"] * len(CATALOGUE)}, index=CATALOGUE
        )
        self.movie_id_to_index = {m: i for i, m in enumerate(CATALOGUE)}

    def get_image(self, idx):
        return "img/%d" % idx


def _list(monkeypatch, params, *, fail=False, no_features=False, exclude=()):
    """The list of generate_steered_recommendations_for_model over a stub recommender that ranks by id; also what
    the recommender was called with."""
    seen = {}

    class Recommender:
        item_features = None if no_features else object()
        item_ids = list(CATALOGUE)

        def load(self):
            pass

        def get_recommendations(self, **kw):
            seen.update(kw)
            if fail:
                raise RuntimeError("the recommender broke")
            ids = [m for m in self.item_ids if m in kw["allowed_ids"] and m not in set(kw["exclude_items"])]
            return {"results": [{"movie_id": m, "score": 1.0} for m in ids[: kw["n_items"]]], "debug": {"x": 1}}

    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda model_id=None: Recommender()
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.sae_recommender", stub)
    monkeypatch.setattr(service, "load_tmdb_overviews", lambda: {})
    monkeypatch.setattr(service, "fallback_genre_recommendations", lambda *a, **kw: [{"movie_idx": -1, "fallback": True}])
    app = Flask(__name__)
    app.secret_key = "test"
    with app.test_request_context():
        payload = service.generate_steered_recommendations_for_model(
            loader=_Loader(), selected_movies=list(exclude), feature_adjustments={}, model_config={"id": "m"},
            k=20, reranking_strategy="latent-feature", reranking_params=params,
        )
    return payload, seen


def test_a_restricted_list_holds_only_reviewed_movies_and_logs_the_candidates(tmp_path, monkeypatch):
    _artefact(tmp_path, monkeypatch)
    payload, seen = _list(monkeypatch, {"candidate_movies": "reviewed", "slider_step_norm": 0.1})
    assert [r["movie_idx"] for r in payload["recommendations"]] == [2, 4, 6]
    assert seen["allowed_ids"] == {2, 4, 6}
    assert payload["debug"]["candidates"] == {"setting": "reviewed", "catalogue": 6, "allowed": 3}
    assert payload["debug"]["x"] == 1  # the recommender's own record is kept
    # the other parameters reach the recommender unchanged
    assert seen["reranking_params"] == {"candidate_movies": "reviewed", "slider_step_norm": 0.1}


def test_exclusions_still_apply_inside_the_restricted_candidates(tmp_path, monkeypatch):
    _artefact(tmp_path, monkeypatch)
    payload, _seen = _list(monkeypatch, {"candidate_movies": "reviewed"}, exclude=[4])
    assert [r["movie_idx"] for r in payload["recommendations"]] == [2, 6]


def test_an_unrestricted_list_is_the_whole_catalogue_as_before(monkeypatch):
    for params in (None, {"slider_step_norm": 0.1}, {"candidate_movies": "all"}):
        payload, seen = _list(monkeypatch, params)
        assert [r["movie_idx"] for r in payload["recommendations"]] == CATALOGUE
        assert seen["allowed_ids"] == set(CATALOGUE)
        assert payload["debug"]["candidates"] == {"setting": "all", "catalogue": 6, "allowed": 6}


def test_a_restricted_study_gets_no_fallback_list(tmp_path, monkeypatch):
    _artefact(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="the recommender broke"):
        _list(monkeypatch, {"candidate_movies": "reviewed"}, fail=True)
    with pytest.raises(RuntimeError, match="no fallback list"):
        _list(monkeypatch, {"candidate_movies": "reviewed"}, no_features=True)
    # without the artefact the request stops before any list is built
    (tmp_path / "text_bridge_enc-x.npz").unlink()
    with pytest.raises(FileNotFoundError):
        _list(monkeypatch, {"candidate_movies": "reviewed"})
    # an unrestricted study keeps the earlier behaviour: the fallback list
    payload, _seen = _list(monkeypatch, None, fail=True)
    assert payload == [{"movie_idx": -1, "fallback": True}]


# ---- the study's preset and what the researcher sees --------------------------------------------------------


def test_the_study_preset_restricts_and_the_earlier_configurations_do_not():
    preset = {p["id"]: p["config"] for p in load_study_presets()}["three-way-study"]
    assert preset["candidate_movies"] == "reviewed"
    assert get_reranking_settings(preset, preset["models"][0])[1]["candidate_movies"] == "reviewed"
    for name in ("study_s_t_c.json", "study_s_t_c_feature_224.json", "study_s_vs_t.json"):
        conf = json.loads((ROOT / "qa/configs" / name).read_text(encoding="utf-8"))
        assert candidate_movies_of(conf) == "all", name


def test_the_researchers_page_names_the_restriction_only_where_it_is_set():
    line = "Recommended movies: only movies with reviews, in every approach"
    assert study_setup_lines({"candidate_movies": "reviewed"})[-1] == line
    assert len(study_setup_lines({})) == 3 and len(study_setup_lines({"candidate_movies": "all"})) == 3
    assert study_setup_lines({"candidate_movies": "reviewd"})[-1].startswith("Recommended movies: INVALID SETTING")


def test_the_export_manifest_records_the_setting():
    from server.platform.eventlog import export
    from server.plugins.steering.service import export_spec

    assert "candidate_movies" in export.registered_manifest_settings()
    assert export_spec._candidate_movies(None) == "all" and export_spec._candidate_movies("reviewed") == "reviewed"
    assert export_spec._candidate_movies("reviewd") == "invalid"  # never reported as the whole catalogue
