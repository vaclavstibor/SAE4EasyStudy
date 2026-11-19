"""The elicitation movies carry their plot for the hover overlay (author request 2026-11-19). Only the response carries
it: the session rows and the event log stay as they were, and a missing plot source never breaks the elicitation."""

import sys
import types

import pytest

api = pytest.importorskip("server.plugins.steering.routes.api")


@pytest.fixture
def fake_sources(monkeypatch):
    loader = types.SimpleNamespace(movie_index_to_id={0: 1, 1: 2, 2: 3})
    data_loading = types.ModuleType("server.plugins.utils.data_loading")
    data_loading.load_ml_dataset = lambda *a, **k: loader
    monkeypatch.setitem(sys.modules, "server.plugins.utils.data_loading", data_loading)
    service = types.ModuleType("server.plugins.steering.recommendation.service")
    service.load_tmdb_overviews = lambda: {1: "A toy story.", 3: "A heist."}
    monkeypatch.setitem(sys.modules, "server.plugins.steering.recommendation.service", service)


def test_rows_get_their_plot_by_movie_id_and_the_originals_stay_unchanged(fake_sources):
    rows = [{"movie": "Toy Story (1995)", "movie_idx": "0"}, {"movie": "B", "movie_idx": "1"},
            {"movie": "C", "movie_idx": "2"}, {"movie": "D", "movie_idx": "99"}]
    out = api._with_plots(rows)
    assert [r["overview"] for r in out] == ["A toy story.", "", "A heist.", ""]
    assert all("overview" not in r for r in rows)  # the session copy is not touched


def test_a_missing_plot_source_returns_the_rows_as_they_are(monkeypatch):
    broken = types.ModuleType("server.plugins.utils.data_loading")  # no load_ml_dataset: the import fails
    monkeypatch.setitem(sys.modules, "server.plugins.utils.data_loading", broken)
    rows = [{"movie": "A", "movie_idx": "0"}]
    assert api._with_plots(rows) == rows
