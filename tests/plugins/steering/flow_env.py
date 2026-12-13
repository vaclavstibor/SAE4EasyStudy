"""A torch-free steering flow for tests: the minimal app with the steering blueprint, the dataset and the
recommender stubbed, the rest (iteration controller, audit, event log, session) real.

``make_flow(tmp_path, monkeypatch, settings)`` returns ``(app, pid, calls)``; ``calls`` collects the arguments of
every list request (``selected_movies`` = what the list must skip). Lists are deterministic: the catalogue ids not in
``selected_movies``, from the lowest, shifted by round(10 x the size of the steering: |slider values| + |vector|),
so a test can check which movies a list skips and how much a step replaced.
"""

import json
import sys
import types

try:  # the dataset helper pulls in imdb, which only the full environment has
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

import pandas as pd  # noqa: E402

from server.platform.persistence.db import db  # noqa: E402
from tests._minimal_app import add_participation, make_app  # noqa: E402

CATALOGUE = [100000 + i for i in range(400)]
FEATURES = [{"id": "cluster_%d" % i, "label": "Concept %d" % i, "description": "", "movie_count": 10} for i in range(16)]
REGISTRY = {
    "cluster_map": {f["id"]: [i] for i, f in enumerate(FEATURES)},
    "clusters": [{"cluster_id": f["id"], "label": f["label"], "neuron_ids": [i], "support": 10}
                 for i, f in enumerate(FEATURES)],
}


class Loader:
    movie_index_to_id = {i: m for i, m in enumerate(CATALOGUE)}
    movies_df_indexed = pd.DataFrame(
        {"title": ["Movie %d" % m for m in CATALOGUE], "genres": ["Drama|Comedy" if m % 2 else "Horror" for m in CATALOGUE]},
        index=CATALOGUE,
    )


def make_flow(tmp_path, monkeypatch, settings):
    app = make_app(tmp_path, settings=settings)
    from server.plugins.steering.plugin import bp as steering_bp
    from server.plugins.steering.service import audit
    from server.plugins.steering.service import iteration_controller as ic

    calls = []

    def recs(loader=None, selected_movies=(), feature_adjustments=None, model_config=None, k=20, **kw):
        taken = {int(m) for m in selected_movies or ()}
        params = dict(kw.get("reranking_params") or {})
        calls.append({"selected_movies": sorted(taken), "feature_adjustments": dict(feature_adjustments or {}),
                      "reranking_params": params, "model": (model_config or {}).get("id")})
        # the list moves with the steering: unsteered = the lowest free ids, steered = shifted by 10 x the step size
        candidates = [m for m in CATALOGUE if m not in taken]
        size = sum(abs(float(v)) for v in (feature_adjustments or {}).values())
        size += sum(abs(float(v)) for v in params.get("text_vector") or [])
        shift = min(int(round(10 * size)), max(0, len(candidates) - k))
        out = candidates[shift:shift + k]
        rows = [{"movie_idx": m, "movie_id": m, "title": "Movie %d" % m, "url": "", "metadata": "Drama"} for m in out]
        return {"recommendations": rows, "debug": {}}

    monkeypatch.setattr(ic, "load_ml_dataset", lambda *a, **kw: Loader())
    monkeypatch.setattr(ic, "generate_steered_recommendations_for_model", recs)
    monkeypatch.setattr(ic, "compute_updated_sliders", lambda current_features=None, **kw: current_features)
    monkeypatch.setattr(audit, "load_semantic_clusters", lambda model_id=None, catalogue=None: REGISTRY)
    monkeypatch.setattr(audit, "load_ml_dataset", lambda *a, **kw: Loader())
    app.register_blueprint(steering_bp)
    ctx = app.app_context()
    ctx.push()
    pid = add_participation("u-flow")
    return app, pid, calls, ctx


def client_for(app, pid, *, phase=0, order=None, iteration=1, elicitation=(100301, 100303, 100305), seed=None):
    """A participant in block ``phase`` with an elicitation seed (the page would have computed it)."""
    client = app.test_client()
    with client.session_transaction() as s:
        s.update({
            "participation_id": pid, "user_study_id": 1, "user_study_guid": "g1", "current_phase": phase,
            "approach_order": list(order or [0, 1]), "approach_order_logged": True, "iteration": iteration,
            "iteration_preferences_approved": True, "elicitation_selected_movies": list(elicitation),
            "elsa_seed": list(seed if seed is not None else [0.125, -0.5, 0.25, 1.0]),
            "seed_genres": ["Drama", "Comedy"], "cluster_map": REGISTRY["cluster_map"],
        })
    return client


def post(client, url, body):
    return client.post(url, data=json.dumps(body), content_type="application/json")


def confirm_selection(client, liked=()):
    """What the page does on Continue: the confirmation of the list on screen (the gate reads the server's record)."""
    r = post(client, "/sae_steering/approve-preferences", {"liked_movies": list(liked)})
    assert r.status_code == 200, r.get_data(as_text=True)


def adjust(client, liked=(), adjustments=None, **extra):
    """One list request as the page makes it. The selection of the list on screen is confirmed first when the
    session does not hold a confirmation (the gate trusts the server's record, never the body's flag)."""
    with client.session_transaction() as s:
        confirmed = bool(s.get("iteration_preferences_approved"))
    if not confirmed:
        confirm_selection(client, liked)
    body = {"adjustments": dict(adjustments or {}), "interaction_mode": "cumulative", "liked_movies": list(liked),
            "preferences_approved": True, "excluded_movies": list(liked), "suppressed_features": []}
    body.update(extra)
    r = post(client, "/sae_steering/adjust-features", body)
    assert r.status_code == 200, r.get_data(as_text=True)
    data = r.get_json()
    assert data["status"] == "success", data
    return data


def show_first_list(client, calls):
    """What the steering page does when it is built: an unsteered first list, remembered as shown (the baseline
    of 'no steering' is the default when no state is stored)."""
    first = CATALOGUE[:20]
    with client.session_transaction() as s:
        phase = int(s.get("current_phase", 0))
        shown = dict(s.get("last_shown_movies_per_phase") or {})
        shown[str(phase)] = list(first)
        s["last_shown_movies_per_phase"] = shown
    return list(first)


def close(ctx):
    db.session.remove()
    ctx.pop()
