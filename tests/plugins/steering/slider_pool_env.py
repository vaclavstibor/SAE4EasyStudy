"""A torch-free environment for the concept-slider selection (tests/plugins/steering/test_slider_pool.py).

The selection code runs for real: recommendation/features.py (the first screen, the global list) and
modalities/sliders.py (later screens). Only its inputs are stubbed: the SAE codes of the movies (a fake
``sae_recommender`` module; torch is stubbed only where it is missing) and, in the synthetic case, the concept
registry and the unit statistics (llm_labels). The real case uses the shipped registry
(data/semantic_merged_TopKSAE-1024.json) and unit statistics with seeded synthetic codes, when those files exist.

The codes are multiples of 1/8, so every sum is exact and every mean is one correctly rounded division: the
outputs are the same on every machine (the goldens in test_slider_pool.py were taken with the code before the
slider pool existed).
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "server/plugins/steering/data"
REAL_REGISTRY = DATA / "semantic_merged_TopKSAE-1024.json"
REAL_LABELS = DATA / "llm_labels_TopKSAE-1024_llm.json"
MODEL_ID = "TopKSAE-1024"

# ---- the synthetic registry: 32 concepts over 40 units ------------------------------------------------
# Word rule: "dark", "comedy", "horror", "drama", "thriller", "action" repeat; "Space Opera Epic" is a near
# duplicate of "Space Opera" (Jaccard 2/3). Units 36 and 37 never fire, so "Silent Era Classics" and
# "Mockumentary" can only come from the global (non-personal) list.
SYN_CLUSTERS = [
    ("Dark Crime", [0]), ("Dark Comedy", [1]), ("Dark Fantasy", [2]), ("Space Opera", [3]),
    ("Space Opera Epic", [4]), ("Space Horror", [5]), ("Romantic Comedy", [6]), ("Romantic Drama", [7]),
    ("Teen Comedy", [8]), ("War Drama", [9]), ("War Epic", [10]), ("Heist Thriller", [11]),
    ("Spy Thriller", [12]), ("Legal Thriller", [13]), ("Family Animation", [14]), ("Anime Fantasy", [15]),
    ("Musical Romance", [16]), ("Noir Mystery", [17]), ("Cozy Mystery", [18]), ("Slasher Horror", [19]),
    ("Folk Horror", [20]), ("Body Horror", [21]), ("Sports Drama", [22]), ("Biopic Drama", [23]),
    ("Superhero Action", [24, 25]), ("Martial Arts Action", [26, 27, 28]), ("Disaster Action", [29]),
    ("Road Movie", [30, 31]), ("Coming of Age", [32]), ("Courtroom Drama", [33]),
    ("Silent Era Classics", [36]), ("Mockumentary", [37]),
]
SYN_UNITS = 40
SYN_ITEMS = [1000 + i for i in range(60)]
# the synthetic pool: 14 of 32, so a later screen of 16 needs the global fill and the fall-back to shown concepts
SYN_POOL = frozenset("cluster_%d" % i for i in (0, 2, 3, 4, 6, 9, 11, 14, 17, 19, 24, 27, 30, 31))
SYN_PICKS = [1001, 1005, 1009, 1013, 1017]
SYN_LAST_SHOWN = SYN_ITEMS[10:30]

REAL_ITEMS = [500000 + i for i in range(300)]
REAL_PICKS = [500003, 500041, 500077, 500150, 500222]
REAL_LAST_SHOWN = REAL_ITEMS[100:120]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(features) -> str:
    """The selection as the page and the session get it, byte for byte (key order and list order included)."""
    return json.dumps(features)


def digest(features) -> str:
    return hashlib.sha256(canonical(features).encode("utf-8")).hexdigest()


def synthetic_registry() -> dict:
    clusters = [
        {"cluster_id": "cluster_%d" % i, "label": label, "description": "About %s" % label.lower(),
         "neuron_ids": list(units), "support": 10 + i}
        for i, (label, units) in enumerate(SYN_CLUSTERS)
    ]
    return {
        "clusters": clusters,
        "cluster_map": {c["cluster_id"]: c["neuron_ids"] for c in clusters},
        "neuron_to_cluster": {n: c["cluster_id"] for c in clusters for n in c["neuron_ids"]},
    }


def synthetic_labels() -> dict:
    rng = np.random.default_rng(7)
    stats = {n: {"activation_count": int(rng.integers(20, 400)), "selectivity": round(float(rng.random()), 3)}
             for n in range(SYN_UNITS)}
    for n in (36, 37):  # pass the global list's thresholds (count >= 50, selectivity >= 0.3)
        stats[n] = {"activation_count": 300, "selectivity": 0.9}
    return stats


def dyadic_codes(n_items: int, n_units: int, density: float, seed: int, silent=()) -> np.ndarray:
    rng = np.random.default_rng(seed)
    codes = (rng.integers(1, 9, size=(n_items, n_units)) / 8.0) * (rng.random((n_items, n_units)) < density)
    for unit in silent:
        codes[:, unit] = 0.0
    return codes.astype(np.float32)


def synthetic_codes() -> np.ndarray:
    return dyadic_codes(len(SYN_ITEMS), SYN_UNITS, 0.35, 20261128, silent=(36, 37))


def real_codes() -> np.ndarray:
    return dyadic_codes(len(REAL_ITEMS), 1024, 32 / 1024, 11)  # about 32 active units per movie, as TopK k=32


class FakeRecommender:
    def __init__(self, codes, item_ids):
        self.item_features = codes
        self.item_ids = list(item_ids)
        self.item_embeddings = None

    def load(self):
        return None


def install(monkeypatch, *, codes, item_ids, registry=None, labels=None):
    """Stub the inputs of the selection. ``registry`` / ``labels`` None = the shipped files."""
    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {})
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
    recommender = FakeRecommender(codes, item_ids)
    fake = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    fake.get_sae_recommender = lambda model_id=None, **kw: recommender
    fake.get_available_models = lambda: [{"id": MODEL_ID, "name": "TopK SAE (1024)"}]
    monkeypatch.setitem(sys.modules, fake.__name__, fake)

    from server.plugins.steering.recommendation import features, llm_labels
    from server.plugins.steering.routes.steering import actions
    from server.plugins.steering.service import session_controller

    if registry is not None:
        for mod in (features, actions, session_controller):
            monkeypatch.setattr(mod, "load_semantic_clusters", lambda model_id=None, catalogue=None: registry)
    if labels is not None:
        monkeypatch.setattr(llm_labels, "get_llm_labels", lambda model_id=None, **kw: labels)
    return recommender


def later_screen(app, *, current, moved, last_shown, phase=0, **kwargs):
    """compute_updated_sliders in a request whose session holds the block's state: ``current`` shown on the first
    screen, ``moved`` moved by the participant, ``last_shown`` the list on screen."""
    from flask import session

    from server.plugins.steering.modalities.sliders import compute_updated_sliders

    with app.test_request_context("/"):
        session["shown_sliders_per_phase"] = {str(phase): sorted(str(f["id"]) for f in current)}
        session["steered_sliders_per_phase"] = {}
        session["last_shown_movies_per_phase"] = {str(phase): list(last_shown)}
        out = compute_updated_sliders(
            current_features=current,
            cumulative_adjustments={str(cid): 1.0 for cid in moved},
            liked_movie_ids=[],
            model_id=MODEL_ID,
            num_sliders=16,
            phase_idx=phase,
            **kwargs,
        )
        state = {"shown": list(session["shown_sliders_per_phase"][str(phase)]),
                 "steered": list(session["steered_sliders_per_phase"][str(phase)])}
    return out, state
