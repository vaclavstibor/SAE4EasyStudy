"""Simulated interface study: fake participants against a SEPARATE test database (app session 2026-11-19, step 6;
three approaches 2026-11-26).

Runs the real Flask app in-process (Flask's test client: no server, no port) on its own SQLite file under
qa/sim/ (never the study database), with a study config (default qa/configs/study_s_vs_t.json; the three-way
study: --config qa/configs/study_s_t_c.json):

- PER_CHANNEL participants per channel (Prolific and direct), the order assigned by the app (all k! orders);
- every condition steers as a participant would: S moves a slider on screen (every slider screen is recorded for
  the slider-pool check), T types a request (one of them finds nothing),
  C marks movies "more like this" / "less like this" (via /example-mark, then sends them with Get Recommendations);
  one round per block in every second participant changes nothing (the no-steering rule: the list must say so);
- a known answer generator: two approaches: of the completers, exactly round(0.7 n) choose S on control (F3),
  round(0.5 n) on ease (F4), round(0.3 n) on quality (F2), round(0.5 n) overall (F1); three approaches: a seeded
  ranking of s, t, c per completer and criterion (r1-r4), each answered under the participant's own A/B/C labels;
  Likert answers from a seeded generator;
- dropouts at known steps (DROPOUTS), two concurrent tabs (one participant per channel), one injected database
  error (an INSERT into study_event fails once: the event goes to the outbox; replay restores it);
- then the completeness check, the admin views, the anonymised export with the ID map (qa/sim/private/).

Everything the check needs is written to qa/sim/ (gitignored): generator.json, monitor.json, status.json,
completeness.json, export.zip, private/id_map.csv, finish_pages.json. qa/check_simulation.py checks it.

    python qa/simulate_study.py                      # the real app (the Mac: torch, the models, Qwen3)
    python qa/simulate_study.py --fake-recommender   # the HTTP flow only (stubs the recommender; runs anywhere)
    python qa/simulate_study.py --config qa/configs/study_s_t_c.json [--fake-recommender]   # three approaches

CSRF is switched off in this in-process app only (the forms are posted directly, not through the pages).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QA = REPO / "qa"
DEFAULT_OUT = QA / "sim"
STUDY_CONFIG = QA / "configs" / "study_s_vs_t.json"
RANK_FIELDS = ("r1_preference", "r2_better_recs", "r3_more_control", "r4_easier")
PROLIFIC_CODE = "SIMC0DE1"

# Known dropouts (participant number within its channel -> the step after which it stops).
DROPOUTS = {
    3: "consent",            # joined, read the consent page, left
    7: "elicitation",        # finished the elicitation, never wrote the first goal
    11: "block1-iteration",  # left in the middle of block 1
    15: "block1-questionnaire",  # answered block 1's questionnaire, left before block 2
    17: "block2-questionnaire",  # three approaches only: answered block 2's questionnaire, left before block 3
    19: "final-page",        # finished every block, left on the final page
}
STAGE_OF_DROPOUT = {  # what study/analysis' dropout_stage() must report for each (block 1 starts at the elicitation)
    "consent": "joined, before block 1",
    "elicitation": "in block 1",
    "block1-iteration": "in block 1",
    "block1-questionnaire": "in block 2",
    "block2-questionnaire": "in block 3",
    "final-page": "final page",
}
TWO_TABS = {5}          # participant number (per channel) that runs block 1 in two concurrent tabs
DB_ERROR_AT = (1, 9)    # (channel index, participant number): its first goal write fails once
SHARES = {"f3_more_control": 0.7, "f4_easier": 0.5, "f2_better_recs": 0.3, "f1_preference": 0.5}
EARLY_EVERY = 5         # one block in five is finished early (2026-12-01): (participant number + block position) % 5 == 0
NO_STEER_ROUND = 2      # in every second participant (even number), iteration 2 of every block changes nothing
LIKERT = ("p1a_accuracy", "p1b_novelty", "p1c_diversity", "g1_goal_met", "p2a_control", "p2b_convergence",
          "p2d_correction_ease", "e1_easy_to_use", "e2_quick_understanding", "e3_capabilities",
          "x1_concepts_clear", "p5a_satisfaction")
TEXT_REQUESTS = ("dark gritty crime thrillers", "less violence, more romance", "more anime", "no horror please",
                 "fewer superhero movies", "please")  # the last finds nothing (no clause)


# ---- the fake recommender (--fake-recommender): the HTTP flow without torch or the models ---------------

def install_fakes():
    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {})
        sys.modules["torch"] = fake_torch

    class _Recommender:
        item_embeddings = None
        item_ids = None

        def load(self):
            return None

    mod = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    mod.get_sae_recommender = lambda model_id=None, **kw: _Recommender()
    mod.get_available_models = lambda: [{"id": "TopKSAE-1024", "name": "TopK SAE (1024)"}]
    sys.modules[mod.__name__] = mod


def patch_fakes():
    from server.plugins.steering.modalities.base import SteeringResult
    from server.plugins.steering.routes.steering import actions
    from server.plugins.steering.service import iteration_controller as ic
    from server.plugins.steering.service import session_controller as sc
    from server.plugins.utils import data_loading

    import pandas as pd

    ids = [100000 + i for i in range(5000)]

    class Loader:
        movie_index_to_id = {i: 100000 + i for i in range(5000)}
        movies_df_indexed = pd.DataFrame(
            {"title": ["Movie %d" % m for m in ids], "genres": ["Drama"] * len(ids)}, index=ids)

    counter = {"n": 0}

    def recs(loader=None, selected_movies=(), feature_adjustments=None, model_config=None, k=20, **kw):
        taken = {int(m) for m in selected_movies or ()}
        out = []
        while len(out) < k:
            counter["n"] += 1
            mid = 100000 + counter["n"] % 5000
            if mid in taken:
                continue
            taken.add(mid)
            out.append({"movie_idx": mid, "movie_id": mid, "title": "Movie %d" % mid, "url": "", "metadata": []})
        return {"recommendations": out, "debug": {}}

    # the registry's 668 ids; the stub's first screen = the first 16 the approach may offer (the study's slider pool
    # when it sets one, study_config.slider_pool_of; without one: cluster_0 .. cluster_15)
    from server.plugins.steering.study_config import slider_pool_of

    features = [{"id": "cluster_%d" % i, "label": "Concept %d" % i, "description": "", "movie_count": 10}
                for i in range(668)]
    clusters = {"cluster_map": {f["id"]: [i] for i, f in enumerate(features)},
                "clusters": [{"cluster_id": f["id"], "label": f["label"], "neuron_ids": [i], "support": 10}
                             for i, f in enumerate(features)]}

    # a single-unit study (slider_pool units_*): the real unit registry (tracked, torch-free); ids unit_<n>
    from server.plugins.steering.recommendation import semantic_registry
    from server.plugins.steering.study_config import slider_registry_of

    unit_features = [{"id": c["cluster_id"], "label": c["label"], "description": c["description"], "movie_count": 10}
                     for c in semantic_registry.load_unit_clusters()["clusters"]]

    def first_screen(selected_movies=None, conf=None, active_model_cfg=None, num_sliders=16):
        pool = slider_pool_of(conf, active_model_cfg)
        offered = unit_features if slider_registry_of(conf) == "unit" else features
        return [dict(f) for f in offered if pool is None or f["id"] in pool][:num_sliders]

    class Text:
        def apply(self, data, conf=None, active_model=None):
            words = [w for w in str(data.get("query", "")).replace(",", " ").split() if w not in ("please",)]
            meta = {"matched": len(words), "segments": [], "method": "text-bridge", "text_evidence": "text-bridge",
                    "display_only": True, "display_adjustments": {}, "text_bridge_shown": [],
                    "text_bridge": {"form": "kernel", "fake": True}}
            return SteeringResult(features=[], adjustments={}, metadata=meta)

    from server.plugins.steering.service import audit

    data_loading.load_ml_dataset = lambda *a, **kw: Loader()
    audit.load_ml_dataset = lambda *a, **kw: Loader()
    for mod in (sc, ic):
        mod.generate_steered_recommendations_for_model = recs
        mod.generate_steered_recommendations = lambda *a, **kw: recs(*a, **kw)["recommendations"]
    sc.select_slider_features = first_screen
    sc.load_semantic_clusters = lambda model_id=None, registry="concept": (
        semantic_registry.load_unit_clusters(model_id) if registry == "unit" else clusters)
    ic.load_ml_dataset = lambda *a, **kw: Loader()
    ic.update_elsa_seed_with_likes = lambda *a, **kw: None
    ic._with_text_vector = lambda params, conf, model_cfg, query, clauses=None: params
    ic.compute_updated_sliders = lambda current_features=None, **kw: current_features
    actions.get_modality_strategy = lambda name: Text()
    actions.update_elsa_seed_with_likes = lambda *a, **kw: None

    # condition C: the real click-step numerics (recommendation/example_step.py) on toy vectors for the fake catalogue
    import numpy as np

    from server.plugins.steering.modalities import examples
    from server.plugins.steering.recommendation import example_step, text_bridge

    rng = np.random.default_rng(11)
    items = rng.normal(size=(len(ids), 8))
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    atoms = rng.normal(size=(16, 8))
    art = types.SimpleNamespace(atoms=atoms / np.linalg.norm(atoms, axis=1, keepdims=True), atom_kind="decoder",
                                atom_ids=np.array(["unit_%d" % j for j in range(16)]),
                                atom_labels=np.array(["Concept %d" % j for j in range(16)]))
    index_of = {m: i for i, m in enumerate(ids)}
    centre = items.mean(axis=0)

    def fake_click_step(rounds, conf=None, active_model=None):
        out = example_step.block_step(rounds, items, index_of, centre, art, active_model.get("example_step") or {},
                                      0.264525)
        # the real naming of the bars (LatentRuntime._bars): the artifact's labels, or a unit study's registry names
        from server.plugins.steering.recommendation.latent_runtime import LatentRuntime
        from server.plugins.steering.study_config import slider_registry_of

        runtime = LatentRuntime.__new__(LatentRuntime)
        runtime.model_id = "TopKSAE-1024"
        runtime._bars(out, {"top_n": 5}, slider_registry_of(conf))
        out.update(atom_kind="fake-decoder", beta=2.15)
        return out

    examples.compute_example_step = fake_click_step


# ---- the generator -------------------------------------------------------------------------------------

def plan_participants(per_channel, seed, model_ids=("s", "t")):
    rng = random.Random(seed)
    dropouts = {n: d for n, d in DROPOUTS.items() if d != "block2-questionnaire" or len(model_ids) > 2}
    people = []
    for ci, channel in enumerate(("prolific", "direct")):
        for n in range(1, per_channel + 1):
            people.append({
                "key": "%s-%02d" % (channel[0], n),
                "channel": channel,
                "number": n,
                "pid": "".join(rng.choice("0123456789abcdef") for _ in range(24)) if channel == "prolific" else None,
                "session_id": "se%06d" % rng.randrange(10 ** 6) if channel == "prolific" else None,
                "dropout": dropouts.get(n),
                "two_tabs": n in TWO_TABS,
                "db_error": (ci, n) == DB_ERROR_AT,
            })
    finishers = [p for p in people if p["dropout"] is None]
    if len(model_ids) == 2:
        # exact shares among the participants who submit the final page
        for field, share in SHARES.items():
            k = int(round(share * len(finishers)))
            chosen = set(rng.sample(range(len(finishers)), k))
            for i, p in enumerate(finishers):
                p.setdefault("choose_s", {})[field] = i in chosen
    else:
        for p in finishers:  # a ranking of the conditions (best first) per criterion
            p["ranks"] = {f: rng.sample(list(model_ids), len(model_ids)) for f in RANK_FIELDS}
    for p in people:
        # how the participant selects (every fourth selects only on the final lists): the block's summary must report
        # the selection confirmed last, final list included (final_liked_count; check_simulation criterion 9)
        p["select"] = "final-only" if p["number"] % 4 == 1 else "every-list"
        p["likert"] = [{f: rng.randint(1, 7) for f in LIKERT} for _ in model_ids]
        p["attention"] = [rng.randint(1, 3) for _ in model_ids]  # everyone passes (1-3)
        p["elicitation"] = sorted(rng.sample(range(5000), 6))
    return people, len(finishers)


def early_round(p, pos, iterations):
    """The round (list number, 2 .. iterations) at which this participant finishes block ``pos`` early, or None. A
    deterministic share (one block in five, rounds 2 and 3 alternating) of the participants who finish the study, one
    tab at a time, so the check stays reproducible."""
    if p["dropout"] is not None or p["two_tabs"] or (p["number"] + pos) % EARLY_EVERY != 0:
        return None
    return 2 + (p["number"] % 2) if iterations >= 3 else 2


# ---- one participant ---------------------------------------------------------------------------------

class Sim:
    def __init__(self, app, guid, log):
        self.app, self.guid, self.log = app, guid, log
        self.actions = {}
        self.person = None  # the current participant's own step counts (qa/estimate_session_time.py reads them)
        # every slider screen of the slider blocks (the grid in the session) and every slider moved; the check
        # compares them with the study's slider pool
        self.sliders = {"screens": 0, "offered": set(), "moved": set()}

    def slider_screen(self, client):
        """The sliders on screen now (the session's grid), recorded as one screen."""
        with client.session_transaction() as s:
            shown = [str(f.get("id")) for f in s.get("current_features") or []]
        self.sliders["screens"] += 1
        self.sliders["offered"].update(shown)
        return shown

    def count(self, what, n=1):
        self.actions[what] = self.actions.get(what, 0) + n
        if self.person is not None:
            self.person[what] = self.person.get(what, 0) + n

    def post_json(self, client, url, body):
        r = client.post(url, data=json.dumps(body), content_type="application/json")
        if r.status_code >= 400:
            raise RuntimeError("%s -> %s %s" % (url, r.status_code, r.get_data(as_text=True)[:300]))
        return r.get_json(silent=True) or {}

    def get(self, client, url, ok=(200, 302)):
        r = client.get(url)
        if r.status_code not in ok:
            raise RuntimeError("GET %s -> %s %s" % (url, r.status_code, r.get_data(as_text=True)[:300]))
        return r

    def block(self, client, p, pos, conf, tab_b=None):
        """One block: goal, 3 rounds (round 1: steer at once; rounds 2 and 3: approve, steer; each ends with the next
        list), the final confirmation."""
        from server.plugins.steering.study_config import normalize_study_config  # noqa: F401

        with client.session_transaction() as s:
            order = list(s["approach_order"])
        model = conf["models"][order[pos]]
        r = client.post("/sae_steering/goal", data={"goal": "Goal of %s, block %d" % (p["key"], pos + 1)})
        if r.status_code not in (200, 302):
            raise RuntimeError("goal -> %s" % r.status_code)
        self.count("goal")
        self.get(client, "/sae_steering/steering")
        self.count("steering-page")
        sliders = model["steering_mode"] == "sliders"
        shown = self.slider_screen(client) if sliders else []
        iterations = int(conf.get("num_iterations", 3))
        first_query = ""
        selected = []  # the movies selected in the block so far (the page sends all of them with every request)

        def list_on_screen():
            with client.session_transaction() as s:
                return list((s.get("last_shown_movies_per_phase") or {}).get(str(pos)) or [])

        final_only = p.get("select") == "final-only"
        early = early_round(p, pos, iterations)
        for it in range(1, iterations + 1):
            # selections (2026-11-28): "every-list" selects the first movie of each list, "final-only" selects nothing
            # until the final list (the block's summary must still report that selection)
            # Round 1 shows the starting list (2026-12-01): no selection step, no confirmation; the panel is open.
            if it > 1:
                if not final_only:
                    selected.append(list_on_screen()[0])
                if final_only and early == it:
                    selected.append(list_on_screen()[1])  # a participant who selects only once selects on the list they finish with
                self.post_json(client, "/sae_steering/approve-preferences", {"liked_movies": list(selected)})
                self.count("approve")
                if early == it:
                    # "Finish with this list": the list on screen is the final list. A T participant with an even number
                    # has applied a request this round that is dropped (a change that was waiting).
                    waiting = 0
                    if model["steering_mode"] == "text" and p["number"] % 2 == 0:
                        self.post_json(client, "/sae_steering/parse-text-steering", {"query": TEXT_REQUESTS[0], "trigger": "enter"})
                        self.count("text-requests")
                        waiting = 1
                    res = self.post_json(client, "/sae_steering/finish-block-early", {
                        "pending_changes": bool(waiting), "pending_count": waiting})
                    if res.get("status") != "ok" or res.get("round") != it:
                        raise RuntimeError("finish-block-early -> %s" % res)
                    self.count("early-finish")
                    self.person.setdefault("early", {})[str(pos)] = {"round": it, "pending": bool(waiting)}
                    return True
            liked = list(selected)
            adjustments, marks = {}, []
            idle = p["number"] % 2 == 0 and it == NO_STEER_ROUND  # a round without any change
            changed = False
            if idle:
                pass
            elif sliders:
                moved = shown[(it + pos) % len(shown)]  # on screen (the stub without a pool: cluster_0 .. 15)
                adjustments = {moved: 0.5}
                self.sliders["moved"].add(moved)
                self.count("slider-steps")
                changed = True
            elif model["steering_mode"] == "examples":
                with client.session_transaction() as s:
                    on_screen = list((s.get("last_shown_movies_per_phase") or {}).get(str(pos)) or [])
                plan = [(1, 1), (-1, 4), (1, 2)] if it == 1 else [(-1, 3)]  # (direction, rank on screen)
                current = {}
                for direction, rank in plan:
                    movie = on_screen[rank - 1]
                    previous = current.get(movie, 0)
                    current[movie] = direction
                    marks = [{"movie_id": m, "direction": d} for m, d in current.items()]
                    res = self.post_json(client, "/sae_steering/example-mark", {
                        "movie_id": movie, "direction": direction, "previous": previous, "rank": rank,
                        "list_id": "recs-single", "trigger": "click", "marks": marks})
                    if res.get("status") != "ok":
                        raise RuntimeError("example-mark -> %s" % res)
                    self.count("example-marks")
                changed = True
            else:
                query = TEXT_REQUESTS[(p["number"] + it) % len(TEXT_REQUESTS)]
                if it == 1:
                    first_query = query
                elif it == 3 and p["number"] % 3 == 0 and first_query != "please":
                    query = first_query  # asking again: the same clauses once more (count 2)
                res = self.post_json(client, "/sae_steering/parse-text-steering", {"query": query, "trigger": "enter"})
                self.count("text-requests")
                if res.get("status") == "no-match":
                    self.count("text-no-match")
                else:
                    changed = True  # the requests of a block add up: even the same request again adds a step
            if model["steering_mode"] == "examples":
                self.count("c-requests")
            if not changed:
                self.count("no-steering-rounds")
            if tab_b is not None and it == 1:
                # the second tab logs a UI event and an autosave while the first asks for the next list
                done = []
                t = threading.Thread(target=lambda: done.append(self.post_json(
                    tab_b, "/sae_steering/log-ui-event", {"event_type": "ui-event", "action": "second-tab"})))
                t.start()
                answer = self.post_json(client, "/sae_steering/adjust-features", {
                    "adjustments": adjustments, "interaction_mode": "cumulative", "liked_movies": liked,
                    "preferences_approved": True, "excluded_movies": [], "suppressed_features": [],
                    "example_marks": marks})
                t.join()
                self.count("second-tab-ui-event")
            else:
                answer = self.post_json(client, "/sae_steering/adjust-features", {
                    "adjustments": adjustments, "interaction_mode": "cumulative", "liked_movies": liked,
                    "preferences_approved": True, "excluded_movies": [], "suppressed_features": [],
                    "example_marks": marks})
            if answer.get("status") != "success":
                raise RuntimeError("adjust-features -> %s" % answer.get("message"))
            if bool(answer.get("steering_changed")) != changed:
                raise RuntimeError("block %d round %d: the app says steering_changed=%s, the participant %s" % (
                    pos + 1, it, answer.get("steering_changed"), "changed something" if changed else "changed nothing"))
            if not changed and not answer.get("no_change_message"):
                raise RuntimeError("a round without change got no message")
            self.count("adjust")
            if sliders:
                shown = self.slider_screen(client)  # the grid after the new list
            if p["dropout"] == "block1-iteration" and pos == 0 and it == 2:
                return False
        selected.append(list_on_screen()[1 if final_only else 0])  # the final list: one more movie
        self.post_json(client, "/sae_steering/approve-preferences", {"liked_movies": list(selected), "final": True})
        self.count("approve")
        return True

    def questionnaire(self, client, p, pos):
        form = {"final_questionnaire_data": "final_questionnaire_data"}
        form.update({k: str(v) for k, v in p["likert"][pos].items()})
        form["p_attention_check"] = str(p["attention"][pos])
        r = client.post("/sae_steering/_advance-phase", data=form)
        if r.status_code not in (200, 302):
            raise RuntimeError("block questionnaire -> %s" % r.status_code)
        self.count("block-questionnaire")

    def run(self, p, conf, fail_once):
        client = self.app.test_client()
        params = "guid=%s" % self.guid
        if p["channel"] == "prolific":
            params += "&PROLIFIC_PID=%s&STUDY_ID=simstudy&SESSION_ID=%s" % (p["pid"], p["session_id"])
        out = {"key": p["key"], "channel": p["channel"], "completed": False, "steps": {}}
        self.person = out["steps"]
        self.get(client, "/sae_steering/join?" + params)
        self.get(client, "/sae_steering/study-intro")
        self.count("join")
        with client.session_transaction() as s:
            out["participation_id"] = s["participation_id"]
            out["participant_code"] = s.get("participant_code")
            out["approach_order"] = list(s.get("approach_order") or [])
            out["approach_labels"] = list(s.get("approach_labels") or [])
        if p["dropout"] == "consent":
            return out
        self.get(client, "/sae_steering/show-features?selectedMovies=" + ",".join(map(str, p["elicitation"])))
        self.count("elicitation")
        self.count("block-start")
        if p["dropout"] == "elicitation":
            return out
        tab_b = None
        if p["two_tabs"]:
            tab_b = self.app.test_client()
            cookie = client.get_cookie(self.app.config["SESSION_COOKIE_NAME"])
            tab_b.set_cookie(self.app.config["SESSION_COOKIE_NAME"], cookie.value)
        n_blocks = len(conf["models"])
        for pos in range(n_blocks):
            if p["db_error"] and pos == 0:
                fail_once["armed"] = True  # the goal-text INSERT fails once -> outbox
            if not self.block(client, p, pos, conf, tab_b if pos == 0 else None):
                return out
            self.get(client, "/sae_steering/next-phase")
            self.count("next-phase")
            self.questionnaire(client, p, pos)
            if pos < n_blocks - 1:
                self.count("block-start")  # posting a block's questionnaire starts the next block's run
            if (p["dropout"] == "block1-questionnaire" and pos == 0) or (
                    p["dropout"] == "block2-questionnaire" and pos == 1):
                return out
        self.get(client, "/sae_steering/finish-user-study")
        out["reached_final_page"] = True
        if p["dropout"] == "final-page":
            return out
        labels = out["approach_labels"]
        model_ids = [m["id"] for m in conf["models"]]
        label_of = {model_ids[i]: labels[i] for i in range(len(model_ids))}
        form = {"final_questionnaire_data": "final_questionnaire_data", "know_author": "no",
                "h_purpose_text": "simulated", "demo_age_band": "25-34", "demo_field": "cs_it",
                "demo_movie_familiarity": "4", "comment_text": ""}
        if n_blocks == 2:
            for field, s_chosen in p["choose_s"].items():
                form[field] = label_of["s"] if s_chosen else label_of["t"]
        else:  # rank the approaches: place 1..k under the participant's own labels
            for field, conds in p["ranks"].items():
                for place, cond in enumerate(conds, start=1):
                    form["%s_%s" % (field, label_of[cond])] = str(place)
        r = client.post("/sae_steering/_complete-study", data=form)
        if r.status_code not in (200, 302):
            raise RuntimeError("final page -> %s" % r.status_code)
        self.count("final-questionnaire")
        with client.session_transaction() as s:
            s["iteration"] = s.get("iteration", 3)
        page = client.get("/utils/finish").get_data(as_text=True)
        out["completed"] = True
        out["finish_redirect"] = PROLIFIC_CODE in page and "submissions/complete?cc=" in page
        out["finish_shows_code"] = bool(out["participant_code"]) and out["participant_code"] in page
        return out


# ---- the run -------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--per-channel", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fake-recommender", action="store_true")
    ap.add_argument("--config", default=str(STUDY_CONFIG), help="the study config (default: the two-way study)")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    if QA.resolve() not in out.parents:
        raise SystemExit("the simulation writes only under qa/ (got %s)" % out)
    if out.exists():
        shutil.rmtree(out)
    (out / "private").mkdir(parents=True)
    (out / "outbox").mkdir()
    db_path = out / "sim.sqlite"
    os.environ["DATABASE_URL"] = "sqlite:///%s" % db_path
    os.environ["SESSION_DATABASE_URL"] = "sqlite:///%s" % (out / "sim_sessions.sqlite")
    os.environ["EVENT_OUTBOX_PATH"] = str(out / "outbox" / "events.jsonl")
    os.environ.setdefault("APP_SECRET_KEY", "simulation")
    os.environ["BACKUP_INTERVAL_MINUTES"] = "0"
    sys.path.insert(0, str(REPO))
    if a.fake_recommender:
        install_fakes()

    from sqlalchemy import event as sa_event
    from sqlalchemy.exc import OperationalError

    from server.platform.app import create_app
    from server.platform.eventlog import export as export_mod
    from server.platform.eventlog import outbox
    from server.platform.eventlog.writer import replay_outbox
    from server.platform.persistence.base_models import User, UserStudy
    from server.platform.persistence.db import db

    app = create_app()
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["TESTING"] = True
    if a.fake_recommender:
        patch_fakes()
    assert Path(app.config["SQLALCHEMY_DATABASE_URI"].replace("sqlite:///", "")) == db_path, "not the test DB"

    conf = json.loads(Path(a.config).read_text(encoding="utf-8"))
    conf["prolific_code"] = PROLIFIC_CODE
    model_ids = [m["id"] for m in conf["models"]]
    people, n_completers = plan_participants(a.per_channel, a.seed, model_ids)
    t0 = time.time()
    with app.app_context():
        db.create_all()
        db.session.add(User(email="sim-admin@example.org", password="x", authenticated=True, admin=True))
        db.session.commit()
        admin = app.test_client()
        with admin.session_transaction() as s:
            s["_user_id"] = "sim-admin@example.org"
            s["_fresh"] = True
        r = admin.post("/create-user-study", data=json.dumps({"parent_plugin": "sae_steering", "config": conf}),
                       content_type="application/json")
        study = UserStudy.query.order_by(UserStudy.id.desc()).first()
        if study is None:
            raise SystemExit("create-user-study failed: %s %s" % (r.status_code, r.get_data(as_text=True)[:300]))
        guid = study.guid
        if not a.fake_recommender:
            admin.get("/sae_steering/initialize?guid=%s&continuation_url=/administration" % guid)
        study = UserStudy.query.filter_by(guid=guid).first()
        study.initialized, study.active = True, True
        db.session.commit()

        # the one injected database error: the next INSERT into study_event fails once while armed
        fail_once = {"armed": False, "fired": 0}

        def boom(conn, cursor, statement, *args):
            if fail_once["armed"] and statement.startswith("INSERT INTO study_event "):
                fail_once["armed"] = False
                fail_once["fired"] += 1
                raise OperationalError(statement, {}, Exception("simulated disk I/O error"))

        sa_event.listen(db.engine, "before_cursor_execute", boom)
        sim = Sim(app, guid, log=print)
        results, errors = [], []
        for p in people:
            try:
                results.append(sim.run(p, conf, fail_once))
            except Exception as exc:  # recorded and checked: the check fails on any error
                errors.append({"key": p["key"], "error": "%s: %s" % (type(exc).__name__, exc)})
                print("[sim] %s failed: %s" % (p["key"], exc), flush=True)
        sa_event.remove(db.engine, "before_cursor_execute", boom)
        backlog_before = outbox.backlog()
        replay = replay_outbox()

        from server.plugins.steering.service import completeness
        from server.plugins.steering.service.study_monitor import study_monitor

        rows = completeness.check_study(guid, recheck=True)
        monitor = study_monitor(guid)
        status = admin.get("/eventlog/admin/status/%s" % guid).get_json()
        files = export_mod.build_export(guid, id_map_path=str(out / "private" / "id_map.csv"))
        (out / "export.zip").write_bytes(export_mod.zip_bytes(files))

    by_key = {r["key"]: r for r in results}
    generator = {
        "seed": a.seed, "per_channel": a.per_channel, "fake_recommender": a.fake_recommender,
        "guid": guid, "prolific_code": PROLIFIC_CODE, "seconds": round(time.time() - t0, 1),
        "config": str(Path(a.config).resolve().relative_to(REPO)), "model_ids": model_ids,
        "num_iterations": int(conf.get("num_iterations", 3)),
        "shares": SHARES, "stage_of_dropout": STAGE_OF_DROPOUT, "n_finishers_planned": n_completers,
        "participants": [{**p, "result": by_key.get(p["key"])} for p in people],
        "actions": sim.actions, "errors": errors,
        "sliders": {"screens": sim.sliders["screens"], "offered": sorted(sim.sliders["offered"]),
                    "moved": sorted(sim.sliders["moved"])},
        "db_error": {"fired": fail_once["fired"], "outbox_backlog_before_replay": backlog_before, "replay": replay},
    }
    (out / "generator.json").write_text(json.dumps(generator, indent=1, default=str), encoding="utf-8")
    (out / "monitor.json").write_text(json.dumps(monitor, indent=1, default=str), encoding="utf-8")
    (out / "status.json").write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    (out / "completeness.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print("[sim] %d participants, %d errors, %.0f s; outputs in %s" % (len(people), len(errors), time.time() - t0, out))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
