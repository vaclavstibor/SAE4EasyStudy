"""Condition C ("clicks"): a step built from movies marked "more like this" / "less like this". numpy only.

The thesis's one operation (a difference of means), applied to the marked movies (THREEWAY.md and the orchestrator's
rule of 2026-11-26). For one request with P = the movies marked "more" and N = those marked "less":

    d = mean_P e - mean_N e          if both are marked
    d = mean_P e - mean_all e        if only "more"
    d = mean_all e - mean_N e        if only "less"
    no step                          if nothing is marked
    step = step_norm * unit(d)       one full slider step per request, added to the user vector
    h'   = h + the sum of the block's request steps     (earlier requests keep acting, like slider values)

``e_i`` are the unit item embeddings of the centroid step (``ShareSteering.items``) and "all" is the catalogue, so a
request moves the profile exactly as one full slider moves it toward a concept's movies, whatever the number of
marks; ``step_norm`` is the norm the text bridge gives a clause (one full slider step).

The read-only bars are the text bridge's sparse code (``text_bridge.code_direction``: OMP over the artifact's SAE
decoder atoms, the frozen k and sign rule) applied to each request's direction; the knobs are selectable in the
config (``example_step``: k, nonneg, dictionary, top_n) so they can follow T if its method changes. ``act`` says what
acts: ``dense`` (the default: d itself; the code only explains it, with a residual) or ``coded`` (the code's
direction, as the text bridge applies it).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np

from .text_bridge import code_direction, informative, typical_norm

ACT_CHOICES = ("dense", "coded")


def clean_marks(raw: Iterable, allowed: Optional[Iterable[int]] = None) -> List[dict]:
    """The round's marks as ``[{"movie_id", "direction"}]``: direction +1 (more) or -1 (less), one mark per
    movie (the last one wins; 0 removes a mark), only movies in ``allowed`` (the list on screen) when given."""
    allowed_set = None if allowed is None else {int(m) for m in allowed}
    latest: Dict[int, int] = {}
    for item in raw or ():
        try:
            movie_id = int(item.get("movie_id"))
            direction = int(item.get("direction"))
        except (AttributeError, TypeError, ValueError):
            continue
        if direction not in (1, -1, 0):
            continue
        if allowed_set is not None and movie_id not in allowed_set:
            continue
        latest.pop(movie_id, None)  # re-insert: the order of the last mark is kept
        latest[movie_id] = direction
    return [{"movie_id": m, "direction": d} for m, d in latest.items() if d != 0]


def request_direction(marks, items: np.ndarray, index_of: Dict[int, int], centre: np.ndarray):
    """``(d, kind, more_ids, less_ids, n_more, n_less)`` for one request (the rule in the module docstring); ``d`` is
    None when no marked movie is in the catalogue. ``kind``: more-minus-less, more-minus-all, all-minus-less, none."""
    more = [int(m["movie_id"]) for m in marks or () if int(m["direction"]) == 1]
    less = [int(m["movie_id"]) for m in marks or () if int(m["direction"]) == -1]
    p_rows = [index_of[m] for m in more if m in index_of]
    n_rows = [index_of[m] for m in less if m in index_of]
    mean = lambda rows: np.asarray(items[rows], dtype=np.float64).mean(axis=0)  # noqa: E731
    if p_rows and n_rows:
        d, kind = mean(p_rows) - mean(n_rows), "more-minus-less"
    elif p_rows:
        d, kind = mean(p_rows) - centre, "more-minus-all"
    elif n_rows:
        d, kind = centre - mean(n_rows), "all-minus-less"
    else:
        d, kind = None, "none"
    return d, kind, more, less, len(p_rows), len(n_rows)


def round_step(marks, items: np.ndarray, index_of: Dict[int, int], centre: np.ndarray, art, cfg: dict,
               step_norm: float) -> dict:
    """One request's step and what is logged about it (the marked movies, the kind of difference, the code)."""
    act = cfg.get("act", "dense")
    if act not in ACT_CHOICES:
        raise ValueError("example_step.act must be one of %s, got %r" % (ACT_CHOICES, act))
    dictionary = cfg.get("dictionary")
    if dictionary and dictionary != art.atom_kind:
        raise ValueError("example_step.dictionary is %r, but the artifact's atoms are %r" % (dictionary, art.atom_kind))
    k, nonneg = int(cfg.get("k", 20)), bool(cfg.get("nonneg", False))
    step = np.zeros(items.shape[1], dtype=np.float64)
    d, kind, more, less, n_more, n_less = request_direction(marks, items, index_of, centre)
    out = {"more_movie_ids": more, "less_movie_ids": less, "n_more_found": n_more, "n_less_found": n_less,
           "kind": kind, "direction_norm": 0.0, "residual": None, "code": [], "act": act, "k": k, "nonneg": nonneg,
           "step_norm_group": float(step_norm)}
    dn = float(np.linalg.norm(d)) if d is not None else 0.0
    # relative guard (text_bridge.REL_TOL): d is judged against the item vectors it is a difference of means of
    if informative(dn, typical_norm(items)):
        dk, code, residual = code_direction(art, d, k, nonneg, 1, unit_norm=None if act == "coded" else dn)
        applied = dk if act == "coded" else d
        an = float(np.linalg.norm(applied))
        if informative(an, dn):  # the coded direction against d
            step = float(step_norm) * applied / an
        out.update(direction_norm=dn, residual=residual, code=code)
    out.update(step=step, step_norm=float(np.linalg.norm(step)))
    return out


def block_step(rounds, items: np.ndarray, index_of: Dict[int, int], centre: np.ndarray, art, cfg: dict,
               step_norm: float) -> dict:
    """The block's step from its requests (``rounds`` = the marks of each request in order); ``code`` = all requests'
    codes (the read-only bars merge them by label, as the text bridge merges its clauses), so the bars show what acts.

    Default: the sum of the requests' steps, so every request adds a full ``step_norm``.
    ``cfg["step_per_action"]``: ONE step from the state, as sliders and text build theirs: all requests in force give
    one step of length ``step_norm`` along the unit vector of the sum of their unit directions. With one request the
    two rules give the same step. A sum that cancels (relative guard) gives no step and no bars; the bars are scaled
    by the same factor as the step (``action_scale``)."""
    per_action = bool(cfg.get("step_per_action"))
    total = np.zeros(items.shape[1], dtype=np.float64)
    per_round, code = [], []
    for marks in rounds or ():
        out = round_step(marks, items, index_of, centre, art, cfg, step_norm)
        total += out["step"]
        code += out["code"]
        per_round.append(out)
    action_scale = 1.0
    if per_action:
        in_force = sum(1 for o in per_round if o["step_norm"] > 0)  # requests that gave a step (each of length step_norm)
        tn = float(np.linalg.norm(total))
        if in_force and float(step_norm) > 0 and informative(tn, in_force * float(step_norm)):
            action_scale = float(step_norm) / tn
            total = total * action_scale
        else:
            action_scale, total = 0.0, np.zeros_like(total)
        code = [{**c, "coef": c["coef"] * action_scale, "coef_raw": c["coef_raw"] * action_scale}
                for c in code] if action_scale else []
    return {"step": total, "rounds": per_round, "code": code, "step_norm": float(np.linalg.norm(total)),
            "step_norm_group": float(step_norm), "step_per_action": per_action, "action_scale": action_scale}
