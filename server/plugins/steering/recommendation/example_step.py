"""Condition C ("clicks"): a step built from movies marked "more like this" / "less like this". numpy only.

The thesis's one operation, applied to the marked movies instead of a concept's movies (THREEWAY.md):

    d_g  = mean_{i in g} e_i  -  mean_{all i} e_i              g = the movies marked "more" (s = +1) or "less" (s = -1)
    step = sum_g s_g * step_norm * unit(d_g)                    one request (one "Get Recommendations")
    h'   = h + sum over the block's requests of their steps     the marks accumulate like slider values

``e_i`` are the unit item embeddings the centroid step uses (``ShareSteering.items``), so a group of marked movies
moves the profile exactly as a slider moves it toward a concept's movies, by one full slider step (``step_norm``,
the same norm the text bridge gives each clause) whatever the number of marked movies. Each group is one
"clause": a request with both "more" and "less" marks moves the profile by two signed steps, as "more X, less Y"
does in the text condition.

The concepts the step moved are shown read-only, as in the text condition: the same sparse code (OMP over the SAE
decoder atoms of the text-bridge artifact, ``text_bridge.code_direction``). ``act`` says what acts: ``dense`` (the
default and the THREEWAY definition: ``d_g`` itself; the code only explains it, with a residual) or ``coded`` (the
code's direction ``D a``, as the text bridge does).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np

from .text_bridge import code_direction

ACT_CHOICES = ("dense", "coded")
DIRECTIONS = (1, -1)  # more like this, less like this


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


def round_step(marks, items: np.ndarray, index_of: Dict[int, int], centre: np.ndarray, art, cfg: dict,
               step_norm: float) -> dict:
    """One request's step and what is logged about it (per group: sign, movies, residual, code)."""
    act = cfg.get("act", "dense")
    if act not in ACT_CHOICES:
        raise ValueError("example_step.act must be one of %s, got %r" % (ACT_CHOICES, act))
    k, nonneg = int(cfg.get("k", 20)), bool(cfg.get("nonneg", False))
    step = np.zeros(items.shape[1], dtype=np.float64)
    groups, code = [], []
    for sign in DIRECTIONS:
        ids = [int(m["movie_id"]) for m in marks if int(m["direction"]) == sign]
        if not ids:
            continue
        rows = [index_of[m] for m in ids if m in index_of]
        group = {"sign": sign, "movie_ids": ids, "n_found": len(rows), "residual": None, "code": [],
                 "direction_norm": 0.0}
        groups.append(group)
        if not rows:
            continue
        d = np.asarray(items[rows], dtype=np.float64).mean(axis=0) - centre
        dn = float(np.linalg.norm(d))
        group["direction_norm"] = dn
        if dn <= 1e-12:
            continue
        dk, ck, rk = code_direction(art, d, k, nonneg, sign, unit_norm=None if act == "coded" else dn)
        applied = dk if act == "coded" else d
        an = float(np.linalg.norm(applied))
        if an > 1e-12:
            step += sign * float(step_norm) * applied / an
        group.update(residual=rk, code=ck)
        code += ck
    return {"step": step, "groups": groups, "code": code, "step_norm": float(np.linalg.norm(step)),
            "step_norm_group": float(step_norm), "act": act, "k": k, "nonneg": nonneg}


def block_step(rounds, items: np.ndarray, index_of: Dict[int, int], centre: np.ndarray, art, cfg: dict,
               step_norm: float) -> dict:
    """The block's accumulated step: the sum of its requests' steps (``rounds`` = the marks of each request in
    order); ``code`` = all requests' codes (the read-only bars merge them by label, as the text bridge does)."""
    total = np.zeros(items.shape[1], dtype=np.float64)
    per_round, code = [], []
    for marks in rounds or ():
        out = round_step(marks, items, index_of, centre, art, cfg, step_norm)
        total += out["step"]
        code += out["code"]
        per_round.append(out)
    return {"step": total, "rounds": per_round, "code": code, "step_norm": float(np.linalg.norm(total)),
            "step_norm_group": float(step_norm)}
