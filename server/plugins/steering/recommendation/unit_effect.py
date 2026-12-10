"""The record of what one steering action did to the participant's SAE reading (``debug.unit_effect``).

Every latent operator ranks by ``scores = items @ (h + delta_h)`` with ``delta_h = sigma * scale * (z' - z) @ W_d``
(``ShareSteering.scores``); for the study's step operators ``delta_h`` is the step itself. So the record is built from the
two vectors the ranker really used, ``h`` and ``delta_h``, and from the SAE's own reading of ``h`` and of ``h + delta_h``
(the encoder the runtime already uses for the participant's code, ``user_state``). It does NOT use ``z' - z``: for the
step operators that is the minimum-norm pseudo-inverse preimage of the step, dense over all units, an artefact of the
decoder and not a property of the participant.

numpy only, no file access, no model load; one extra encode per list. A failure never reaches the participant: the caller
gets ``{"error": "<type>: <message>"}`` instead of the record (``safe_unit_effect``).
"""

from __future__ import annotations

import base64
import json
from typing import Dict, List, Optional

import numpy as np

VERSION = 1
TOP_UNITS = 20  # units that gained / lost most, each
TOP_CONCEPTS = 10  # concepts that gained / lost most, each
STEP_OPERATORS = ("latent-centroid", "latent-encoder", "latent-feature")  # the operators that add text and clicks as a step
_EPS = 1e-9  # a difference below this is no difference (float32 noise of the decoder round trip is ~1e-7)


def f32_b64(vector) -> str:
    """A vector as little-endian float32, base64 (``np.frombuffer(base64.b64decode(s), '<f4')`` reads it back)."""
    return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode("ascii")


def _active(z: np.ndarray) -> List[list]:
    """The active units of a code as [unit, value], by unit id."""
    idx = np.flatnonzero(z)
    return [[int(i), round(float(z[i]), 6)] for i in idx]


def _unit_row(u: int, z0, z1, concept_of: Dict[int, str], labels: dict) -> dict:
    concept = concept_of.get(int(u))
    return {
        "unit": int(u),
        "concept": concept,
        "label": labels.get(concept) if concept is not None else None,
        "before": round(float(z0[u]), 6),
        "after": round(float(z1[u]), 6),
        "diff": round(float(z1[u] - z0[u]), 6),
    }


def unit_effect(steering, labels: Optional[dict], state, z_new, *, operator: str, moved_share: float) -> dict:
    """The record of one list: ``state`` is the participant's ``UserState`` (h, sigma, scale, z), ``z_new`` the edited
    code the ranker decoded. Pure: nothing it is given is changed."""
    labels = labels or {}
    h = np.asarray(state.h, dtype=np.float64)
    z0 = np.asarray(state.z, dtype=np.float64)
    # exactly what scores() adds to h; zero (and the very same z) when nothing steered
    delta = np.zeros_like(h) if z_new is state.z else (
        float(state.sigma) * float(state.scale) * ((np.asarray(z_new, dtype=np.float64) - z0) @ steering.decoder_w)
    )
    step_zero = not bool(np.any(delta))
    z1 = z0 if step_zero else np.asarray(steering.user_state(h + delta).z, dtype=np.float64)
    diff = z1 - z0
    changed = np.flatnonzero(np.abs(diff) > _EPS)
    concept_of = steering.neuron_to_cluster
    gained = [int(u) for u in changed[np.argsort(-diff[changed], kind="stable")] if diff[u] > 0][:TOP_UNITS]
    lost = [int(u) for u in changed[np.argsort(diff[changed], kind="stable")] if diff[u] < 0][:TOP_UNITS]
    per_concept: Dict[str, float] = {}
    for u in changed:
        c = concept_of.get(int(u))
        per_concept[c if c is not None else ""] = per_concept.get(c if c is not None else "", 0.0) + float(diff[u])
    rows = [(c, v) for c, v in per_concept.items() if abs(v) > _EPS]

    def concept_row(c, v):
        return {"concept": c or None, "label": labels.get(c) if c else None, "diff": round(v, 6)}

    up = sorted((r for r in rows if r[1] > 0), key=lambda r: -r[1])[:TOP_CONCEPTS]
    down = sorted((r for r in rows if r[1] < 0), key=lambda r: r[1])[:TOP_CONCEPTS]
    h_norm = float(np.linalg.norm(h))
    d_norm = float(np.linalg.norm(delta))
    return {
        "version": VERSION,
        "operator": operator,
        "scores_from": "h + delta_h",
        "dim": int(h.shape[0]),
        "n_units": int(z0.shape[0]),
        "k": int(steering.k),
        "step_zero": step_zero,
        "h_f32_b64": f32_b64(h),
        "delta_h_f32_b64": f32_b64(delta),
        "norms": {
            "h": round(h_norm, 6),
            "delta_h": round(d_norm, 6),
            "ratio": round(d_norm / max(h_norm, 1e-12), 6),
            "moved_share": round(float(moved_share), 6),
        },
        "z_before": _active(z0),
        "z_after": _active(z1),
        "gained": [_unit_row(u, z0, z1, concept_of, labels) for u in gained],
        "lost": [_unit_row(u, z0, z1, concept_of, labels) for u in lost],
        "n_became_active": int(np.sum((z0 == 0) & (z1 != 0))),
        "n_became_inactive": int(np.sum((z0 != 0) & (z1 == 0))),
        "by_concept": {"up": [concept_row(*r) for r in up], "down": [concept_row(*r) for r in down]},
    }


def safe_unit_effect(*args, **kwargs) -> dict:
    """``unit_effect``, or ``{"error": "<type>: <message>"}``: the list must come back as before whatever happens here."""
    try:
        record = unit_effect(*args, **kwargs)
        json.dumps(record, allow_nan=False)  # the event log refuses NaN; a record it would refuse is an error record
        return record
    except Exception as exc:  # noqa: BLE001 - nothing here may reach the participant
        print(f"[unit_effect] not recorded: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def with_context(effect, text, identity) -> Optional[dict]:
    """The runtime's record plus what only the caller knows: ``text`` (``text_acting`` of the request, or None) and
    ``identity`` (a function returning the identity of the files, which must not block). None when the runtime gave no
    record; an error record stays as it is. Never raises."""
    if not isinstance(effect, dict):
        return None
    if "error" in effect:
        return effect
    effect = dict(effect)
    try:
        effect["identity"] = identity()
    except Exception as exc:  # noqa: BLE001 - the list must come back as before
        print(f"[unit_effect] identity not added: {type(exc).__name__}: {exc}")
        effect["identity"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    if text is not None and effect.get("operator") in STEP_OPERATORS:  # the others ignore text_vector: nothing acted
        effect["text"] = text
    return effect


def text_acting(out: dict) -> Optional[dict]:
    """What the text bridge acted with, from ``text_bridge()``'s result, without a word of the participant's text: the
    code of ALL clauses in force (unit and signed coefficient, counts applied, summed per unit), and per clause its sign
    and count. None when the result carries no code (design A, text-centroid)."""
    if not isinstance(out, dict) or "code" not in out:
        return None
    net: Dict[object, float] = {}
    for c in out.get("code") or []:
        atom = c.get("atom_id")
        net[atom] = net.get(atom, 0.0) + float(c.get("coef", 0.0))
    step_norm = out.get("step_norm_clause")
    return {
        "atom_kind": out.get("atom_kind"),
        "step_norm": round(float(step_norm), 6) if isinstance(step_norm, (int, float)) else None,
        "code": [[_atom(a), round(v, 6)] for a, v in net.items()],
        "clauses": [[int(c.get("sign", 0)), int(c.get("count", 1))] for c in out.get("clauses") or []],
    }


def _atom(atom_id):
    """``unit_17`` -> 17 (the decoder atoms of the study's artefact are the SAE units); anything else stays as it is."""
    text = str(atom_id)
    return int(text[5:]) if text.startswith("unit_") and text[5:].isdigit() else atom_id


def without_unit_effect(debug):
    """``debug`` as the browser may see it: a copy without ``unit_effect`` (also inside ``model_a`` / ``model_b``). The
    original, which the audit stores, is left as it is."""
    if not isinstance(debug, dict):
        return debug
    out = {k: without_unit_effect(v) if k in ("model_a", "model_b") else v for k, v in debug.items() if k != "unit_effect"}
    return out


DICTIONARY = [
    "## The unit-effect record (`debug.unit_effect`)",
    "",
    "Written with every recommended list of every interface (the first list of a block too), inside the `debug` of the",
    "`recommendations-shown` event and of `sae_recommendation_set.debug_payload`. It is never sent to the browser. A list",
    "whose record could not be built carries `{\"error\": \"<type>: <message>\"}` instead; lists from before this record existed",
    "carry nothing (the dashboard says `not recorded`).",
    "",
    "What the record describes. Every latent operator ranks by `scores = items @ (h + delta_h)`, where `h` is the participant's",
    "ELSA user vector before the step and `delta_h` the step that acted (sliders, text and clicks added together, after the",
    "sliders' clipping to +-1; the study is cumulative, so it is the whole block's step so far, not only this round's). `z_before` is the SAE's reading (TopK code, `k` active units) of `h`, `z_after` its reading of",
    "`h + delta_h`, with the encoder of `user_state`. All summaries below compare these two readings. They are not the operator's",
    "internal code change `z' - z`: for the step operators that is the minimum-norm preimage of the step, dense over all units.",
    "",
    "| Field | Meaning |",
    "|---|---|",
    "| `version`, `operator` | Record version (1) and the operator that ranked the list (the study uses `latent-centroid`). |",
    "| `scores_from` | Always `h + delta_h`: the scores of the list are `items @ (h + delta_h)` for every operator. |",
    "| `dim`, `n_units`, `k` | Size of `h` (512), number of SAE units (1,024), active units per code. |",
    "| `step_zero` | True when nothing steered this list (the first list of a block, or right after a reset): `delta_h` is zero and `z_after` equals `z_before`. |",
    "| `h_f32_b64`, `delta_h_f32_b64` | `h` and `delta_h` as little-endian float32, base64: `np.frombuffer(base64.b64decode(s), '<f4')`. `h` is the seed as the ranker read it (float32), `delta_h` is rounded from float64 to float32 (relative error about 6e-8). |",
    "| `norms` | `h`, `delta_h` (L2), `ratio` = norm of delta_h divided by norm of h, and the existing `moved_share`. For `latent-centroid` and `latent-encoder` ratio and `moved_share` agree; for `latent-share` and `latent-additive` `moved_share` is a different quantity (share of the profile moved). |",
    "| `z_before`, `z_after` | The active units of the two readings as `[unit, value]` (unit = SAE unit index 0..1023). |",
    "| `gained`, `lost` | At most 20 units whose value rose / fell most from `z_before` to `z_after` (the TopK code is standardised, so every active unit's value drifts a little when the step changes the standard deviation of `h + delta_h`; for a small step the lists hold this rescaling of units that stayed active, and `n_became_active` / `n_became_inactive` carry the discrete part): `unit`, `concept` (id of the slider concept that holds the unit, null for a unit in none), `label`, `before`, `after`, `diff`. |",
    "| `n_became_active`, `n_became_inactive` | Units that were 0 before and not after, and the reverse. |",
    "| `by_concept` | `up` / `down`: the difference summed over the units of each concept (no unit is in two concepts), at most 10 each: `concept`, `label`, `diff`. Units that are in no concept are summed into one row with `concept` and `label` null. |",
    "| `identity` | What produced the numbers (see below); `{\"status\": \"pending\"}` while the process is still hashing the files. |",
    "| `text` | Text interface only: `atom_kind`; `step_norm` (the length of one clause's full step); `code` = `[unit, coefficient]` of ALL clauses in force when the list was requested (signed, counts applied, summed per unit; the decoder atoms of the study's artefact are SAE units); `clauses` = `[sign, count]` per clause in force. The text step that acted is `step_norm * sum(coef * decoder_atom(unit))`, whose per-clause normalisation is already inside `coef`. Only for the step operators (`latent-centroid`, `latent-encoder`); the others ignore text. No word of the participant's text. |",
    "",
    "Sliders: the concept values that acted, after clipping to +-1, are the existing `latent_*_cluster_values` of the same `debug` (rounded to 4 decimals);",
    "they are the mean of the stored per-unit values of each concept divided by 2.0 and then clipped, so a concept pushed to 0.6 twice",
    "acts as 1.0 although its stored per-unit values say 2.4. Clicks: the step of the block is in `delta_h_f32_b64`.",
    "",
    "Recomputing a list. `scores = items_normalised @ (h + delta_h)` with the unit-norm rows of the ELSA item embeddings named by",
    "`identity`; `z_after = encode(h + delta_h)` with the checkpoint named by `identity` (centre `h + delta_h`, divide by its std (ddof 1) plus 1e-7,",
    "ReLU of `(x - decoder_b) @ encoder_w + encoder_b`, keep the `k` largest). With no steering `delta_h` is zero.",
    "",
    "The `identity` object: `app` (`commit`, `branch`: HEAD of the application read from its `.git`, NOT the state of the working files; `code`: SHA-256 over the application's `server/**/*.py` as they were when the process hashed them, which names the code that ran also when it differs from the commit: compute it on a clean checkout of `commit` with `qa/code_hash.py` and compare),",
    "`files` (per role: `file` the name the application opens, `resolved` / `resolved_dir` the name and directory of the file a link points to, `size`, `sha256`; `status`: `missing` when absent; the concept Gram matrix of the slider suggestions is among them as `concept_gram:*`; a failed hashing is retried after a minute),",
    "`sentence_encoder` (`name`; `revision` null: the code loads the encoder by name and pins no revision) and `libraries` (installed versions, read from package metadata).",
    "The export's `manifest.json` carries the same object under `app_identity`, hashed by the process that wrote the export.",
]
