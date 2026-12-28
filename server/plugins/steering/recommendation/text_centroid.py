"""Design A of the thesis: the request picks example movies (``text_evidence = "text-centroid"``,
docs/equations.md §16). numpy only.

A request is split into signed phrases by the parser the grounded text already uses (cue words give
the sign, intensity words the strength). Each phrase is embedded with the app's sentence encoder and
centred on a neutral embedding; it is matched against a precomputed per-movie matrix of text
(review or document) embeddings. The top-k movies give the phrase's vector

    d(q) = sum_{i in N_k(q)} w_i e_i / sum w_i  -  mean_i e_i,

the same form as the slider centroid step's delta_c (``ShareSteering.centroids``), but with the
sentence choosing the examples instead of a concept. The request's vector is sum_p sigma_p s_p d(q_p)
and the step is h' = h + beta * (that). The vector is read back onto the concepts,
v_c = <delta_c, d> / ||delta_c||^2, so the participant sees which sliders it moved.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .latent_steering import (
    _NEGATIVE_CUES,
    _POSITIVE_CUES,
    _TOKEN_RE,
    _verb_love_as_cue,
    parse_request,
    read_intensity,
    snap_to_slider_grid,
)

ARTIFACT_BUILDER = "bench-taste/build_text_centroid_artifact.py"


def artifact_path(data_dir: str, encoder: str) -> str:
    """data/text_centroid_<encoder>.npz (the encoder's last path part)."""
    return os.path.join(data_dir, f"text_centroid_{(encoder or '').split('/')[-1]}.npz")


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclass
class TextCentroidArtifact:
    """Movie ids, normalised per-movie text vectors, the neutral embedding, the source tag."""

    movie_ids: np.ndarray  # (n,) int
    vectors: np.ndarray  # (n, d) unit rows
    neutral: np.ndarray  # (d,) query-side centre
    source: str  # "reviews" | "doc"
    encoder: str

    @classmethod
    def load(cls, path: str) -> "TextCentroidArtifact":
        with np.load(path) as d:
            return cls(
                movie_ids=np.asarray(d["movie_ids"], dtype=np.int64),
                vectors=np.asarray(d["vectors"], dtype=np.float32),
                neutral=np.asarray(d["neutral"], dtype=np.float32),
                source=str(d["source"]),
                encoder=str(d["encoder"]),
            )

    def save(self, path: str) -> None:
        np.savez(
            path,
            movie_ids=self.movie_ids,
            vectors=self.vectors,
            neutral=self.neutral,
            source=np.array(self.source),
            encoder=np.array(self.encoder),
        )


def parse_phrases(text: str, stoplist: Sequence[str] = ()) -> List[dict]:
    """Request -> signed, strength-scaled phrases to embed (the grounded text's parser, no titles).

    Each item: ``phrase`` (the clause), ``query`` (what is embedded: the clause without cue,
    intensity and stoplist words), ``sign`` (+1/-1), ``intensity`` (0.5 / 1) and
    ``negated`` ("no ... at all"). A clause with no content word left is dropped."""
    stop = {str(w).lower() for w in stoplist}
    out = []
    for clause, sign in parse_request(text):
        clean, mult, negated = read_intensity(clause)
        if negated:
            sign = -1
        words = [
            w
            for w in _TOKEN_RE.findall(_verb_love_as_cue(clean).lower())
            if w not in _NEGATIVE_CUES and w not in _POSITIVE_CUES and w not in stop
        ]
        if not words:
            continue
        out.append(
            {
                "phrase": clause,
                "query": " ".join(words),
                "sign": int(sign),
                "intensity": float(mult),
                "negated": bool(negated),
            }
        )
    return out


def top_k_movies(
    query_embedding: np.ndarray,
    artifact: TextCentroidArtifact,
    k: int,
    weights: str = "uniform",
    tau: float = 0.05,
):
    """The phrase's examples: (rows into the artifact, weights summing to 1, cosines).

    The query is centred on the neutral embedding and normalised; the rows are the k movies
    with the largest cosine (ties by index, so the result is deterministic)."""
    q = np.asarray(query_embedding, dtype=np.float64) - artifact.neutral
    q = _unit(q)
    cos = artifact.vectors.astype(np.float64) @ q
    k = max(1, min(int(k), len(cos)))
    rows = np.lexsort((np.arange(len(cos)), -cos))[:k]
    if weights == "softmax":
        z = cos[rows] / float(tau)
        w = np.exp(z - z.max())
    else:
        w = np.ones(len(rows))
    return rows, w / w.sum(), cos[rows]


def phrase_vector(
    query_embedding: np.ndarray,
    artifact: TextCentroidArtifact,
    item_rows: np.ndarray,
    items: np.ndarray,
    cfg: dict,
):
    """d(q) in ELSA space and its evidence. ``item_rows[j]`` is the catalogue row of the artifact's
    movie j (-1: not in the catalogue, never chosen); ``items`` the unit ELSA item embeddings."""
    usable = np.flatnonzero(item_rows >= 0)
    sub = TextCentroidArtifact(
        artifact.movie_ids[usable], artifact.vectors[usable], artifact.neutral,
        artifact.source, artifact.encoder,
    )
    rows, w, cos = top_k_movies(
        query_embedding, sub, cfg["k"], cfg.get("weights", "uniform"), cfg.get("softmax_tau", 0.05)
    )
    catalogue_rows = item_rows[usable[rows]]
    d = w @ np.asarray(items[catalogue_rows], dtype=np.float64) - items.mean(axis=0)
    return d, catalogue_rows, w, cos


def request_vector(
    text: str,
    embed: Callable[[str], np.ndarray],
    artifact: TextCentroidArtifact,
    item_rows: np.ndarray,
    items: np.ndarray,
    cfg: dict,
) -> dict:
    """The request's steering vector sum_p sigma_p s_p d(q_p) (unscaled: the step multiplies by beta)
    and per phrase its evidence (catalogue rows, in rank order) and coefficient."""
    vector = np.zeros(items.shape[1], dtype=np.float64)
    phrases = []
    for p in parse_phrases(text, cfg.get("stoplist", ())):
        d, rows, w, cos = phrase_vector(embed(p["query"]), artifact, item_rows, items, cfg)
        coef = p["sign"] * p["intensity"]
        vector += coef * d
        phrases.append(
            {**p, "coef": coef, "vector": d, "rows": [int(r) for r in rows], "weights": w, "cosines": cos}
        )
    return {"vector": vector, "phrases": phrases}


def read_back(
    vector: np.ndarray,
    centroids: np.ndarray,
    centroid_ids: Sequence[str],
    top: int = 5,
) -> dict:
    """The vector read onto the concepts: v_c = <delta_c, d> / ||delta_c||^2 (the least-squares
    coefficient of d on delta_c), clipped to [-1, 1] and snapped to the slider grid. Returns the
    ``top`` concepts by |v| (zeros dropped) as ``values`` and ``fidelity``, the cosine of d and
    sum_c v_c delta_c over the shown concepts (0 if d is 0)."""
    d = np.asarray(vector, dtype=np.float64)
    c = np.asarray(centroids, dtype=np.float64)
    v = (c @ d) / np.maximum((c * c).sum(axis=1), 1e-12)
    v = np.array([snap_to_slider_grid(x) for x in v])
    order = [j for j in np.argsort(-np.abs(v), kind="stable")[: int(top)] if v[j] != 0.0]
    values = {str(centroid_ids[j]): float(v[j]) for j in order}
    approx = sum((values[str(centroid_ids[j])] * c[j] for j in order), np.zeros_like(d))
    denom = np.linalg.norm(d) * np.linalg.norm(approx)
    fidelity = float(d @ approx / denom) if denom > 1e-12 else 0.0
    return {"values": values, "fidelity": fidelity}


def check_artifact(
    artifact: TextCentroidArtifact, encoder: Optional[str], item_ids: Sequence[int]
) -> np.ndarray:
    """Validate against the server and return ``item_rows`` (artifact movie -> catalogue row, -1 if
    absent). Refuses an artifact built with another encoder or sharing no movie with the catalogue."""
    if artifact.encoder != (encoder or ""):
        raise ValueError(
            f"the text-centroid artifact was built with {artifact.encoder}, "
            f"but STEERING_TEXT_ENCODER is {encoder}"
        )
    index_of: Dict[int, int] = {int(m): i for i, m in enumerate(item_ids)}
    rows = np.array([index_of.get(int(m), -1) for m in artifact.movie_ids], dtype=np.int64)
    if not (rows >= 0).any():
        raise ValueError(f"no movie of the text-centroid artifact is in the catalogue; rebuild it with {ARTIFACT_BUILDER}")
    return rows
