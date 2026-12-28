"""Latent share steering over SAE concepts (no post-hoc reranking).

Three pieces share one representation -- the user's SAE code read as a
distribution over concepts:

1. ``ShareSteering``: the steering operator and decoder.  A user code z >= 0
   with mass m = |z|_1 is read as concept shares z / m.  Every control is a
   signed step s of the profile mass towards a concept's pattern p:
   z' = (1 - A) z + m * sum s p, A = sum of the positive steps.  A positive
   step is exactly the Knots-to-Knobs convex combination; a negative step
   moves the same amount of mass away from the concept.  The edit is decoded
   with the reconstruction error kept, so an empty edit returns the ELSA
   ranking exactly.  ``edit_additive_from_cluster_values`` is the plain
   additive edit z' = z + beta * sum v p (``latent-additive``, Section 12),
   decoded the same way.
2. ``TextGrounder``: free text -> concept contrast, grounded in the movies
   the words describe (TF-IDF over user tags and genres): their mean concept
   activation minus the catalogue mean.  Optionally ``TextConceptMap`` does
   the same densely, from a sentence encoder's space onto the concepts:
   ``PrototypeConceptMap`` (cosine to each concept's activation-weighted mean
   document), ``TextConceptMap`` (one ridge map), ``WordConceptMap`` (the
   encoder finds the tag terms a phrase means, their tag contrasts give the
   meaning), ``FusionConceptMap`` (documents and words together; the
   default in the app) or ``EvidenceConceptMap`` (the text evidence T0-T2 of
   the thesis, Chapter 6: concept names, metadata and reviews of each
   concept's supporting movies, read from a prebuilt artifact).  Every
   phrase also names its evidence: the movies, and with the word map the
   terms, it was read as.  "more X" steps towards the concepts
   most specific to X, "less X" away from the concepts X is made of.  Exact
   concept labels and "like <title>" references resolve directly.
3. ``SuggestionEngine``: personalised steering suggestions from the
   elicitation profile -- concepts to explore (EASE over the dataset users'
   concept shares, i.e. collaborative filtering over SAE concepts instead of
   items) and dominant concepts to trim -- each kept only if movies carrying
   the concept visibly enter (or leave) the top-N.

See docs/equations.md, Sections 11, 12 and 14.
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import os
import re
import threading
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Positive steps form a convex combination; this cap only keeps a sliver of
# the original profile when many raises are combined (their sum would
# otherwise reach 1). Steps away are bounded by the profile's own mass.

_EMBED_LOCK = threading.RLock()  # see TextGrounder._embed

MAX_TOTAL_RAISE = 0.95
#: A feature direction whose norm is below this share of the total weight of its inputs is treated as no direction.
FEATURE_REL_TOL = 1e-6
MAX_TOTAL_LOWER = 1.0

# Concepts one text phrase spreads its step over. Adding X needs the concepts
# most *specific* to X (largest standardised contrast); removing X needs the
# concepts X is *made of* (largest contrast mass), because the collaborative
# neighbourhood brings X back through any concept left untouched
# (docs/equations.md §11.3).
TEXT_RAISE_CONCEPTS = 3
TEXT_LOWER_CONCEPTS = 10


# ---------------------------------------------------------------------------
# 1. Steering operator + decoder
# ---------------------------------------------------------------------------


@dataclass
class UserState:
    """Everything needed to decode an edit for one user."""

    h: np.ndarray  # dense ELSA user representation (seed)
    sigma: float  # std used by the SAE input standardisation
    scale: float  # |x| / |D(z)|: the cosine-trained decoder has no fixed scale
    z: np.ndarray  # SAE code (non-negative, k-sparse)


class ShareSteering:
    def __init__(
        self,
        item_embeddings: np.ndarray,
        encoder_w: np.ndarray,
        encoder_b: np.ndarray,
        decoder_w: np.ndarray,
        decoder_b: np.ndarray,
        k: int,
        item_codes: np.ndarray,
        cluster_map: Dict[str, Sequence[int]],
    ):
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        self.items = item_embeddings / np.maximum(norms, 1e-12)
        self.encoder_w = encoder_w
        self.encoder_b = encoder_b
        self.decoder_w = decoder_w
        self.decoder_b = decoder_b
        self.k = int(k)
        self.item_codes = item_codes
        self.cluster_map = {str(c): np.asarray(list(n), dtype=int) for c, n in cluster_map.items()}
        self.neuron_to_cluster = {
            int(n): c for c, neurons in self.cluster_map.items() for n in neurons
        }
        # Prototype within-cluster distribution (used when the user has no mass
        # in a cluster): the cluster's mean activation pattern over the catalogue.
        mean_code = item_codes.mean(axis=0)
        self.prototypes = {}
        for c, neurons in self.cluster_map.items():
            w = mean_code[neurons]
            total = float(w.sum())
            self.prototypes[c] = (
                w / total if total > 0 else np.full(len(neurons), 1.0 / len(neurons))
            )
        # The centroid step (docs/equations.md §13): for every concept the
        # activation-weighted centroid of the movies' ELSA embeddings minus the
        # catalogue mean, delta_c = sum_i C_ic e_i / sum_i C_ic - mean_i e_i.
        concepts = concept_matrix(item_codes, cluster_map).astype(np.float64)
        total = np.maximum(concepts.sum(axis=0), 1e-12)
        self.centroid_ids = list(self.cluster_map)
        self.centroids = (concepts.T @ self.items) / total[:, None] - self.items.mean(axis=0)
        self._decoder_pinv: Optional[np.ndarray] = None
        self._encoder_dirs: Optional[np.ndarray] = None  # built once, on first use
        self._feature_dirs: Dict[str, np.ndarray] = {}  # concept -> unit feature direction, built on first use

    # -- encoding ----------------------------------------------------------
    def _standardise(self, h: np.ndarray) -> Tuple[np.ndarray, float]:
        centred = h - h.mean()
        sigma = float(centred.std(ddof=1)) + 1e-7
        return centred / sigma, sigma

    def encode_standardised(self, x: np.ndarray) -> np.ndarray:
        pre = np.maximum((x - self.decoder_b) @ self.encoder_w + self.encoder_b, 0.0)
        z = np.zeros_like(pre)
        top = np.argpartition(-pre, self.k)[: self.k]
        z[top] = pre[top]
        return z

    def encode_rows(self, h: np.ndarray) -> np.ndarray:
        """SAE codes of many representations at once (rows of h); the batch
        form of ``user_state(h).z``."""
        centred = h - h.mean(axis=1, keepdims=True)
        x = centred / (centred.std(axis=1, ddof=1, keepdims=True) + 1e-7)
        pre = np.maximum((x - self.decoder_b) @ self.encoder_w + self.encoder_b, 0.0)
        top = np.argpartition(-pre, self.k, axis=1)[:, : self.k]
        z = np.zeros_like(pre)
        np.put_along_axis(z, top, np.take_along_axis(pre, top, axis=1), axis=1)
        return z

    def user_state(self, h: np.ndarray) -> UserState:
        x, sigma = self._standardise(np.asarray(h, dtype=np.float64))
        z = self.encode_standardised(x)
        recon = z @ self.decoder_w + self.decoder_b
        scale = float(np.linalg.norm(x) / max(np.linalg.norm(recon), 1e-12))
        return UserState(h=np.asarray(h, dtype=np.float64), sigma=sigma, scale=scale, z=z)

    # -- concept views -----------------------------------------------------
    def cluster_shares(self, z: np.ndarray) -> Dict[str, float]:
        total = float(z.sum())
        if total <= 0:
            return {}
        shares = defaultdict(float)
        for n in np.flatnonzero(z):
            c = self.neuron_to_cluster.get(int(n))
            if c is not None:
                shares[c] += float(z[n]) / total
        return dict(shares)

    def cluster_direction(self, cluster_id: str, z: np.ndarray) -> np.ndarray:
        """Target distribution over neurons for raising one cluster: the user's
        own within-cluster pattern if they have one, else the prototype."""
        neurons = self.cluster_map[str(cluster_id)]
        own = z[neurons]
        weights = own / own.sum() if own.sum() > 0 else self.prototypes[str(cluster_id)]
        p = np.zeros_like(z)
        p[neurons] = weights
        return p

    # -- the operator ------------------------------------------------------
    @staticmethod
    def steer(z: np.ndarray, steps: Iterable[Tuple[np.ndarray, float]]) -> np.ndarray:
        """Signed concept steps on the user's code.

        steps: (p, s) with p a distribution over neurons and s a signed step,
        measured as a fraction of the profile mass m = |z|_1:

            z' = (1 - A) z + m * sum_s s p,    A = sum of the positive s.

        A positive step is the Knots-to-Knobs convex combination (the mass is
        kept). A negative step moves |s| of the mass *away* from p, so it also
        acts on a concept the user does not have; the code may then go negative
        there, which the linear decoder handles like any other edit.
        """
        mass = float(z.sum())
        if mass <= 0:
            return z.copy()
        ups = [(p, float(s)) for p, s in steps if s > 0]
        downs = [(p, float(s)) for p, s in steps if s < 0]
        up = sum(s for _, s in ups)
        if up > MAX_TOTAL_RAISE:
            ups = [(p, s * MAX_TOTAL_RAISE / up) for p, s in ups]
            up = MAX_TOTAL_RAISE
        down = -sum(s for _, s in downs)
        if down > MAX_TOTAL_LOWER:
            downs = [(p, s * MAX_TOTAL_LOWER / down) for p, s in downs]
        steered = (1.0 - up) * z
        for p, s in ups + downs:
            steered = steered + mass * s * p
        return steered

    def edit_from_cluster_values(
        self, z: np.ndarray, cluster_values: Dict[str, float], alpha_max: float
    ) -> np.ndarray:
        """Slider semantics: value v in [-1, 1] per cluster is a step of
        s = alpha_max * v of the profile mass towards (v > 0) or away from
        (v < 0) the cluster's pattern (``cluster_direction``)."""
        steps = [
            (self.cluster_direction(str(c), z), alpha_max * float(np.clip(v, -1.0, 1.0)))
            for c, v in cluster_values.items()
            if str(c) in self.cluster_map and abs(v) >= 1e-6
        ]
        return self.steer(z, steps)

    def edit_additive_from_cluster_values(
        self, z: np.ndarray, cluster_values: Dict[str, float], beta: float
    ) -> np.ndarray:
        """The plain additive edit (``latent-additive``, docs/equations.md §12):

            z' = z + beta * sum_c v_c p_c,    v_c in [-1, 1],

        with p_c = ``cluster_direction(c, z)`` taken from the unedited code. For
        a single-unit concept p_c = e_j, so this is z' = z + alpha e_j with
        alpha = beta * v (thesis Eq. 2.11); several concepts give Eq. 2.12.
        beta is in raw activation units and the same for every user: no scaling
        by the profile mass, no (1 - A) shrink, no caps, no clip and no TopK.
        Unlike ``steer`` there is no early return for a zero code, which then
        simply receives beta * v_c p_c."""
        delta = np.zeros(np.shape(z), dtype=np.float64)
        for c, v in cluster_values.items():
            if str(c) in self.cluster_map and abs(v) >= 1e-6:
                delta = delta + float(np.clip(v, -1.0, 1.0)) * self.cluster_direction(str(c), z)
        return np.asarray(z, dtype=np.float64) + beta * delta

    def centroid_shift(self, cluster_values: Dict[str, float], beta: float) -> np.ndarray:
        """The centroid step in ELSA space: delta_h = beta * sum_c v_c delta_c,
        v_c clipped to [-1, 1]; the same direction for every user."""
        shift = np.zeros(self.items.shape[1], dtype=np.float64)
        for c, v in cluster_values.items():
            if str(c) in self.cluster_map and abs(v) >= 1e-6:
                shift += float(np.clip(v, -1.0, 1.0)) * self.centroids[self.centroid_ids.index(str(c))]
        return beta * shift

    def edit_centroid_from_cluster_values(
        self, state: "UserState", cluster_values: Dict[str, float], beta: float
    ) -> np.ndarray:
        """The centroid step (``latent-centroid``, docs/equations.md §13) as an
        edit of the code: z' = z + u with u the minimum-norm code change whose
        decoding with the error kept is exactly the step,
        sigma * scale * u W_d = delta_h, i.e. u = delta_h @ pinv(W_d) / (sigma scale).
        W_d has full row rank (d_s > d), so the preimage exists for every delta_h
        and ``scores(state, z')`` ranks by <e_i, h + delta_h>."""
        return self._edit_from_shift(state, self.centroid_shift(cluster_values, beta))

    def _edit_from_shift(self, state: "UserState", shift: np.ndarray) -> np.ndarray:
        """z' = z + u for a step ``shift`` in ELSA space (see above)."""
        if self._decoder_pinv is None:
            self._decoder_pinv = np.linalg.pinv(np.asarray(self.decoder_w, dtype=np.float64))
        denom = max(float(state.sigma) * float(state.scale), 1e-12)
        return np.asarray(state.z, dtype=np.float64) + (shift @ self._decoder_pinv) / denom

    @property
    def encoder_directions(self) -> np.ndarray:
        """The encoder directions d_c (``latent-encoder``, docs/equations.md §15),
        one row per concept in ``centroid_ids`` order, computed once per SAE:

            d_c = pinv(W_{e,M} P) w_c,    P = I - 11'/d,

        with W_{e,M} the encoder rows of the concept's units M (units x d) and w_c =
        ``cluster_direction(c, 0)[M]`` the prototype (non-negative, sums to 1). Then
        W_{e,M} d_c = w_c and d_c is centred, so the standardised input moved by
        d_c raises the pre-activations of the units M by exactly w_c."""
        if self._encoder_dirs is None:
            enc = np.asarray(self.encoder_w, dtype=np.float64)  # d x d_s
            zeros = np.zeros(enc.shape[1])
            dirs = np.zeros((len(self.centroid_ids), enc.shape[0]))
            for j, c in enumerate(self.centroid_ids):
                units = self.cluster_map[c]
                we = enc[:, units].T  # |M| x d
                wp = we - we.mean(axis=1, keepdims=True)
                w = self.cluster_direction(c, zeros)[units].astype(np.float64)
                dirs[j] = np.linalg.pinv(wp) @ w
            self._encoder_dirs = dirs
        return self._encoder_dirs

    def encoder_shift(self, cluster_values: Dict[str, float], beta: float, sigma: float) -> np.ndarray:
        """The encoder step in ELSA space: delta_h = beta * sigma_h * sum_c v_c d_c,
        v_c clipped to [-1, 1], sigma_h the user's standardisation std."""
        shift = np.zeros(self.items.shape[1], dtype=np.float64)
        for c, v in cluster_values.items():
            if str(c) in self.cluster_map and abs(v) >= 1e-6:
                shift += float(np.clip(v, -1.0, 1.0)) * self.encoder_directions[self.centroid_ids.index(str(c))]
        return beta * float(sigma) * shift

    def feature_direction(self, cluster_id: str) -> np.ndarray:
        """The concept's feature direction (``latent-feature``): the unit vector along

            D_c = sum_u p_cu d_u,

        with p_c the concept's prototype weights over its units (the user-independent fallback of
        ``cluster_direction``; non-negative, sums to 1) and d_u the decoder row of unit u scaled to unit length. The
        direction lives in the recommender's space and does not depend on the user. If the norm of D_c is below
        ``FEATURE_REL_TOL`` of the total weight (the units cancel out) there is no direction and the zero vector is
        returned: a step of fixed length must not amplify noise."""
        c = str(cluster_id)
        if c not in self._feature_dirs:
            units = self.cluster_map[c]
            rows = np.asarray(self.decoder_w, dtype=np.float64)[units]
            rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
            w = np.asarray(self.prototypes[c], dtype=np.float64)
            direction = w @ rows
            norm = float(np.linalg.norm(direction))
            scale = float(np.abs(w).sum())  # the typical size of the sum: unit rows weighted by w
            self._feature_dirs[c] = direction / norm if norm > max(FEATURE_REL_TOL * scale, 1e-12) else np.zeros_like(direction)
        return self._feature_dirs[c]

    def feature_shift(self, cluster_values: Dict[str, float], eta: float, per_action: bool = False) -> np.ndarray:
        """The feature step in ELSA space. Default: delta_h = eta * sum_c clip(v_c, -1, 1) * unit(sum_u p_cu d_u); the
        parts add, so two sliders at full are up to 2 eta long. ``per_action``: ONE step per action, of the length of
        the strongest slider, along the unit vector of the signed sum,

            delta_h = eta * max_c |v_c| * unit(sum_c v_c D_c),

        and nothing when the sum cancels (norm below ``FEATURE_REL_TOL`` of sum_c |v_c|). Both are the same for every
        user, and with one slider they are equal: a full slider on one concept has length eta."""
        shift = np.zeros(self.items.shape[1], dtype=np.float64)
        top, weight = 0.0, 0.0
        for c, v in cluster_values.items():
            if str(c) in self.cluster_map and abs(v) >= 1e-6:
                v = float(np.clip(v, -1.0, 1.0))
                direction = self.feature_direction(str(c))
                shift += v * direction
                if np.any(direction):  # a concept without a direction (its units cancel) sets no length
                    top, weight = max(top, abs(v)), weight + abs(v)
        if not per_action:
            return float(eta) * shift
        norm = float(np.linalg.norm(shift))
        if norm <= max(FEATURE_REL_TOL * weight, 1e-12):
            return np.zeros_like(shift)
        return float(eta) * top * shift / norm

    def edit_feature_from_cluster_values(
        self, state: "UserState", cluster_values: Dict[str, float], eta: float, per_action: bool = False
    ) -> np.ndarray:
        """The feature step decoded like the other step operators: ``scores(state, z')`` ranks by <e_i, h + delta_h>."""
        return self._edit_from_shift(state, self.feature_shift(cluster_values, eta, per_action))

    def step_shift(
        self, cluster_values: Dict[str, float], operator: str, beta: float, state: "UserState",
        per_action: bool = False,
    ) -> np.ndarray:
        """delta_h of the step operators (``latent-centroid``, ``latent-encoder``, ``latent-feature``);
        ``per_action`` (``latent-feature`` only) makes the sliders one step of the strongest slider's length."""
        if operator == "latent-feature":
            return self.feature_shift(cluster_values, beta, per_action)
        if operator == "latent-centroid":
            return self.centroid_shift(cluster_values, beta)
        if operator == "latent-encoder":
            return self.encoder_shift(cluster_values, beta, state.sigma)
        raise ValueError(f"not a step operator: {operator!r}")

    def edit_encoder_from_cluster_values(
        self, state: "UserState", cluster_values: Dict[str, float], beta: float
    ) -> np.ndarray:
        """The encoder step as an edit of the code, decoded exactly like the
        centroid step: ``scores(state, z')`` ranks by <e_i, h + delta_h>."""
        return self._edit_from_shift(state, self.encoder_shift(cluster_values, beta, state.sigma))

    def edit_with_operator(
        self,
        z: np.ndarray,
        cluster_values: Dict[str, float],
        operator: str,
        *,
        alpha_max: Optional[float] = None,
        beta: Optional[float] = None,
        state: Optional["UserState"] = None,
        per_action: bool = False,
    ) -> np.ndarray:
        """Slider values -> edited code with the strategy's operator:
        ``latent-share`` (``edit_from_cluster_values`` at alpha_max),
        ``latent-additive`` (``edit_additive_from_cluster_values`` at beta) or
        ``latent-centroid`` (``edit_centroid_from_cluster_values`` at beta, which
        needs the user ``state`` for the decoder's scale) or ``latent-encoder``
        (``edit_encoder_from_cluster_values`` at beta, likewise) or ``latent-feature``
        (``edit_feature_from_cluster_values`` at beta = the slider step length, likewise)."""
        if operator == "latent-share":
            return self.edit_from_cluster_values(z, cluster_values, alpha_max)
        if operator == "latent-additive":
            if beta is None:
                raise ValueError("the latent-additive operator needs beta")
            return self.edit_additive_from_cluster_values(z, cluster_values, beta)
        if operator == "latent-centroid":
            if beta is None:
                raise ValueError("the latent-centroid operator needs beta")
            if state is None:
                raise ValueError("the latent-centroid operator needs the user state")
            return self.edit_centroid_from_cluster_values(state, cluster_values, beta)
        if operator == "latent-encoder":
            if beta is None:
                raise ValueError("the latent-encoder operator needs beta")
            if state is None:
                raise ValueError("the latent-encoder operator needs the user state")
            return self.edit_encoder_from_cluster_values(state, cluster_values, beta)
        if operator == "latent-feature":
            if beta is None:
                raise ValueError("the latent-feature operator needs beta (the slider step length)")
            if state is None:
                raise ValueError("the latent-feature operator needs the user state")
            return self.edit_feature_from_cluster_values(state, cluster_values, beta, per_action)
        raise ValueError(f"unknown latent operator: {operator!r}")

    # -- decoding ----------------------------------------------------------
    def scores(self, state: UserState, z_new: Optional[np.ndarray] = None) -> np.ndarray:
        """ELSA scores of the steered user, keeping the SAE reconstruction error:
        h' = h + sigma * scale * (z' - z) W_d, scores = A h'."""
        if z_new is None:
            return self.items @ state.h
        delta = (z_new - state.z) @ self.decoder_w
        return self.items @ (state.h + state.sigma * state.scale * delta)


# ---------------------------------------------------------------------------
# 2. Text grounding
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the of in on at to for with and or but some any very really movie movies film films "
    "something things stuff kind sort type lot lots bit please want would like i me my we us "
    "is are be was it this that these those there more less".split()
)
_NEGATIVE_CUES = frozenset(
    "less no not without fewer avoid never dont don hate dislike except minus".split()
)
_POSITIVE_CUES = frozenset("more extra plus add want".split())
_TITLE_CUES = ("like ", "similar to ", "something like ")
# Sentence punctuation and "but" always end a clause. A comma ends one only under the rule in
# ``_comma_clauses``; a line break is white space (normalised away before parsing).
_CLAUSE_SPLIT_RE = re.compile(r"[;.!?]+|\s+but\s+")
_COMMA_RE = re.compile(r",+")
_WHITESPACE_RE = re.compile(r"\s+")
_CUES = _NEGATIVE_CUES | _POSITIVE_CUES
_AND_SPLIT_RE = re.compile(r"\s+and\s+")
_CUE_SPLIT_RE = re.compile(
    r"\s+(?=(?:%s)\b|(?:i|we)(?:['\u2019]?d)?\s+(?:(?:would|really|also|just|do)\s+)*love\b)"
    % "|".join(sorted(_NEGATIVE_CUES | _POSITIVE_CUES)), re.IGNORECASE
)
# "like" after a subject or an adverb is the verb ("I'd like action"), not "like <title>".
_VERB_LIKE_RE = re.compile(r"\b(?:i|d|we|you|they|would|really|also|just|do|t)\s+$")
# "love" is a cue only as a verb, after the same words ("I love dark thrillers" asks for more dark
# thrillers). Anywhere else it is a content word: "a love story", "no love stories", "war and love".
_LOVE_RE = re.compile(r"\blove\b", re.IGNORECASE)


_LOVE_OPENS_RE = re.compile(r"love\s+(?!(?:stor|triangle|affair|interest|letter|song|and\b|or\b|is\b|in\b))\w")


def _verb_love_as_cue(text: str) -> str:
    """``text`` with the verb "love" replaced by the positive cue "want" and the noun "love" left alone.
    A view for reading the sign and for dropping the verb from the embedded words; the phrase that is
    shown and logged keeps the words as typed."""
    low = text.lower()
    return _LOVE_RE.sub(lambda m: "want" if _VERB_LIKE_RE.search(low[: m.start()]) or (
        not low[: m.start()].strip() and _LOVE_OPENS_RE.match(low[m.start():])) else m.group(0), text)


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOP]


def _terms(text: str) -> List[str]:
    toks = _tokens(text)
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


def _normalise_title(title: str) -> str:
    t = re.sub(r"\(\d{4}\)\s*$", "", title).strip().lower()
    m = re.match(r"^(.*), (the|a|an)$", t)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    return " ".join(_TOKEN_RE.findall(t))


@dataclass
class Phrase:
    text: str
    sign: int  # +1 raise, -1 lower
    kind: str  # "label" | "title" | "words" | "text"
    terms: List[str] = field(default_factory=list)
    item_index: Optional[int] = None
    cluster_id: Optional[str] = None


def _title_refs(low: str) -> List[Tuple[int, int]]:
    """(cue start, reference start) of each "like <title>"-style cue in ``low``,
    in text order; the verb "like" is skipped."""
    refs: Dict[int, int] = {}
    for cue in _TITLE_CUES:
        for m in re.finditer(re.escape(cue), low):
            if cue == "like " and _VERB_LIKE_RE.search(low[: m.start()]):
                continue
            refs.setdefault(m.end(), m.start())
    return sorted((at, ref) for ref, at in refs.items())


def _cue_pieces(text: str) -> Tuple[List[str], str]:
    """Split at cue words. A piece without a content word joins the next one,
    so "I don't want horror" stays whole; returns the pieces and the trailing
    content-free rest."""
    out, carry = [], ""
    for piece in _CUE_SPLIT_RE.split(text):
        carry = f"{carry} {piece}" if carry else piece
        if any(
            t not in _NEGATIVE_CUES and t not in _POSITIVE_CUES and t not in _INTENSITY_TOKENS
            for t in _tokens(carry)
        ):
            out.append(carry)
            carry = ""
    return out, carry


def _split_part(
    part: str, is_title: Optional[Callable[[str], bool]]
) -> Tuple[List[Tuple[str, str]], str]:
    """((phrase, text whose cue words set the phrase's sign) pairs, dangling cue) for one
    "and"-part. The dangling cue is a cue word with nothing after it in the part."""
    head, tail = part, ""
    if is_title is not None:
        for at, ref in _title_refs(part.lower()):
            if is_title(part[ref:]):
                head, tail = part[:at], part[at:]
                break
    pieces, carry = _cue_pieces(head)
    if tail:
        return [(p, p) for p in pieces] + [(carry + tail, carry)], ""
    if carry:
        if pieces and any(t in _CUES for t in _TOKEN_RE.findall(carry.lower())):
            # A cue with nothing after it governs the NEXT words, never the phrase before it.
            return [(p, p) for p in pieces], carry
        pieces = pieces[:-1] + [f"{pieces[-1]} {carry}"] if pieces else [carry]
    return [(p, p) for p in pieces], ""


def _has_cue(text: str) -> bool:
    return any(t in _CUES for t in _TOKEN_RE.findall(text.lower()))


def _starts_with_cue(text: str) -> bool:
    toks = _TOKEN_RE.findall(text.lower())
    return bool(toks) and toks[0] in _CUES


# A part after a comma that opens with one of the intensity words below is a request of its own ("a bit of comedy",
# "a lot of action", "very dark thrillers"): the sign of the list before it does not pass on to it.
_QUANTITY_START_RE = re.compile(
    r"(?:a|an|slightly|somewhat|much|very|really|way|some|something|lots|plenty|i|we|give|show|just|only|maybe|perhaps"
    r"|preferably|rather|instead|mostly|mainly|like|similar|with|set|focus|looking|let)\b", re.IGNORECASE)


def _comma_clauses(chunk: str) -> List[str]:
    """Split a chunk at commas, but only where a clause really ends: the words since the
    previous separator contain a cue word, or the words after the comma begin with one.
    Otherwise the comma only lists adjectives ("slow, atmospheric science fiction").
    Once a comma has ended a clause, every later comma of the sentence separates items of a
    list ("less romance, violence, gore" is three phrases, as with "and"), so a part that opens
    a new request ("..., violence, some action") is never glued to the item before it."""
    segs = [s.strip() for s in _COMMA_RE.split(chunk) if s.strip()]
    out: List[str] = []
    cur = ""
    listing = False
    for seg in segs:
        if not cur:
            cur = seg
        elif listing or _has_cue(_verb_love_as_cue(cur)) or _starts_with_cue(seg):
            listing = True
            out.append(cur)
            cur = seg
        else:
            cur = f"{cur} {seg}"
    if cur:
        out.append(cur)
    return out


def parse_request(
    text: str, is_title: Optional[Callable[[str], bool]] = None
) -> List[Tuple[str, int]]:
    """Split a request into (phrase, sign).

    White space, line breaks included, is one space. Clauses are separated by sentence
    punctuation, "but", and a comma that ends a clause (a cue word before it or right after
    it; a comma between plain words lists adjectives). A cue word with nothing after it
    carries to the next phrase and is dropped at the end of the request. Inside a clause, a cue word
    starts a new phrase with its own sign: negative cues ("less", "no",
    "without", ...) lower, positive cues ("more", "want", ...) raise, so
    "comedy without romance" raises comedy and lowers romance. The sign then stays
    until the next cue word or the end of the sentence: a phrase without a cue word,
    after "and" or after a comma, inherits the sign of the phrase before it ("less
    romance and violence" and "less romance, violence and gore" lower every item);
    a new sentence, "but", and a part after a comma that opens with a quantity or
    degree word ("no romance, a bit of comedy") start again with "more". The verb "love" ("I love
    westerns") counts as the cue "want"; the noun does not. A "like <title>" reference that
    ``is_title`` recognises is kept whole, so cue words inside a title ("like
    No Country for Old Men") do not split it."""
    out = []
    pending = ""  # a cue left dangling at the end of a part: it governs the next phrase
    text = _WHITESPACE_RE.sub(" ", text or "").strip()
    for sentence in _CLAUSE_SPLIT_RE.split(text):
        sign = +1  # per sentence: a comma does not reset the sign (a list after "less" stays "less")
        for chunk in _comma_clauses(sentence):
            if _QUANTITY_START_RE.match(chunk.strip()):
                sign = +1  # "no romance, a bit of comedy": a quantity opens a new request, it cannot continue the list
            for part in _AND_SPLIT_RE.split(chunk.strip()):
                pieces, dangling = _split_part(part, is_title)
                for piece, cue_text in pieces:
                    if pending and not _has_cue(cue_text):
                        cue_text = f"{pending} {cue_text}"
                    pending = ""
                    words = set(_TOKEN_RE.findall(_verb_love_as_cue(cue_text).lower()))
                    if words & _NEGATIVE_CUES:
                        sign = -1
                    elif words & _POSITIVE_CUES:
                        sign = +1
                    if piece.strip():
                        out.append((piece.strip(), sign))
                if dangling:
                    pending = dangling
    return out


# Intensity words (item 6 of the interface study). Rules, no model.
# candidate source: a published booster-word lexicon, to verify before citing.
# A phrase is one slider step in total; its words may only weaken that step (D-night-5).
INTENSITY_LEXICON = {
    "down": {"multiplier": 0.5, "words": ("a bit", "a little", "slightly", "somewhat")},
    # "no ... at all", "without any", "none": a full step away (value -1 for the phrase).
    "negation": {"multiplier": 1.0, "words": ("at all", "without any", "none of the", "none of", "none")},
}
# Strengthening words are not an error and not content: they are dropped and change nothing.
IGNORED_INTENSITY_WORDS = ("a lot", "much", "very", "really", "way")
_SLIDER_STEP = 0.05


def snap_to_slider_grid(value: float, step: float = _SLIDER_STEP) -> float:
    """Round to the slider grid (0.05) and clip to the slider range [-1, 1]."""
    return round(round(max(-1.0, min(1.0, float(value))) / step) * step, 2) + 0.0


def _words_re(words) -> "re.Pattern":
    return re.compile(r"\b(?:%s)\b" % "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)), re.IGNORECASE)


_DOWN_RE = _words_re(INTENSITY_LEXICON["down"]["words"])
_UP_RE = _words_re(IGNORED_INTENSITY_WORDS)  # stripped, multiplier stays 1
_NEGATION_RE = re.compile(
    r"\bno\b.*\bat all\b|\bwithout any\b|\bnone\b", re.IGNORECASE
)
_NEGATION_WORDS_RE = _words_re(INTENSITY_LEXICON["negation"]["words"])
# Intensity words are not content: "much less romance" is one phrase, not "much" + "less romance".
_INTENSITY_TOKENS = frozenset(
    t
    for words in (*(INTENSITY_LEXICON[k]["words"] for k in ("down", "negation")), IGNORED_INTENSITY_WORDS)
    for w in words
    for t in w.split()
)


def read_intensity(phrase: str) -> Tuple[str, float, bool]:
    """``(phrase without its intensity words, multiplier, negated)``.

    Down words scale the phrase's step by 0.5; strengthening words ("much", "very",
    "a lot", "really", "way") are removed and ignored (the multiplier never exceeds 1).
    A negation ("no ... at all", "without any", "none") makes the
    phrase a full step away: ``negated`` is True and the multiplier 1.0.
    The caller clips the scaled values to the slider range."""
    if _NEGATION_RE.search(phrase):
        clean = _UP_RE.sub(" ", _DOWN_RE.sub(" ", _NEGATION_WORDS_RE.sub(" ", phrase)))
        return " ".join(clean.split()) or phrase, INTENSITY_LEXICON["negation"]["multiplier"], True
    clean = _UP_RE.sub(" ", _DOWN_RE.sub(" ", phrase))
    mult = INTENSITY_LEXICON["down"]["multiplier"] if _DOWN_RE.search(phrase) else 1.0
    return " ".join(clean.split()) or phrase, mult, False


def concept_matrix(item_codes: np.ndarray, cluster_map: Dict[str, Sequence[int]]) -> np.ndarray:
    """Concept activation per movie: the sum of its codes over each cluster's
    neurons, columns in ``cluster_map`` order. Kept in the codes' dtype
    (float32 in the app): the matrix is items x concepts."""
    membership = np.zeros((item_codes.shape[1], len(cluster_map)), dtype=item_codes.dtype)
    for j, neurons in enumerate(cluster_map.values()):
        membership[list(neurons), j] = 1.0
    return item_codes @ membership


@dataclass
class TermIndex:
    """Movie x term counts in coordinate form (one row per (movie, term))."""

    terms: List[str]
    movie_ids: np.ndarray
    term_ids: np.ndarray
    counts: np.ndarray

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            terms=np.array(self.terms, dtype=object),
            movie_ids=self.movie_ids,
            term_ids=self.term_ids,
            counts=self.counts,
        )

    @classmethod
    def load(cls, path: str) -> "TermIndex":
        data = np.load(path, allow_pickle=True)
        return cls(list(data["terms"]), data["movie_ids"], data["term_ids"], data["counts"])


@dataclass
class TextConceptMap:
    """Ridge map from a sentence-embedding space onto the concepts.

    Fitted on the catalogue: e_i is the embedding of movie i's document, C its
    concept activations. With E~ the centred embeddings and Z = (C - mu) / sigma,

        W = (E~^T E~ + lam I)^-1 E~^T Z,      kappa(q) = sigma * ((q - q0) W),

    so a phrase becomes the predicted concept contrast of a movie it describes.
    It is the ridge map of Section 11.3 with dense features in place of tag
    counts; lam -> inf gives kappa ~ Cov_i(<q, e_i>, C), the similarity-weighted
    contrast. lam minimises generalised cross-validation, i.e. it is set by how
    well the text predicts the concepts of held-out movies, never by steering.
    q0 centres the query side: the mean embedding of the concept labels."""

    weights: np.ndarray  # embedding dim x concepts, onto standardised concepts
    whiten: np.ndarray  # (E~^T E~ + lam I)^-1: dual weights over movies are E~ whiten (q - q0)
    query_mean: np.ndarray
    concept_std: np.ndarray
    lam: float
    r2: float  # GCV estimate of the held-out R^2 on standardised concepts
    cluster_ids: List[str] = field(default_factory=list)
    docs: Optional[np.ndarray] = None  # centred document embeddings, for the evidence

    @classmethod
    def fit(
        cls,
        doc_embeddings: np.ndarray,
        concepts: np.ndarray,
        query_mean: np.ndarray,
        lam: Optional[float] = None,
        cluster_ids: Sequence[str] = (),
    ) -> "TextConceptMap":
        E = np.asarray(doc_embeddings, dtype=np.float64)
        E = E - E.mean(axis=0)
        sigma = np.maximum(concepts.std(axis=0), 1e-9)
        Z = (concepts - concepts.mean(axis=0)) / sigma
        n = len(E)
        U, s, Vt = np.linalg.svd(E, full_matrices=False)
        R = U.T @ Z
        row_sq = (R**2).sum(axis=1)
        total = float((Z**2).sum())
        outside = total - float(row_sq.sum())
        s2 = s**2

        def gcv(lam_):
            rss = outside + float(((lam_ / (s2 + lam_)) ** 2) @ row_sq)
            dof = float((s2 / (s2 + lam_)).sum())
            return rss / n / (1.0 - dof / n) ** 2

        if lam is None:
            lam = float(min(s2.max() * np.logspace(-8, 2, 101), key=gcv))
        if np.isinf(lam):  # the limit, up to a positive scale
            shrink, r2 = s, float("nan")
            whiten = Vt.T @ Vt
        else:
            shrink, r2 = s / (s2 + lam), 1.0 - gcv(lam) / (total / n)
            whiten = (Vt.T / (s2 + lam)) @ Vt
        return cls(
            weights=(Vt.T @ (shrink[:, None] * R)).astype(np.float32),
            whiten=whiten.astype(np.float32),
            query_mean=np.asarray(query_mean, dtype=np.float32),
            concept_std=sigma.astype(np.float32),
            lam=float(lam),
            r2=r2,
            cluster_ids=[str(c) for c in cluster_ids],
            docs=E.astype(np.float32),
        )

    def lift(self, query_embedding: np.ndarray) -> np.ndarray:
        """The predicted standardised contrast: what "more" and "less" rank by."""
        return (np.asarray(query_embedding) - self.query_mean) @ self.weights

    def contrast(self, query_embedding: np.ndarray) -> np.ndarray:
        return self.lift(query_embedding) * self.concept_std

    def score(self, query_embedding: np.ndarray, sign: int) -> np.ndarray:
        """Concept scores for "more" (sign > 0) and "less": the lift for both, since
        the map's errors are alike across concepts and scaling back by sigma would
        rank broad concepts by their noise."""
        return self.lift(query_embedding)

    def evidence(self, query_embedding: np.ndarray, k: int = 3) -> List[int]:
        """The movies the phrase was read as: the largest dual weights
        alpha_i = e~_i (E~^T E~ + lam I)^-1 (q - q0), whose sum over the movies'
        standardised concepts is the prediction itself."""
        if self.docs is None:
            return []
        alpha = self.docs @ (self.whiten @ (np.asarray(query_embedding) - self.query_mean))
        return [int(i) for i in np.argsort(-alpha)[:k] if alpha[i] > 0]

    def save(self, path: str) -> None:
        np.savez(
            path,
            weights=self.weights,
            whiten=self.whiten,
            query_mean=self.query_mean,
            concept_std=self.concept_std,
            lam=self.lam,
            r2=self.r2,
            cluster_ids=np.array(self.cluster_ids),
            **({} if self.docs is None else {"docs": self.docs}),
        )

    @classmethod
    def load(cls, path: str) -> "TextConceptMap":
        d = np.load(path)
        return cls(
            d["weights"],
            d["whiten"],
            d["query_mean"],
            d["concept_std"],
            float(d["lam"]),
            float(d["r2"]),
            [str(c) for c in d["cluster_ids"]],
            d["docs"] if "docs" in d.files else None,
        )


@dataclass
class PrototypeConceptMap:
    """Prototype map from a sentence-embedding space onto the concepts.

    Each concept c gets a prototype: the activation-weighted mean of the
    centred document embeddings, p_c = sum_i C_ic (e_i - e_bar) / sum_i C_ic.
    A phrase scores every concept by cosine,

        lift_c(q) = cos(q - q0, p_c),

    q0 the mean embedding of the concept labels (the query side's centre).
    This is the lam -> inf limit of ``TextConceptMap`` (the similarity-weighted
    contrast) normalised per concept, so it needs no lam, no GCV and no sigma.
    Per concept it ranks like a correlation, which keeps heavy-tailed
    franchise concepts from winning every phrase. It was the best or tied
    variant on every grounding diagnostic (textual-steering-grounding.md 6c).
    The evidence are the movies whose documents the phrase is closest to: the
    terms <q - q0, e_i - e_bar> that every prototype score averages."""

    prototypes: np.ndarray  # concepts x embedding dim, unit rows
    docs: np.ndarray  # centred document embeddings
    query_mean: np.ndarray
    cluster_ids: List[str] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        doc_embeddings: np.ndarray,
        concepts: np.ndarray,
        query_mean: np.ndarray,
        cluster_ids: Sequence[str] = (),
    ) -> "PrototypeConceptMap":
        E = np.asarray(doc_embeddings, dtype=np.float64)
        E = E - E.mean(axis=0)
        C = np.asarray(concepts, dtype=np.float64)
        P = (C.T @ E) / np.maximum(C.sum(axis=0), 1e-12)[:, None]
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        return cls(
            prototypes=P.astype(np.float32),
            docs=E.astype(np.float32),
            query_mean=np.asarray(query_mean, dtype=np.float32),
            cluster_ids=[str(c) for c in cluster_ids],
        )

    def lift(self, query_embedding: np.ndarray) -> np.ndarray:
        v = np.asarray(query_embedding, dtype=np.float32) - self.query_mean
        return self.prototypes @ (v / max(float(np.linalg.norm(v)), 1e-12))

    def score(self, query_embedding: np.ndarray, sign: int) -> np.ndarray:
        """Concept scores for "more" (sign > 0) and "less": the lift for both."""
        return self.lift(query_embedding)

    def evidence(self, query_embedding: np.ndarray, k: int = 3) -> List[int]:
        sim = self.docs @ (np.asarray(query_embedding, dtype=np.float32) - self.query_mean)
        return [int(i) for i in np.argsort(-sim)[:k] if sim[i] > 0]

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind="prototype",
            prototypes=self.prototypes,
            docs=self.docs,
            query_mean=self.query_mean,
            cluster_ids=np.array(self.cluster_ids),
        )

    @classmethod
    def load(cls, path: str) -> "PrototypeConceptMap":
        d = np.load(path)
        return cls(d["prototypes"], d["docs"], d["query_mean"], [str(c) for c in d["cluster_ids"]])


# Kernel widths the word map chooses from by leave-one-out (0.05 won on MovieLens).
WORD_MAP_TAUS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def _unit_rows(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _nearest(
    bank: np.ndarray, queries: np.ndarray, k: int, exclude: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Indices and cosines of the k nearest bank rows to each query row (unit
    rows), optionally leaving out one bank row per query; in chunks of queries."""
    idx = np.empty((len(queries), k), dtype=np.int64)
    sim = np.empty((len(queries), k), dtype=np.float32)
    for s in range(0, len(queries), 1000):
        S = queries[s : s + 1000] @ bank.T
        if exclude is not None:
            S[np.arange(len(S)), exclude[s : s + 1000]] = -np.inf
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        idx[s : s + 1000], sim[s : s + 1000] = top, np.take_along_axis(S, top, axis=1)
    return idx, sim


def _kernel_mean(idx: np.ndarray, sim: np.ndarray, tau: float, values: np.ndarray) -> np.ndarray:
    """sum_j K_j values[idx_j] / sum_j K_j per row, K_j = exp(cos_j / tau)."""
    K = np.exp((sim - sim.max(axis=1, keepdims=True)) / tau)
    K /= K.sum(axis=1, keepdims=True)
    out = np.zeros((len(idx), values.shape[1]), dtype=np.float32)
    for j in range(idx.shape[1]):
        out += K[:, j : j + 1] * values[idx[:, j]]
    return out


def _standardise(scores: np.ndarray) -> np.ndarray:
    """Scores over the concepts to mean 0 and std 1, so two maps' scores add up
    without either winning by its units."""
    s = np.asarray(scores, dtype=np.float64)
    return (s - s.mean()) / max(float(s.std()), 1e-12)


@dataclass
class WordConceptMap:
    """The encoder finds the words, the tags give them meaning.

    Every term w the words path can match (tag and genre terms on at least
    ``min_df`` movies) has the concept contrast of the one-word phrase w,
    kappa_w (``TextGrounder.word_contrasts``). A phrase q is a posterior over
    these terms in the sentence encoder's space,

        p(w | q) ~ exp(cos(q - q0, t_w - q0) / tau)    over its k nearest terms,

    and its contrast is the expectation kappa(q) = sum_w p(w | q) kappa_w: a
    kernel regression (Nadaraya 1964) with a von Mises-Fisher kernel. A phrase
    that is a term reads as that term, as on the words path; a typo or a
    paraphrase borrows its nearest terms, which the interface shows. tau is
    chosen by leave-one-out on the vocabulary: every term's standardised
    contrast predicted from its neighbours, scored by the cosine centred on the
    average term (so regressing to generic concepts scores 0); no steering
    phrase is seen. "more" ranks by kappa / sigma and "less" by kappa, as the
    words path does (docs/equations.md §11.3)."""

    terms: List[str]
    term_embeddings: np.ndarray  # centred on query_mean, unit rows
    contrasts: np.ndarray  # terms x concepts: kappa_w
    query_mean: np.ndarray
    concept_std: np.ndarray
    tau: float
    k: int = 50
    cluster_ids: List[str] = field(default_factory=list)
    loo: Dict[float, float] = field(default_factory=dict)  # tau -> leave-one-out score

    @classmethod
    def fit(
        cls,
        terms: Sequence[str],
        term_embeddings: np.ndarray,
        contrasts: np.ndarray,
        concept_std: np.ndarray,
        query_mean: np.ndarray,
        k: int = 50,
        taus: Sequence[float] = WORD_MAP_TAUS,
        cluster_ids: Sequence[str] = (),
        sample: int = 4000,
        seed: int = 0,
    ) -> "WordConceptMap":
        q0 = np.asarray(query_mean, dtype=np.float32)
        T = _unit_rows(np.asarray(term_embeddings, dtype=np.float32) - q0)
        K = np.asarray(contrasts, dtype=np.float32)
        sigma = np.maximum(np.asarray(concept_std, dtype=np.float32), 1e-9)
        k = max(1, min(int(k), len(T) - 1))
        loo: Dict[float, float] = {}
        if len(T) > 2:
            pick = np.random.default_rng(seed).choice(len(T), min(sample, len(T)), replace=False)
            idx, sim = _nearest(T, T[pick], k, exclude=pick)
            Z = K / sigma
            centre = Z.mean(axis=0)
            target = _unit_rows(Z[pick] - centre)
            for tau in taus:
                pred = _unit_rows(_kernel_mean(idx, sim, float(tau), Z) - centre)
                loo[float(tau)] = float((pred * target).sum(axis=1).mean())
        return cls(
            terms=[str(t) for t in terms],
            term_embeddings=T,
            contrasts=K,
            query_mean=q0,
            concept_std=sigma,
            tau=max(loo, key=loo.get) if loo else 0.05,
            k=k,
            cluster_ids=[str(c) for c in cluster_ids],
            loo=loo,
        )

    def posterior(self, query_embedding: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The phrase's nearest terms, most probable first, and p(w | q)."""
        v = np.asarray(query_embedding, dtype=np.float32) - self.query_mean
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        idx, sim = _nearest(self.term_embeddings, v[None, :], min(self.k, len(self.terms)))
        order = np.argsort(-sim[0])
        idx, sim = idx[0][order], sim[0][order]
        p = np.exp((sim - sim[0]) / self.tau)
        return idx, p / p.sum()

    def contrast(self, query_embedding: np.ndarray) -> np.ndarray:
        idx, p = self.posterior(query_embedding)
        return p @ self.contrasts[idx]

    def lift(self, query_embedding: np.ndarray) -> np.ndarray:
        return self.contrast(query_embedding) / self.concept_std

    def score(self, query_embedding: np.ndarray, sign: int) -> np.ndarray:
        """Concept scores for "more" (sign > 0: the lift) and "less" (the contrast mass)."""
        kappa = self.contrast(query_embedding)
        return kappa / self.concept_std if sign > 0 else kappa

    def read_words(
        self, query_embedding: np.ndarray, k: int = 3, min_p: float = 0.05
    ) -> List[Tuple[str, float]]:
        """The terms the phrase was read as, with their posterior probability."""
        idx, p = self.posterior(query_embedding)
        return [(self.terms[i], float(w)) for i, w in zip(idx[:k], p[:k]) if w >= min_p]

    def evidence(self, query_embedding: np.ndarray, k: int = 3) -> List[int]:
        return []  # words, not movies: see read_words

    def save(self, path: str) -> None:
        np.savez(
            path,
            kind="words",
            terms=np.array(self.terms),
            term_embeddings=self.term_embeddings,
            contrasts=self.contrasts,
            query_mean=self.query_mean,
            concept_std=self.concept_std,
            tau=self.tau,
            k=self.k,
            cluster_ids=np.array(self.cluster_ids),
            loo_taus=np.array(list(self.loo), dtype=np.float64),
            loo_scores=np.array(list(self.loo.values()), dtype=np.float64),
        )

    @classmethod
    def load(cls, path: str) -> "WordConceptMap":
        d = np.load(path)
        if str(d["kind"]) != "words":
            raise ValueError(f"{path} holds a {d['kind']} map")
        return cls(
            terms=[str(t) for t in d["terms"]],
            term_embeddings=d["term_embeddings"],
            contrasts=d["contrasts"],
            query_mean=d["query_mean"],
            concept_std=d["concept_std"],
            tau=float(d["tau"]),
            k=int(d["k"]),
            cluster_ids=[str(c) for c in d["cluster_ids"]],
            loo=dict(zip(d["loo_taus"].tolist(), d["loo_scores"].tolist())),
        )


@dataclass
class FusionConceptMap:
    """Documents and words together: the sum of a document map's and the word
    map's concept scores, each standardised over the concepts. The documents
    carry phrase-level meaning (paraphrases); the words carry names, exact
    terms and typos. On the research lever (E5b: 110 profiles, 127 phrases,
    held-out tags) it was the best grounding for "more" and "less" alike.
    Its evidence: the documents' movies and the words' terms."""

    documents: "PrototypeConceptMap | TextConceptMap"
    words: WordConceptMap

    @property
    def cluster_ids(self) -> List[str]:
        return self.documents.cluster_ids

    def score(self, query_embedding: np.ndarray, sign: int) -> np.ndarray:
        return _standardise(self.documents.score(query_embedding, sign)) + _standardise(
            self.words.score(query_embedding, sign)
        )

    def lift(self, query_embedding: np.ndarray) -> np.ndarray:
        return self.score(query_embedding, 1)

    def evidence(self, query_embedding: np.ndarray, k: int = 3) -> List[int]:
        return self.documents.evidence(query_embedding, k)

    def read_words(self, query_embedding: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        return self.words.read_words(query_embedding, k)


# The sources each text-evidence variant sums (thesis Chapter 6, eq. tx-score).
EVIDENCE_VARIANTS = {
    "t0": ("text",),
    "t1": ("text", "genres", "plot", "tags"),
    "t2": ("text", "genres", "plot", "tags", "reviews"),
}


@dataclass
class EvidenceConceptMap:
    """Text evidence T0-T2: a phrase is matched against each concept's
    evidence, source by source (bench-taste/build_evidence_map.py builds the
    artifact). Per source a the concept has a prototype p_{c,a}: for "text"
    the centred embedding of "label: description"; for genres, plot, tags and
    reviews the activation-weighted mean of the centred record embeddings of
    its supporting movies (its 20 most active movies that have every source).
    With q~ = unit(q - q0),

        z_{c,a}(q) = standardised cos(q~, p_{c,a}) over the concepts that have a,
        s_c(q)     = sum over the variant's sources of z_{c,a}(q)

    (0 where a concept lacks the source). The score does not depend on the
    phrase's sign. The evidence: the best concept's supporting movies of
    largest weight."""

    prototypes: np.ndarray  # variant's sources x concepts x dim, unit rows (0 rows where not has)
    has: np.ndarray  # variant's sources x concepts
    query_mean: np.ndarray
    supporting: np.ndarray  # concepts x n catalogue rows, -1 padded
    supporting_weight: np.ndarray  # concepts x n: C_ic, 0 padded
    sources: List[str] = field(default_factory=list)
    cluster_ids: List[str] = field(default_factory=list)
    encoder: str = ""
    stats: Dict = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path: str,
        variant: str,
        tags_even: bool = False,
        item_ids: Optional[Sequence[int]] = None,
    ) -> "EvidenceConceptMap":
        """The variant's sources from the artifact. ``tags_even`` uses the
        even users' tags (the benchmark's tag-truth check); ``item_ids``
        translates the supporting rows into rows of that catalogue."""
        if variant not in EVIDENCE_VARIANTS:
            raise ValueError(f"unknown text evidence variant: {variant!r}")
        d = np.load(path)
        names = [str(s) for s in d["sources"]]
        sources = [
            "tags_even" if tags_even and s == "tags" else s for s in EVIDENCE_VARIANTS[variant]
        ]
        pick = [names.index(s) for s in sources]
        supporting = d["supporting"].astype(np.int64)
        if item_ids is not None:
            row_of = {int(m): i for i, m in enumerate(item_ids)}
            ids = [int(m) for m in d["item_ids"]]
            supporting = np.array(
                [[row_of.get(ids[r], -1) if r >= 0 else -1 for r in row] for row in supporting],
                dtype=np.int64,
            ).reshape(supporting.shape)
        return cls(
            prototypes=_unit_rows(d["prototypes"][pick].astype(np.float32)),
            has=d["has"][pick].astype(bool),
            query_mean=d["query_mean"].astype(np.float32),
            supporting=supporting,
            supporting_weight=d["supporting_weight"].astype(np.float32),
            sources=sources,
            cluster_ids=[str(c) for c in d["cluster_ids"]],
            encoder=str(d["encoder"]),
            stats=json.loads(str(d["stats_json"])),
        )

    def source_scores(self, query_embedding: np.ndarray) -> np.ndarray:
        """z_{c,a}(q): sources x concepts."""
        v = np.asarray(query_embedding, dtype=np.float32) - self.query_mean
        cos = self.prototypes @ (v / max(float(np.linalg.norm(v)), 1e-12))
        z = np.zeros(cos.shape, dtype=np.float64)
        for a, h in enumerate(self.has):
            if h.any():
                c = cos[a, h].astype(np.float64)
                z[a, h] = (c - c.mean()) / max(float(c.std()), 1e-12)
        return z

    def score(self, query_embedding: np.ndarray, sign: int) -> np.ndarray:
        return self.source_scores(query_embedding).sum(axis=0)

    def lift(self, query_embedding: np.ndarray) -> np.ndarray:
        return self.score(query_embedding, 1)

    def evidence(self, query_embedding: np.ndarray, k: int = 3) -> List[int]:
        c = int(np.argmax(self.score(query_embedding, 1)))
        order = np.argsort(-self.supporting_weight[c], kind="stable")
        return [int(self.supporting[c, o]) for o in order if self.supporting[c, o] >= 0][:k]


# Instruction prefixes (query side, document side) that some encoders expect.
_ENCODER_PREFIXES = {
    # The model's own prompts["query"] (config_sentence_transformers.json): no space after "Query:".
    "qwen3-embedding": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "e5": ("query: ", "passage: "),
}


def encoder_prefixes(model_name: str) -> Tuple[str, str]:
    name = model_name.lower()
    return next((v for k, v in _ENCODER_PREFIXES.items() if k in name), ("", ""))


def movie_documents(
    item_ids: Sequence[int],
    movies_csv: str,
    plots_csv: Optional[str] = None,
    tags_csv: Optional[str] = None,
    top_tags: int = 20,
    tag_user: Optional[Callable[[int], bool]] = None,
) -> List[str]:
    """One text per movie for the sentence encoder:
    "<Title> (<year>). Genres: <genres>. <plot> Tags: <most frequent tags>."
    ``tag_user`` keeps only some users' tags (the benchmark's grounding half)."""
    want = {int(m) for m in item_ids}
    meta, plots, tags = {}, {}, defaultdict(lambda: defaultdict(int))
    with open(movies_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            meta[int(row["movieId"])] = (row["title"], row["genres"])
    if plots_csv and os.path.exists(plots_csv):
        with open(plots_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                plots[int(row["movieId"])] = row["plot"].strip()
    if tags_csv and os.path.exists(tags_csv):
        with open(tags_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                m = int(row["movieId"])
                if m in want and (tag_user is None or tag_user(int(row["userId"]))):
                    tags[m][" ".join(row["tag"].lower().split())] += 1
    docs = []
    for m in item_ids:
        title, genres = meta.get(int(m), (str(m), ""))
        hit = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", title)
        name, year = (hit.group(1), hit.group(2)) if hit else (title, "")
        name = re.sub(r"^(.*), (The|A|An)$", r"\2 \1", name)
        genres = ", ".join(g for g in genres.split("|") if g and g != "(no genres listed)")
        doc = f"{name} ({year})." if year else f"{name}."
        doc += f" Genres: {genres}." if genres else ""
        doc += f" {plots[int(m)]}" if plots.get(int(m)) else ""
        top = sorted(tags[int(m)].items(), key=lambda kv: -kv[1])[:top_tags]
        doc += " Tags: " + ", ".join(t for t, _ in top) + "." if top else ""
        docs.append(doc)
    return docs


class TextGrounder:
    def __init__(
        self,
        item_ids: Sequence[int],
        index: TermIndex,
        item_titles: Dict[int, str],
        item_codes: np.ndarray,
        cluster_map: Dict[str, Sequence[int]],
        cluster_labels: Dict[str, str],
        min_df: int = 3,
        concepts: Optional[np.ndarray] = None,
        text_map: Optional["TextConceptMap | PrototypeConceptMap"] = None,
        encode: Optional[Callable[[str], np.ndarray]] = None,
    ):
        # With a text map and its encoder, word phrases are grounded densely
        # (TextConceptMap); otherwise by TF-IDF over tags and genres.
        self.text_map = text_map if encode is not None else None
        self.encode = encode
        self._embedded: Dict[str, np.ndarray] = {}  # a phrase is embedded once per request
        self.item_ids = list(item_ids)
        self.index_of = {int(m): i for i, m in enumerate(self.item_ids)}
        n = len(self.item_ids)
        # Movie id -> catalogue row via a lookup table: the index has ~1.3M rows,
        # too many for a Python-level loop in a small container.
        ids = np.asarray(self.item_ids, dtype=np.int64)
        lut = np.full(int(max(ids.max(), index.movie_ids.max())) + 1, -1, dtype=np.int32)
        lut[ids] = np.arange(n, dtype=np.int32)
        rows = lut[index.movie_ids]
        del lut
        keep = rows >= 0
        rows, term_ids, counts = rows[keep], index.term_ids[keep], index.counts[keep]
        df = np.bincount(term_ids, minlength=len(index.terms))
        idf = np.where(df >= min_df, np.log(n / np.maximum(df, 1)), 0.0)
        # Entries of terms with zero IDF can never match a query; drop them.
        used = idf[term_ids] > 0
        rows, term_ids, counts = rows[used], term_ids[used].astype(np.int32), counts[used]
        del keep, used
        # How strongly a term describes a movie: sublinear tag count times IDF.
        # No per-movie length normalisation: a movie tagged "comedy" by 50 users
        # is more of a comedy than one with three tags in total (cf. the
        # tag-item counts Knots to Knobs uses for labelling).
        weights = ((1.0 + np.log(counts)) * idf[term_ids]).astype(np.float32)
        order = np.argsort(term_ids, kind="stable")
        self._rows, self._weights = rows[order], weights[order]
        self._ptr = np.concatenate(
            [[0], np.cumsum(np.bincount(term_ids, minlength=len(index.terms)))]
        )
        self.term_id = {t: j for j, t in enumerate(index.terms) if idf[j] > 0}
        self.idf = {t: float(idf[j]) for t, j in self.term_id.items()}
        # Concept activations per movie (sum over a cluster's neurons) and their
        # catalogue mean/std, so concepts of any size are compared on one scale.
        self.cluster_ids = [str(c) for c in cluster_map]
        self.concepts = (
            concepts if concepts is not None else concept_matrix(item_codes, cluster_map)
        )
        self.concept_mean = self.concepts.mean(axis=0)
        self.concept_std = np.maximum(self.concepts.std(axis=0), 1e-9)
        self.label_to_cluster = {_normalise_title(lbl): c for c, lbl in cluster_labels.items()}
        self.cluster_labels = cluster_labels
        self.title_to_index = {}
        for mid, title in item_titles.items():
            i = self.index_of.get(int(mid))
            if i is not None:
                self.title_to_index.setdefault(_normalise_title(title), i)
        self._title_keys = list(self.title_to_index)

    # -- resolvers ---------------------------------------------------------
    def is_title(self, text: str) -> bool:
        """Whether ``text`` names a catalogue title (the match ``resolve`` uses)."""
        key = _normalise_title(text.lower())
        return bool(difflib.get_close_matches(key, self._title_keys, n=1, cutoff=0.75))

    def resolve(self, clause: str, sign: int) -> Phrase:
        low = clause.lower().strip()
        for _, at in _title_refs(low):
            ref = _normalise_title(low[at:])
            match = difflib.get_close_matches(ref, self._title_keys, n=1, cutoff=0.75)
            if match:
                return Phrase(clause, sign, "title", item_index=self.title_to_index[match[0]])
        words = [w for w in _TOKEN_RE.findall(low) if w not in _NEGATIVE_CUES]
        key = " ".join(w for w in words if w not in {"more", "less", "some", "please"})
        if key in self.label_to_cluster:
            return Phrase(clause, sign, "label", cluster_id=self.label_to_cluster[key])
        if self.text_map is not None and key:
            return Phrase(clause, sign, "text", terms=[key])
        return Phrase(
            clause, sign, "words", terms=[t for t in _terms(" ".join(words)) if t in self.idf]
        )

    def item_weights(self, terms: Sequence[str]) -> np.ndarray:
        """TF-IDF match of the phrase against each movie's tags and genres."""
        s = np.zeros(len(self.item_ids))
        if not terms:
            return s
        q = {t: self.idf[t] for t in set(terms)}
        qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
        for t, w in q.items():
            j = self.term_id[t]
            lo, hi = self._ptr[j], self._ptr[j + 1]
            np.add.at(s, self._rows[lo:hi], self._weights[lo:hi] * (w / qn))
        return s

    def concept_contrast(self, phrase: Phrase) -> np.ndarray:
        """Concept contrast of a phrase: the mean concept activation of the
        movies it describes (TF-IDF weighted; for "like <title>", the movie
        itself) minus the catalogue mean; for a dense phrase, the text map's
        prediction of that contrast."""
        if phrase.kind == "text":
            kappa = self.text_map.lift(self._embed(phrase.terms[0])) * self.concept_std
            return kappa.astype(self.concepts.dtype)
        if phrase.kind == "title":
            profile = self.concepts[phrase.item_index]
        else:
            s = self.item_weights(phrase.terms)
            total = float(s.sum())
            if total <= 0:
                return np.zeros(len(self.cluster_ids), dtype=self.concepts.dtype)
            profile = s.astype(self.concepts.dtype) @ self.concepts / total
        return profile - self.concept_mean

    def text_score(self, phrase: Phrase, sign: int) -> np.ndarray:
        """Concept scores of a dense phrase for "more" (sign > 0) or "less"."""
        return self.text_map.score(self._embed(phrase.terms[0]), sign)

    def read_words(self, phrase: Phrase, k: int = 3) -> List[Tuple[str, float]]:
        """The vocabulary terms a dense phrase was read as (word and fusion maps)."""
        if phrase.kind != "text" or not hasattr(self.text_map, "read_words"):
            return []
        return self.text_map.read_words(self._embed(phrase.terms[0]), k)

    def word_contrasts(self, chunk: int = 20000) -> Tuple[List[str], np.ndarray]:
        """Every matchable term w and kappa_w, the concept contrast of the
        one-word phrase w (``concept_contrast`` of its words phrase; the term's
        idf cancels in the weighted mean). Accumulated over chunks of index
        entries, which are sorted by term."""
        lo, hi = self._ptr[:-1], self._ptr[1:]
        ids = np.flatnonzero(hi > lo)  # terms with entries, i.e. the matchable ones
        starts, ends = lo[ids], hi[ids]
        C = np.asarray(self.concepts, dtype=np.float64)
        out = np.empty((len(ids), C.shape[1]))
        g = 0
        while g < len(ids):
            h = max(g + 1, int(np.searchsorted(ends, starts[g] + chunk, side="right")))
            a, b = starts[g], ends[h - 1]
            seg = starts[g:h] - a
            w = self._weights[a:b].astype(np.float64)
            out[g:h] = np.add.reduceat(w[:, None] * C[self._rows[a:b]], seg, axis=0)
            out[g:h] /= np.add.reduceat(w, seg)[:, None]
            g = h
        name = {j: t for t, j in self.term_id.items()}
        return [name[int(j)] for j in ids], (out - self.concept_mean).astype(np.float32)

    def _embed(self, text: str) -> np.ndarray:
        # gthread workers share this grounder across request threads: read without the lock, and
        # encode + update under it (the cache may be cleared by another thread; the tokenizer of the
        # sentence encoder must not be used concurrently).
        vec = self._embedded.get(text)
        if vec is not None:
            return vec
        with _EMBED_LOCK:
            vec = self._embedded.get(text)
            if vec is None:
                vec = self.encode(text)
                if len(self._embedded) > 256:
                    self._embedded.clear()
                self._embedded[text] = vec
        return vec

    def evidence(self, phrase: Phrase, k: int = 3) -> List[int]:
        """Catalogue rows the phrase was read as, shown next to it so that a
        mis-reading is visible before the list moves: for a dense phrase its
        map's evidence; for words, the movies with the largest TF-IDF match
        (the weights of the mean it takes); for a label, the concept's
        strongest movies; for a title, the movie itself."""
        if phrase.kind == "title":
            return [int(phrase.item_index)]
        if phrase.kind == "text":
            return self.text_map.evidence(self._embed(phrase.terms[0]), k)
        if phrase.kind == "label":
            score = self.concepts[:, self.cluster_ids.index(phrase.cluster_id)]
        else:
            score = self.item_weights(phrase.terms)
        return [int(i) for i in np.argsort(-score)[:k] if score[i] > 0]


def _phrase_concepts(phrase, sign: int, grounder: "TextGrounder") -> List[str]:
    """The concepts a phrase acts on (the same selection as a plain phrase, before weights)."""
    if phrase.kind == "label":
        return [phrase.cluster_id]
    top = TEXT_RAISE_CONCEPTS if sign > 0 else TEXT_LOWER_CONCEPTS
    if phrase.kind == "text":
        score = grounder.text_score(phrase, sign)
    elif sign > 0:
        score = grounder.concept_contrast(phrase) / grounder.concept_std
    else:
        score = grounder.concept_contrast(phrase)
    return [grounder.cluster_ids[j] for j in np.argsort(-score)[:top] if score[j] > 0]


def ground_request(text: str, grounder: TextGrounder) -> List[dict]:
    """Request -> per-phrase cluster values (the slider scale).

    Each phrase is one slider step in total, split over its concepts in
    proportion to their score: "more X" over the TEXT_RAISE_CONCEPTS
    concepts with the largest standardised contrast (lift), "less X" over the
    TEXT_LOWER_CONCEPTS concepts with the largest contrast mass. A dense phrase
    is scored by its text map (``score``): the prototype and ridge maps rank
    both by lift, the word and fusion maps rank "less" by mass as words do."""
    results = []
    for clause, sign in parse_request(text, grounder.is_title):
        phrase = grounder.resolve(clause, sign)
        mult, negated = 1.0, False
        if phrase.kind != "title":  # a title keeps its words ("Very Bad Things")
            clean, mult, negated = read_intensity(clause)
            if negated:
                sign = -1
            if clean != clause or negated:
                phrase = grounder.resolve(clean, sign)
        if negated:  # "no ... at all": -1 on every concept of the phrase, weights ignored
            clusters = {c: 1.0 for c in _phrase_concepts(phrase, sign, grounder)}
        elif phrase.kind == "label":
            clusters = {phrase.cluster_id: 1.0}
        else:
            top = TEXT_RAISE_CONCEPTS if sign > 0 else TEXT_LOWER_CONCEPTS
            if phrase.kind == "text":
                score = grounder.text_score(phrase, sign)
            elif sign > 0:
                score = grounder.concept_contrast(phrase) / grounder.concept_std
            else:
                score = grounder.concept_contrast(phrase)
            best = [j for j in np.argsort(-score)[:top] if score[j] > 0]
            total = float(sum(score[j] for j in best))
            clusters = {grounder.cluster_ids[j]: float(score[j] / total) for j in best}
        results.append(
            {
                "phrase": clause,
                "sign": sign,
                "kind": phrase.kind,
                "matched_terms": phrase.terms,
                "clusters": {
                    c: max(-1.0, min(1.0, sign * w * mult)) for c, w in clusters.items()
                },
                "intensity": mult,
                "negated": negated,
                "evidence": grounder.evidence(phrase),
                "words": grounder.read_words(phrase),
            }
        )
    return results


def load_titles(movies_csv: str) -> Dict[int, str]:
    with open(movies_csv, newline="", encoding="utf-8") as fh:
        return {int(row["movieId"]): row["title"] for row in csv.DictReader(fh)}


def build_term_index(tags_csv: str, movies_csv: str) -> TermIndex:
    """Movie x term counts from user tags (unigrams + bigrams of each tag) and
    genres. Built with integer arrays so the 1.5M-row tag file fits in little
    memory: (movie, tag) pairs are counted first, then expanded to terms."""
    tag_id: Dict[str, int] = {}
    movies, tags = array("q"), array("q")
    with open(tags_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            movies.append(int(row["movieId"]))
            tags.append(tag_id.setdefault(" ".join(row["tag"].lower().split()), len(tag_id)))
    with open(movies_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for g in row["genres"].split("|"):
                if g and g != "(no genres listed)":
                    movies.append(int(row["movieId"]))
                    tags.append(tag_id.setdefault(g.lower().replace("-", " "), len(tag_id)))
    n_tags = len(tag_id)
    pair, pair_count = np.unique(
        np.frombuffer(movies, dtype=np.int64) * n_tags + np.frombuffer(tags, dtype=np.int64),
        return_counts=True,
    )
    del movies, tags
    pair_movie, pair_tag = pair // n_tags, pair % n_tags
    del pair

    term_id: Dict[str, int] = {}
    tag_terms: List[List[int]] = [[] for _ in range(n_tags)]
    for tag, j in tag_id.items():
        tag_terms[j] = sorted({term_id.setdefault(t, len(term_id)) for t in _terms(tag)})
    del tag_id
    n_terms = len(term_id)
    per_tag = np.array([len(t) for t in tag_terms], dtype=np.int64)
    flat = np.fromiter(
        (t for terms in tag_terms for t in terms), dtype=np.int64, count=int(per_tag.sum())
    )
    tag_ptr = np.concatenate([[0], np.cumsum(per_tag)])
    del tag_terms

    reps = per_tag[pair_tag]
    starts = np.repeat(tag_ptr[pair_tag], reps)
    starts += np.arange(len(starts)) - np.repeat(np.cumsum(reps) - reps, reps)
    keys = np.repeat(pair_movie, reps) * n_terms + flat[starts]
    del starts
    counts_per_entry = np.repeat(pair_count, reps)
    del pair_movie, pair_tag, pair_count, reps
    key, inverse = np.unique(keys, return_inverse=True)
    del keys
    counts = np.bincount(inverse, weights=counts_per_entry)
    terms = [None] * n_terms
    for t, j in term_id.items():
        terms[j] = t
    return TermIndex(terms, key // n_terms, key % n_terms, counts)


# ---------------------------------------------------------------------------
# 3. Steering suggestions
# ---------------------------------------------------------------------------


#: A rating at or above this counts as a "like" when a dataset user is turned
#: into an elicitation-style profile (the mean embedding of liked movies).
POSITIVE_RATING = 4.0


def user_concept_gram(
    ratings_csv: str,
    index_of: Dict[int, int],
    item_embeddings: np.ndarray,
    steering: ShareSteering,
    cluster_map: Dict[str, Sequence[int]],
    batch: int = 2048,
) -> Tuple[np.ndarray, int]:
    """Gram matrix S^T S of the dataset users' concept shares, the input of
    ``concept_ease``. Each user is represented like a participant after
    elicitation -- the mean embedding of the movies they rated at least
    POSITIVE_RATING -- encoded by the SAE and read as concept shares. Users
    are processed in batches, so only the concepts x concepts matrix is kept."""
    import scipy.sparse as sp

    users, items = array("i"), array("i")
    user_row: Dict[str, int] = {}
    with open(ratings_csv, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        u_col, m_col, r_col = (header.index(c) for c in ("userId", "movieId", "rating"))
        for row in reader:
            if float(row[r_col]) >= POSITIVE_RATING:
                i = index_of.get(int(row[m_col]))
                if i is not None:
                    users.append(user_row.setdefault(row[u_col], len(user_row)))
                    items.append(i)
    n_users = len(user_row)
    del user_row
    likes = sp.csr_matrix(
        (
            np.ones(len(users), dtype=np.float32),
            (np.frombuffer(users, dtype=np.int32), np.frombuffer(items, dtype=np.int32)),
        ),
        shape=(n_users, len(item_embeddings)),
    )
    del users, items
    counts = np.asarray(likes.sum(axis=1)).ravel()
    embeddings = np.asarray(item_embeddings, dtype=np.float32)
    gram = np.zeros((len(cluster_map), len(cluster_map)))
    for start in range(0, n_users, batch):
        h = (likes[start : start + batch] @ embeddings) / counts[start : start + batch, None]
        z = steering.encode_rows(h)
        # Shares of the whole code, as in ShareSteering.cluster_shares.
        shares = concept_matrix(z, cluster_map) / np.maximum(z.sum(axis=1, keepdims=True), 1e-12)
        gram += shares.T.astype(np.float64) @ shares
    return gram, n_users


def concept_ease(gram: np.ndarray, reg: float = 0.5) -> np.ndarray:
    """EASE (Steck 2019) over concepts: B = I - P diag(1/diag(P)),
    P = (G + lambda I)^-1, lambda = reg * mean(diag(G)), where G = S^T S and
    the rows of S are users' concept shares (``user_concept_gram``)."""
    gram = np.asarray(gram, dtype=np.float64)
    lam = reg * float(np.mean(np.diag(gram)))
    p = np.linalg.inv(gram + lam * np.eye(gram.shape[0]))
    b = -p / np.diag(p)
    np.fill_diagonal(b, 0.0)
    return b


class SuggestionEngine:
    def __init__(
        self,
        steering: ShareSteering,
        cluster_ids: Sequence[str],
        ease: np.ndarray,
        cluster_labels: Dict[str, str],
        concepts: np.ndarray,
    ):
        self.steering = steering
        self.cluster_ids = [str(c) for c in cluster_ids]
        self.position = {c: i for i, c in enumerate(self.cluster_ids)}
        self.ease = ease
        self.labels = cluster_labels
        self.concepts = concepts  # items x concepts (``concept_matrix``)

    def suggest(
        self,
        state: UserState,
        alpha_max: float,
        exclude_items: Iterable[int] = (),
        n_explore: int = 4,
        n_trim: int = 2,
        top_n: int = 10,
        min_changed: int = 2,
        candidates: int = 40,
        operator: str = "latent-share",
        beta: Optional[float] = None,
    ) -> List[dict]:
        """Explore and trim chips, each previewed with the strategy's operator
        (``latent-share`` at alpha_max, ``latent-additive`` at beta), so the
        faithfulness filter tests the edit the participant will get."""
        if operator not in ("latent-share", "latent-additive", "latent-centroid", "latent-encoder", "latent-feature"):
            raise ValueError(f"unknown latent operator: {operator!r}")
        if operator != "latent-share" and beta is None:
            raise ValueError(f"the {operator} operator needs beta")
        shares = self.steering.cluster_shares(state.z)
        vec = np.zeros(len(self.cluster_ids))
        for c, s in shares.items():
            if c in self.position:
                vec[self.position[c]] = s
        explore_scores = vec @ self.ease
        exclude = list(exclude_items)

        def top(scores):
            s = scores.copy()
            if exclude:
                s[exclude] = -np.inf
            return np.argsort(-s)[:top_n]

        base_top = top(self.steering.scores(state))
        base_set = set(base_top.tolist())

        def preview(cluster_id, value):
            """Movies the edit brings into the top-N (those carrying the concept
            first), and how many movies carrying the concept it moves in (raise)
            or out (trim): a suggestion must change the list *by that concept*."""
            z_new = self.steering.edit_with_operator(
                state.z, {cluster_id: value}, operator, alpha_max=alpha_max, beta=beta, state=state
            )
            new_top = [int(i) for i in top(self.steering.scores(state, z_new))]
            carries = self.concepts[:, self.position[cluster_id]] > 0
            entering = [i for i in new_top if i not in base_set]
            moved = entering if value > 0 else [int(i) for i in base_top if int(i) not in new_top]
            entering.sort(key=lambda i: not carries[i])
            return entering, int(sum(carries[i] for i in moved))

        out = []
        explore_order = [
            self.cluster_ids[i]
            for i in np.argsort(-explore_scores)
            if shares.get(self.cluster_ids[i], 0.0) < 0.02
        ][:candidates]
        for c in explore_order:
            entering, faithful = preview(c, 1.0)
            if faithful >= min_changed:
                out.append(
                    self._row("explore", c, +1, entering, float(explore_scores[self.position[c]]))
                )
            if sum(r["kind"] == "explore" for r in out) >= n_explore:
                break
        for c, s in sorted(shares.items(), key=lambda kv: -kv[1])[: n_trim * 3]:
            if sum(r["kind"] == "trim" for r in out) >= n_trim:
                break
            entering, faithful = preview(c, -1.0)
            if faithful >= min_changed:
                out.append(self._row("trim", c, -1, entering, s))
        return out

    def _row(self, kind, cluster_id, sign, entering, score):
        label = self.labels.get(cluster_id, cluster_id)
        verb = "more" if sign > 0 else "less"
        return {
            "kind": kind,
            "cluster_id": cluster_id,
            "label": label,
            "text": f"{verb} {label.lower()}",
            "sign": sign,
            "score": round(score, 4),
            "entering_item_indices": entering,
        }
