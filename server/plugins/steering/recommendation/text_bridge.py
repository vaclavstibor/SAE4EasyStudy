"""Text -> vector bridge -> SAE steering (``text_evidence = "text-bridge"``, docs/equations.md §17). numpy only.

One closed-form chain per request, no retrieval of concepts and no generative model:

    clause -> q~ = unit(enc(clause) - qbar)  -> f(q~) in the recommender's user space  -> a = OMP_k(Dhat, f)
           -> D = sum_j a_j d_j  ->  h' = h + step_norm * D / ||D||.

The bridge f has two forms of one family (a difference in means with sentence-chosen weights):

    linear:  f(q) = W^T q~   (W = V g(S) U^T Y, a spectral filter of the centred review-text matrix)
    kernel:  f(q) = sum_i softmax_i(beta z_i(q)) e_i - centre   over all rows of the artifact (no top-k cut),
             z = the per-query z-score of the cosines <x~_i, q~>, centre = the mean of the keyed movies
    then f <- f - (f . p) p when a popularity direction p is stored.

Each clause k (sign s_k = +-1 from cue words; intensity words are ignored: no intensity tuning) is coded on its
own, a_k = OMP_k(Dhat, f(q~_k)) (non-negative when the artifact says so: "more of these concepts"), and moves h by
one full slider step: step = sum_k s_k * step_norm * unit(Dhat^T a_k). The dictionary Dhat has unit-norm atoms
(per-unit centroids, per-concept centroids or decoder rows); ``dense`` (the ablation without the SAE) uses f itself.
The thesis freeze (bench-taste/out/text_bridge_freeze.txt) fixes the form and the knobs; the artifact carries them.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

import re
import unicodedata

from .latent_steering import _NEGATIVE_CUES, _POSITIVE_CUES, _verb_love_as_cue, parse_request, read_intensity

ARTIFACT_BUILDER = "bench-taste/build_text_bridge_artifact.py"
ATOM_KINDS = ("unit", "concept", "decoder")


def artifact_path(data_dir: str, encoder: str) -> str:
    """data/text_bridge_<encoder>.npz (the encoder's last path part)."""
    return os.path.join(data_dir, f"text_bridge_{(encoder or '').split('/')[-1]}.npz")


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


#: Relative guard of every step that is rescaled to a fixed length. A direction whose norm is below this share of the
#: typical scale of its inputs is noise (a sum that cancelled, a difference of two equal means): it gets no step, because
#: rescaling it to ``step_norm`` would amplify rounding error into a full-length step in a random direction. The
#: absolute 1e-12 guards stay; this one is added beside them.
REL_TOL = 1e-6


def typical_norm(rows: np.ndarray, n: int = 256) -> float:
    """The reference scale of a direction built from item vectors: the mean norm of (the first ``n``) item rows
    (1.0 for the unit item embeddings of the steering engine; 1.0 when there are no rows)."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[0] == 0:
        return 1.0
    return float(np.linalg.norm(rows[:n].astype(np.float64), axis=1).mean()) or 1.0


def informative(norm: float, scale: float, rel: float = REL_TOL) -> bool:
    """True when ``norm`` is a real direction: above the absolute 1e-12 and above ``rel`` times ``scale``."""
    return float(norm) > max(1e-12, float(rel) * float(scale))


@dataclass
class TextBridgeArtifact:
    """Everything the bridge and the dictionary need. ``linear`` fields (``W``) and ``kernel`` fields
    (``x``, ``movie_ids``) are each optional; at least one form is present."""

    encoder: str
    neutral: np.ndarray  # (d_text,) qbar, the query-side centre
    atoms: np.ndarray  # (m, d_item) unit rows
    atom_kind: str  # one of ATOM_KINDS
    atom_ids: np.ndarray  # (m,) str
    atom_labels: np.ndarray  # (m,) str
    W: Optional[np.ndarray] = None  # (d_text, d_item) linear bridge
    popularity: Optional[np.ndarray] = None  # (d_item,) unit popularity direction, or None
    x: Optional[np.ndarray] = None  # (n, d_text) unit rows, kernel bridge
    movie_ids: Optional[np.ndarray] = None  # (n,) catalogue movie id of each row of x
    centre: Optional[np.ndarray] = None  # (d_item,) kernel: the mean the attention mean is taken against
    beta: float = 0.0  # kernel: attention sharpness on z-scored cosines
    nonneg: bool = False  # non-negative OMP
    k: int = 0  # OMP atoms (0 = take it from the config)
    query_prompt: bool = True  # False: the clause is embedded like a document (no query prompt)
    step_norm: float = 0.0  # one full slider step (0 = compute it from the runtime's centroids)
    meta: str = ""  # free text: the freeze the artifact was built from

    def forms(self) -> List[str]:
        return [f for f, ok in (("linear", self.W is not None), ("kernel", self.x is not None)) if ok]

    def validate(self) -> None:
        if self.atom_kind not in ATOM_KINDS:
            raise ValueError(f"atom_kind must be one of {ATOM_KINDS}, got {self.atom_kind!r}")
        if not self.forms():
            raise ValueError("the artifact holds neither a linear nor a kernel bridge")
        m = len(self.atoms)
        if not (len(self.atom_ids) == m == len(self.atom_labels)):
            raise ValueError("atoms, atom_ids and atom_labels differ in length")
        if self.W is not None and self.W.shape != (len(self.neutral), self.atoms.shape[1]):
            raise ValueError("W must be d_text x d_item")
        if self.x is not None and (self.movie_ids is None or len(self.movie_ids) != len(self.x)):
            raise ValueError("the kernel rows x need one movie id each")

    def save(self, path: str) -> None:
        self.validate()
        fields = dict(
            encoder=np.array(self.encoder), neutral=self.neutral, atoms=self.atoms,
            atom_kind=np.array(self.atom_kind), atom_ids=np.asarray(self.atom_ids, dtype=str),
            atom_labels=np.asarray(self.atom_labels, dtype=str), meta=np.array(self.meta),
        )
        for name in ("W", "popularity", "x", "movie_ids", "centre"):
            if getattr(self, name) is not None:
                fields[name] = getattr(self, name)
        for name in ("beta", "nonneg", "k", "query_prompt", "step_norm"):
            fields[name] = np.array(getattr(self, name))
        np.savez(path, **fields)

    @classmethod
    def load(cls, path: str) -> "TextBridgeArtifact":
        with np.load(path) as d:
            opt = lambda k, dt: np.asarray(d[k], dtype=dt) if k in d.files else None
            art = cls(
                encoder=str(d["encoder"]),
                neutral=np.asarray(d["neutral"], dtype=np.float64),
                atoms=_unit(np.asarray(d["atoms"], dtype=np.float64)),
                atom_kind=str(d["atom_kind"]),
                atom_ids=np.asarray(d["atom_ids"]).astype(str),
                atom_labels=np.asarray(d["atom_labels"]).astype(str),
                W=opt("W", np.float64),
                popularity=opt("popularity", np.float64),
                x=opt("x", np.float32),
                movie_ids=opt("movie_ids", np.int64),
                centre=opt("centre", np.float64),
                beta=float(d["beta"]) if "beta" in d.files else 0.0,
                nonneg=bool(d["nonneg"]) if "nonneg" in d.files else False,
                k=int(d["k"]) if "k" in d.files else 0,
                query_prompt=bool(d["query_prompt"]) if "query_prompt" in d.files else True,
                step_norm=float(d["step_norm"]) if "step_norm" in d.files else 0.0,
                meta=str(d["meta"]) if "meta" in d.files else "",
            )
        art.validate()
        return art


_REVIEWED_MOVIES: Dict[tuple, frozenset] = {}  # (path, size, modification time) -> the artefact's movie ids


def reviewed_movie_ids(path: str) -> frozenset:
    """The catalogue ids of the movies that have reviews: the movies of the artefact's review keys (``movie_ids``,
    the same file the text approach reads). Only that array is read, once per file. Raises when the file is missing
    (FileNotFoundError names it) or holds no review keys, so a caller never gets an empty or a guessed set."""
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    ids = _REVIEWED_MOVIES.get(key)
    if ids is None:
        with np.load(path) as data:
            if "movie_ids" not in data.files:
                raise ValueError(f"{path} holds no review keys (movie_ids); rebuild it with {ARTIFACT_BUILDER}")
            ids = frozenset(int(m) for m in np.asarray(data["movie_ids"]).ravel())
        if not ids:
            raise ValueError(f"{path} lists no movie with reviews; rebuild it with {ARTIFACT_BUILDER}")
        _REVIEWED_MOVIES[key] = ids  # threads share the cache: the value is returned, never looked up again
    return ids


# -- the bridge -------------------------------------------------------------------------------


def centre_query(embedding: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """q~ = unit(enc(q) - qbar)."""
    return _unit(np.asarray(embedding, dtype=np.float64) - neutral)


def bridge_linear(q: np.ndarray, art: TextBridgeArtifact) -> np.ndarray:
    """f(q) = W^T q~, with the popularity direction projected out when the artifact stores one."""
    f = art.W.T @ q
    if art.popularity is not None:
        p = _unit(art.popularity)
        f = f - (f @ p) * p
    return f


def kernel_attention(
    q: np.ndarray, art: TextBridgeArtifact, items: np.ndarray, item_rows: np.ndarray, beta: Optional[float] = None
):
    """(w, rows): the attention weights softmax_i(beta z_i(q)) over every artifact row that is in the catalogue
    (``item_rows[i]`` = catalogue row of row i, -1 if absent) and those rows' item embeddings; z = the per-query
    z-scored cosines."""
    key = id(item_rows)
    cache = getattr(art, "_kernel_cache", None)
    if cache is None or cache[0] != key:  # the float64 keys and the usable rows, built once per artifact and catalogue
        usable_ = np.flatnonzero(item_rows >= 0)
        cache = (key, usable_, art.x[usable_].astype(np.float64))
        art._kernel_cache = cache
    _, usable, x64 = cache
    s = x64 @ q
    b = float(art.beta if beta is None else beta)
    z = b * (s - s.mean()) / max(float(s.std()), 1e-12)
    w = np.exp(z - z.max())
    w /= w.sum()
    rows = np.asarray(items[item_rows[usable]], dtype=np.float64)
    return w, rows


def _project_out_popularity(f: np.ndarray, art: TextBridgeArtifact) -> np.ndarray:
    if art.popularity is not None:
        p = _unit(art.popularity)
        f = f - (f @ p) * p
    return f


def bridge_kernel(
    q: np.ndarray, art: TextBridgeArtifact, items: np.ndarray, item_rows: np.ndarray, beta: Optional[float] = None
) -> np.ndarray:
    """f(q) = sum_i softmax_i(beta z_i) e_i - centre; centre = the artifact's centre (the keyed movies' mean) or,
    if absent, the mean of the attended rows' embeddings."""
    w, rows = kernel_attention(q, art, items, item_rows, beta)
    centre = art.centre if art.centre is not None else rows.mean(axis=0)
    return _project_out_popularity(w @ rows - centre, art)


def bridge_kernel_within(w_pool: np.ndarray, w_b: np.ndarray, rows: np.ndarray, art: TextBridgeArtifact) -> np.ndarray:
    """The conditional pool (exploratory, docs/TEXT_BRIDGE.md; OFF in the study): clause B attends only within
    the pool of an earlier clause A. With A's weights w^A and B's attention w^B over the same rows,

        w^{B|A}_i = w^A_i w^B_i / sum_j w^A_j w^B_j        (B's kernel restricted to A's examples)
        f_{B|A}   = sum_i w^{B|A}_i e_i - sum_i w^A_i e_i  (B among A's movies, minus A's mean),

    so "Marvel movies without Tom Holland" subtracts what Tom Holland's films share WITHIN the Marvel pool,
    not against all reviewed movies (where it would partly cancel "Marvel")."""
    wb = w_pool * w_b
    total = float(wb.sum())
    if not total > 0:
        return np.zeros(rows.shape[1], dtype=np.float64)
    wb = wb / total
    return _project_out_popularity(wb @ rows - w_pool @ rows, art)


# -- the SAE code -----------------------------------------------------------------------------


def omp(atoms: np.ndarray, f: np.ndarray, k: int, tol: float = 1e-12) -> dict:
    """Orthogonal matching pursuit: greedy choice of the atom with the largest |<r, d_j>| (ties by index), then a
    least-squares refit of all chosen coefficients; stops at ``k`` atoms or when the residual is 0.

    Returns ``support`` (atom rows in selection order), ``coef`` (aligned), ``residual`` (vector) and
    ``residual_norms`` (||r|| after 0, 1, ... steps, non-increasing)."""
    f = np.asarray(f, dtype=np.float64)
    D = np.asarray(atoms, dtype=np.float64)
    support: List[int] = []
    coef = np.zeros(0)
    r = f.copy()
    norms = [float(np.linalg.norm(r))]
    f_norm = norms[0]
    for _ in range(max(0, min(int(k), len(D)))):
        if norms[-1] <= tol * max(f_norm, 1.0) or f_norm == 0.0:
            break
        corr = np.abs(D @ r)
        corr[support] = -1.0
        j = int(np.argmax(corr))
        if corr[j] <= 0.0:
            break
        support.append(j)
        coef, *_ = np.linalg.lstsq(D[support].T, f, rcond=None)
        r = f - D[support].T @ coef
        norms.append(float(np.linalg.norm(r)))
    return {"support": support, "coef": coef, "residual": r, "residual_norms": norms}


def nnls(A: np.ndarray, y: np.ndarray, iters: int = 200, tol: float = 1e-12) -> np.ndarray:
    """min ||A x - y|| with x >= 0 (Lawson and Hanson's active set), for the small supports of OMP."""
    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = A.shape[1]
    x, P = np.zeros(m), np.zeros(m, dtype=bool)
    w = A.T @ (y - A @ x)
    for _ in range(iters):
        if P.all() or w[~P].max() <= tol:
            break
        P[int(np.argmax(np.where(P, -np.inf, w)))] = True
        while True:
            z = np.zeros(m)
            z[P] = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            if (z[P] > tol).all():
                x = z
                break
            neg = P & (z <= tol)
            a = np.min(x[neg] / np.maximum(x[neg] - z[neg], 1e-300))
            x = x + a * (z - x)
            P &= x > tol
        w = A.T @ (y - A @ x)
    return x


def omp_nonneg(atoms: np.ndarray, f: np.ndarray, k: int, tol: float = 1e-10) -> dict:
    """Non-negative OMP (the bench's text_bridge_core.omp_nonneg): the atom with the largest POSITIVE correlation
    to the residual, then NNLS on the support; atoms whose coefficient ends at 0 are dropped."""
    f = np.asarray(f, dtype=np.float64)
    D = np.asarray(atoms, dtype=np.float64)
    support: List[int] = []
    coef = np.zeros(0)
    r = f.copy()
    f_norm = max(float(np.linalg.norm(f)), 1e-300)
    norms = [float(np.linalg.norm(r))]
    for _ in range(max(0, min(int(k), len(D)))):
        c = D @ r
        if support:
            c[support] = -np.inf
        j = int(np.argmax(c))
        if c[j] <= tol * f_norm:
            break
        support.append(j)
        coef = nnls(D[support].T, f)
        r = f - D[support].T @ coef
        norms.append(float(np.linalg.norm(r)))
    keep = [i for i, c in enumerate(coef) if c > 0]
    return {"support": [support[i] for i in keep], "coef": np.asarray([coef[i] for i in keep]), "residual": r,
            "residual_norms": norms}


def code_direction(art: "TextBridgeArtifact", f: np.ndarray, k: int, nonneg: bool, sign: int = 1,
                   unit_norm: Optional[float] = None):
    """The SAE code of one direction ``f`` (a clause's bridge output, or condition C's mean difference of the
    marked movies): OMP_k over the artifact's unit atoms (non-negative when ``nonneg``). Returns
    ``(D a, code, residual)``: ``code`` lists atom id, label, ``coef`` (the atom's weight in the unit step that is
    applied, signed; the step is ``D a`` unless ``unit_norm`` says the step is another vector of that norm) and
    ``coef_raw`` (the signed OMP coefficient on ``f``); ``residual`` = ||f - D a|| / ||f||."""
    res = (omp_nonneg if nonneg else omp)(art.atoms, f, k)
    dk = art.atoms[res["support"]].T @ res["coef"] if len(res["support"]) else np.zeros_like(f)
    dn_k = float(unit_norm) if unit_norm else (float(np.linalg.norm(dk)) or 1.0)
    # coef = the atom's weight in the clause's unit step (what is actually applied, times step_norm);
    # coef_raw = the OMP coefficient on f_k. Both carry the clause's sign.
    ck = [{"atom_id": str(art.atom_ids[j]), "label": str(art.atom_labels[j]),
           "coef": float(sign * c / dn_k), "coef_raw": float(sign * c)}
          for j, c in zip(res["support"], res["coef"])]
    fn = float(np.linalg.norm(f))
    rk = float(np.linalg.norm(res["residual"]) / fn) if fn > 0 else 0.0
    return dk, ck, rk


# -- the request ------------------------------------------------------------------------------

_UTOKEN_RE = re.compile(r"[^\W_]+")
_APOSTROPHE_RE = re.compile(r"['\u2019]")  # letters and digits in any script; equals [a-z0-9]+ on ASCII lower case


def parse_clauses(text: str, stoplist: Sequence[str] = ()) -> List[dict]:
    """The grounded text's clauses and signs (``parse_phrases``), with the embedded words re-read by a
    Unicode-aware tokenizer, so that "méně násilí" is not cut to "m n n sil" (cue words are English only)."""
    stop = {str(w).lower() for w in stoplist}
    out = []
    text = unicodedata.normalize("NFC", text or "")  # pasted text may be decomposed (NFD); accents stay in the word
    for clause, sign in parse_request(text):
        clean, _mult, negated = read_intensity(clause)  # intensity words are removed and ignored
        clean = _verb_love_as_cue(clean)  # "I love westerns" -> the cue "want", dropped below; "a love story" keeps "love"
        clean = _APOSTROPHE_RE.sub("", clean)  # "don't" -> "dont" (a cue word), "I'd" -> "id": no "t"/"d" fragments
        if negated:
            sign = -1
        words = [w for w in _UTOKEN_RE.findall(clean.lower()) if w not in _NEGATIVE_CUES and w not in _POSITIVE_CUES
                 and w not in stop]
        if words:
            out.append({"phrase": clause, "query": " ".join(words), "sign": int(sign)})
    return out


def request_step(
    text: str,
    embed: Callable[[str], np.ndarray],
    art: TextBridgeArtifact,
    items: np.ndarray,
    item_rows: Optional[np.ndarray],
    cfg: dict,
    step_norm: float,
    clauses: Optional[Sequence[dict]] = None,
) -> dict:
    """The request's step in ELSA space and everything logged about it.

    ``clauses`` (the block's active clauses, service/text_requests.py) replaces ``text``: each entry is a clause as
    ``parse_clauses`` returns it (``phrase``, ``query``, ``sign``) plus a ``count`` (>= 1, default 1) that repeats its
    step: the step is sum_k count_k s_k step_norm unit(D a_k). With one request (count 1 everywhere) the result is
    bit-identical to ``text``'s: the same clauses in the same order, ``1 * x == x``.

    ``embed(clause)`` returns the sentence embedding (query prompt or not, as ``art.query_prompt`` says; the
    caller decides). Each clause is bridged, coded on its own and moves h by ``step_norm`` along its coded
    direction, with its sign: step = sum_k s_k step_norm unit(D a_k). Returns ``f`` (sum_k s_k f(q~_k)),
    ``D`` (= step / step_norm), ``step``, ``beta`` (kernel only), ``k``, ``nonneg`` (the values used), ``clauses`` (query, sign, residual, code), ``code`` (all clauses' atoms,
    coefficients signed by the clause), ``residual`` (median over clauses of ||f_k - D a_k|| / ||f_k||; 0.0 for
    the dense ablation), ``step_norm`` and ``latency_ms`` (embed, bridge, omp).

    ``cfg["step_per_action"]`` (default off = the rule above): the whole request is ONE step of length step_norm
    (the counts do not lengthen it) and direction unit(sum_k count_k s_k unit(D a_k)), the counts being relative
    weights between the clauses; with one clause (or all clauses in one direction) it is the rule above for count 1. A sum that cancels (relative guard) gives no step."""
    form, dictionary = cfg["form"], cfg["dictionary"]
    if form not in art.forms():
        raise ValueError(f"the artifact has no {form} bridge (it holds {art.forms()}); rebuild with {ARTIFACT_BUILDER}")
    if dictionary != "dense" and dictionary != art.atom_kind:
        raise ValueError(f"text_bridge.dictionary is {dictionary!r}, but the artifact's atoms are {art.atom_kind!r}")
    k = int(cfg.get("k") or art.k)
    nonneg = bool(cfg.get("nonneg", art.nonneg))
    t_embed = t_bridge = t_omp = 0.0
    f = np.zeros(art.atoms.shape[1], dtype=np.float64)
    step = np.zeros_like(f)
    out_clauses, code, residuals = [], [], []
    per_action = bool(cfg.get("step_per_action"))  # one request = one step of the strongest clause's length
    unit_sum = np.zeros_like(f)  # per action: sum_k count_k s_k unit(D a_k)
    counts_in_force, weight_total = [], 0.0
    # Exploratory (OFF in the study): every clause after the first attends within the first clause's pool.
    conditional = bool(cfg.get("conditional_pool")) and form == "kernel"
    w_pool = None
    item_scale = typical_norm(items)  # the reference of the relative guard below
    for idx, p in enumerate(parse_clauses(text, cfg.get("stoplist", ())) if clauses is None else clauses):
        count = int(p.get("count", 1) or 1)
        t0 = time.perf_counter()
        q = centre_query(embed(p["query"]), art.neutral)
        t1 = time.perf_counter()
        pool = "all"
        if form == "linear":
            fk = bridge_linear(q, art)
        elif conditional:
            wk, rows = kernel_attention(q, art, items, item_rows, cfg.get("beta"))
            if w_pool is None:
                w_pool = wk
                centre = art.centre if art.centre is not None else rows.mean(axis=0)
                fk = _project_out_popularity(wk @ rows - centre, art)
            else:
                fk = bridge_kernel_within(w_pool, wk, rows, art)
                pool = "clause 1"
        else:
            fk = bridge_kernel(q, art, items, item_rows, cfg.get("beta"))
        t2 = time.perf_counter()
        if dictionary == "dense":
            dk, ck, rk = fk, [], 0.0
        else:
            dk, ck, rk = code_direction(art, fk, k, nonneg, p["sign"])
        t3 = time.perf_counter()
        t_embed, t_bridge, t_omp = t_embed + t1 - t0, t_bridge + t2 - t1, t_omp + t3 - t2
        f += count * (p["sign"] * fk)  # intensity words are ignored: every clause has weight 1 (times its count)
        dn = float(np.linalg.norm(dk))
        # Relative guard: the clause's target fk is judged against the item vectors it is built from, the coded
        # direction D a against its target fk. An uninformative direction gives no step (and no bars).
        if informative(float(np.linalg.norm(fk)), item_scale) and informative(dn, float(np.linalg.norm(fk))):
            step += count * (p["sign"] * float(step_norm) * dk / dn)
            unit_sum += count * (p["sign"] * dk / dn)
            counts_in_force.append(count)
            weight_total += count
        else:
            ck = []
        if count != 1:  # a repeated clause: the bars show the repeated step
            ck = [{**c, "coef": c["coef"] * count, "coef_raw": c["coef_raw"] * count} for c in ck]
        code += ck
        residuals.append(rk)
        out_clauses.append({"clause": p["phrase"], "query": p["query"], "sign": int(p["sign"]), "residual": rk,
                            "code": ck, "pool": pool, "count": count})
    action_scale = 1.0
    if per_action:
        # One user action = one step of length step_norm (the shared maximum length eta): its direction is the unit
        # vector of the signed sum, in which the counts are only relative weights. A sum that cancelled (relative
        # guard) gives no step and no bars. Each clause's bars are scaled by the same factor, so they describe the
        # step that is applied.
        sn = float(np.linalg.norm(unit_sum))
        if counts_in_force and informative(sn, weight_total):
            action_scale = 1.0 / sn
            step = float(step_norm) * action_scale * unit_sum
        else:
            action_scale, step = 0.0, np.zeros_like(step)
        for oc in out_clauses:
            oc["code"] = [{**c, "coef": c["coef"] * action_scale, "coef_raw": c["coef_raw"] * action_scale}
                          for c in oc["code"]] if action_scale else []
        code = [c for oc in out_clauses for c in oc["code"]]
    s_norm = float(np.linalg.norm(step))
    return {
        "step_per_action": per_action, "action_scale": action_scale,
        "f": f, "D": step / float(step_norm) if step_norm else step, "step": step, "clauses": out_clauses, "code": code,
        "residual": float(np.median(residuals)) if residuals else 0.0, "step_norm": s_norm,
        "step_norm_clause": float(step_norm),
        "beta": float(cfg.get("beta") or art.beta) if form == "kernel" else None, "k": k, "nonneg": nonneg,
        "conditional_pool": conditional,
        "latency_ms": {"embed": 1e3 * t_embed, "bridge": 1e3 * t_bridge, "omp": 1e3 * t_omp},
    }


def top_shown(code: Sequence[dict], n: int) -> List[dict]:
    """The ``n`` concepts with the largest |net weight|, for the read-only display. Atoms with the same label (the
    slider concept that holds their SAE units) and atoms coded by several clauses are merged: their clause-signed
    weights add (so "more X, less X" shows the net, and a concept appears once)."""
    merged: Dict[str, dict] = {}
    for c in code:
        # ``merge_key`` (the intervention-aware catalogue: the atom itself) keeps features with equal labels apart
        key = str(c.get("merge_key") or c.get("label", c.get("atom_id")))
        m = merged.setdefault(key, {**c, "coef": 0.0, "atoms": []})
        m["coef"] += float(c["coef"])
        if c.get("atom_id") not in m["atoms"]:
            m["atoms"].append(c.get("atom_id"))
    kept = [m for m in merged.values() if abs(m["coef"]) > 1e-12]  # a concept that cancelled out is not a bar
    return sorted(kept, key=lambda c: -abs(c["coef"]))[: int(n)]


def default_step_norm(centroids: np.ndarray, beta: float) -> float:
    """One full slider step: the median over concepts of beta * ||delta_c||."""
    return float(beta) * float(np.median(np.linalg.norm(np.asarray(centroids, dtype=np.float64), axis=1)))


def check_artifact(art: TextBridgeArtifact, encoder: Optional[str], item_ids: Sequence[int], d_item: int) -> Optional[np.ndarray]:
    """Validate against the server; returns ``item_rows`` for the kernel rows (None without a kernel)."""
    if art.encoder != (encoder or ""):
        raise ValueError(f"the text-bridge artifact was built with {art.encoder}, but STEERING_TEXT_ENCODER is {encoder}")
    if art.atoms.shape[1] != d_item:
        raise ValueError(f"the artifact's atoms have dimension {art.atoms.shape[1]}, the item embeddings {d_item}")
    if art.x is None:
        return None
    index_of: Dict[int, int] = {int(m): i for i, m in enumerate(item_ids)}
    rows = np.array([index_of.get(int(m), -1) for m in art.movie_ids], dtype=np.int64)
    if not (rows >= 0).any():
        raise ValueError(f"no movie of the text-bridge artifact is in the catalogue; rebuild it with {ARTIFACT_BUILDER}")
    return rows
