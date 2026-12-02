"""Runtime wiring of latent share steering (``latent_steering.py``) into the app.
The same runtime serves ``latent-additive``, ``latent-centroid`` and ``latent-encoder``: the operator
is chosen per call.

One ``LatentRuntime`` per SAE model is built lazily from artifacts the plugin
already ships -- item embeddings, the SAE checkpoint, item SAE features and
the semantic clusters -- plus the dataset's ``tags.csv`` / ``movies.csv`` for
the text index and ``ratings.csv`` for the concept EASE behind suggestions
(cached as ``data/text_index_<dataset>.npz`` and
``data/concept_gram_<model>_<dataset>.npz`` after the first build).

Setting ``STEERING_TEXT_ENCODER`` to a sentence-transformers model (e.g.
``BAAI/bge-small-en-v1.5``) grounds word phrases densely instead, through a map
from the encoder's space onto the concepts, chosen by ``STEERING_TEXT_MAP``:
``fusion`` (the default: documents and words together), ``prototype`` (cosine
to each concept's prototype over the movies' documents: title, genres, plot,
tags), ``ridge`` (one ridge map over the documents) or ``words`` (the encoder
finds the tag terms a phrase means; their tag contrasts give the meaning),
or one of the text evidence variants ``t0`` / ``t1`` / ``t2`` (names; +
genres, plot, tags; + reviews of each concept's supporting movies).
Each part is cached as ``data/text_map_<model>_<dataset>_<encoder>_<part>.npz``
(the fusion reuses the prototype and words parts); the evidence variants read
the prebuilt ``..._evidence.npz`` (bench-taste/build_evidence_map.py). A study
can pick the kind per approach (``text_evidence``), so one grounder is kept
per kind; they share the tag index and the encoder.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..constants import (
    DEFAULT_DATASET_VARIANT,
    default_latent_beta,
    DEFAULT_TOPK_SAE_MODEL_ID,
    LATENT_STRATEGIES,
    SLIDER_AMPLIFICATION,
    TEXT_BRIDGE_KIND,
    TEXT_CENTROID_KIND,
    TEXT_EVIDENCE_CHOICES,
    TEXT_EVIDENCE_KINDS,
    TEXT_MAP_KINDS,
    default_text_map,
)
from .latent_steering import (
    EVIDENCE_VARIANTS,
    EvidenceConceptMap,
    ShareSteering,
    SuggestionEngine,
    FusionConceptMap,
    PrototypeConceptMap,
    TermIndex,
    TextConceptMap,
    TextGrounder,
    WordConceptMap,
    build_term_index,
    concept_ease,
    concept_matrix,
    encoder_prefixes,
    ground_request,
    load_titles,
    movie_documents,
    user_concept_gram,
)
from .example_step import block_step as example_block_step
from .semantic_registry import REGISTRY_CONCEPT, REGISTRY_UNIT, load_semantic_clusters
from .text_bridge import (
    ARTIFACT_BUILDER as TEXT_BRIDGE_BUILDER,
    TextBridgeArtifact,
    artifact_path as text_bridge_artifact_path,
    check_artifact as check_text_bridge_artifact,
    default_step_norm as text_bridge_default_step_norm,
    request_step as text_bridge_request_step,
    name_code as text_bridge_name_code,
    top_shown as text_bridge_top_shown,
)
from .text_centroid import (
    ARTIFACT_BUILDER as TEXT_CENTROID_BUILDER,
    TextCentroidArtifact,
    artifact_path as text_centroid_artifact_path,
    check_artifact as check_text_centroid_artifact,
    read_back as text_centroid_read_back,
    request_vector as text_centroid_request_vector,
)

_RUNTIMES: Dict[str, "LatentRuntime"] = {}
_LOCK = threading.Lock()
EVIDENCE_BUILDER = "bench-taste/build_evidence_map.py"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")



_ENCODER_LOCK = threading.RLock()  # serialises the sentence encoder across request threads

def text_map_cache_prefix(data_dir: str, model_id: str, dataset_variant: str, encoder) -> str:
    """Every part of a text map is cached as <prefix>_<part>.npz."""
    return os.path.join(
        data_dir, f"text_map_{model_id}_{dataset_variant}_{(encoder or '').split('/')[-1]}"
    )


def text_evidence_info(
    kind: Optional[str] = None,
    model_id: str = DEFAULT_TOPK_SAE_MODEL_ID,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_dir: Optional[str] = None,
    encoder: Optional[str] = None,
) -> dict:
    """What the create page shows for a text map kind: its sources and, for
    T0-T2, whether the artifact exists plus its stats (no encoder is loaded).
    The defaults are the plugin's data directory and STEERING_TEXT_ENCODER."""
    kind = str(kind or "").strip().lower() or default_text_map()
    data_dir = data_dir or DATA_DIR
    if kind not in TEXT_EVIDENCE_CHOICES:
        raise ValueError(f"unknown text map kind: {kind!r}")
    if encoder is None:
        encoder = os.environ.get("STEERING_TEXT_ENCODER", "").strip()
    info = {"kind": kind, "encoder": encoder or None}
    if kind == TEXT_BRIDGE_KIND:
        path = text_bridge_artifact_path(data_dir, encoder or "")
        info.update(sources=["text-bridge"], artifact=os.path.basename(path))
        if not encoder or not os.path.exists(path):
            info["available"] = False
            info["message"] = (
                "STEERING_TEXT_ENCODER is not set (text-bridge needs the artifact's encoder)."
                if not encoder
                else f"Missing {info['artifact']}: build it with {TEXT_BRIDGE_BUILDER}."
            )
            return info
        art = TextBridgeArtifact.load(path)
        info.update(forms=art.forms(), dictionary=art.atom_kind, n_atoms=int(len(art.atoms)), available=art.encoder == encoder)
        if not info["available"]:
            info["message"] = f"The artifact was built with {art.encoder}; the server encodes with {encoder}."
        return info
    if kind == TEXT_CENTROID_KIND:
        path = text_centroid_artifact_path(data_dir, encoder or "")
        info.update(sources=["text-centroid"], artifact=os.path.basename(path))
        if not encoder or not os.path.exists(path):
            info["available"] = False
            info["message"] = (
                "STEERING_TEXT_ENCODER is not set (text-centroid needs the artifact's encoder)."
                if not encoder
                else f"Missing {info['artifact']}: build it with {TEXT_CENTROID_BUILDER}."
            )
            return info
        art = TextCentroidArtifact.load(path)
        info.update(n_movies=int(len(art.movie_ids)), source=art.source, available=art.encoder == encoder)
        if not info["available"]:
            info["message"] = f"The artifact was built with {art.encoder}; the server encodes with {encoder}."
        return info
    if kind not in TEXT_EVIDENCE_KINDS:
        info.update(sources=[], available=bool(encoder))
        if not encoder:
            info["message"] = "STEERING_TEXT_ENCODER is not set: phrases are matched by TF-IDF."
        return info
    info["sources"] = list(EVIDENCE_VARIANTS[kind])
    path = f"{text_map_cache_prefix(data_dir, model_id, dataset_variant, encoder)}_evidence.npz"
    info["artifact"] = os.path.basename(path)
    if not encoder or not os.path.exists(path):
        info["available"] = False
        info["message"] = (
            "STEERING_TEXT_ENCODER is not set (T0-T2 need the artifact's encoder)."
            if not encoder
            else f"Missing {info['artifact']}: build it with {EVIDENCE_BUILDER}."
        )
        return info
    with np.load(path) as d:
        stats = json.loads(str(d["stats_json"]))
        info["n_concepts"] = int(d["has"].shape[1])
        artifact_encoder = str(d["encoder"])
    info.update(stats, encoder=artifact_encoder, available=artifact_encoder == encoder)
    if not info["available"]:
        info["message"] = (
            f"The artifact was built with {artifact_encoder}; the server encodes with {encoder}."
        )
    return info


class LatentRuntime:
    def __init__(self, recommender, model_id: str, dataset_variant: str = DEFAULT_DATASET_VARIANT):
        self.slider_scale = float(SLIDER_AMPLIFICATION)
        sae = recommender.sae_model
        weights = {name: p.detach().cpu().numpy() for name, p in sae.named_parameters()}
        registry = load_semantic_clusters(model_id)
        self.model_id = model_id
        self.cluster_map = registry["cluster_map"]
        self.labels = {c["cluster_id"]: c["label"] for c in registry["clusters"]}
        self.descriptions = {
            c["cluster_id"]: c.get("description", "") for c in registry["clusters"]
        }
        self.item_ids = [int(x) for x in recommender.item_ids]
        self.index_of = {m: i for i, m in enumerate(self.item_ids)}
        self.item_codes = recommender.item_features.detach().cpu().numpy()
        self.concepts = concept_matrix(self.item_codes, self.cluster_map)
        self.item_embeddings = recommender.item_embeddings.detach().cpu().numpy()
        self._steering_args = (
            self.item_embeddings, weights["encoder_w"], weights["encoder_b"], weights["decoder_w"], weights["decoder_b"],
            sae.k, self.item_codes,
        )
        self.steering = ShareSteering(*self._steering_args, self.cluster_map)
        self._unit_steering: Optional[ShareSteering] = None  # the single-unit registry's, built on first use
        dataset_dir = os.path.join(recommender.server_dir, "static", "datasets", dataset_variant)
        self.tags_csv = os.path.join(dataset_dir, "tags.csv")
        self.movies_csv = os.path.join(dataset_dir, "movies.csv")
        self.ratings_csv = os.path.join(dataset_dir, "ratings.csv")
        self.plots_csv = os.path.join(dataset_dir, "plots.csv")
        self.text_encoder = os.environ.get("STEERING_TEXT_ENCODER", "").strip() or None
        self.text_map_kind = default_text_map()
        self.text_map_cache = text_map_cache_prefix(
            recommender.data_dir, model_id, dataset_variant, self.text_encoder
        )
        self.index_cache = os.path.join(recommender.data_dir, f"text_index_{dataset_variant}.npz")
        self.gram_cache = os.path.join(
            recommender.data_dir, f"concept_gram_{model_id}_{dataset_variant}.npz"
        )
        self._index_grounder: Optional[TextGrounder] = None  # TF-IDF only, shared by every kind
        self._grounders: Dict[str, TextGrounder] = {}
        self._embed_fn = None
        self._text_centroid = None  # (artifact, item_rows), loaded on first use
        self._text_bridge = None  # (artifact, item_rows or None), loaded on first use
        self._suggestions: Optional[SuggestionEngine] = None
        self._titles: Optional[Dict[int, str]] = None
        self._lock = threading.Lock()

    # -- lazily built pieces ----------------------------------------------
    @property
    def titles(self) -> Dict[int, str]:
        if self._titles is None:
            self._titles = load_titles(self.movies_csv)
        return self._titles

    @property
    def grounder(self) -> TextGrounder:
        return self.grounder_for()

    def text_kind(self, kind: Optional[str] = None) -> str:
        kind = str(kind or "").strip().lower() or self.text_map_kind
        if kind not in TEXT_MAP_KINDS:
            raise ValueError(f"unknown text map kind: {kind!r} ({', '.join(TEXT_MAP_KINDS)})")
        return kind

    def grounder_for(self, kind: Optional[str] = None) -> TextGrounder:
        """The grounder of a text map kind (default STEERING_TEXT_MAP), built
        once. Kinds share the TF-IDF index: each is a shallow copy with its
        own map. Without an encoder every non-evidence kind is the TF-IDF one."""
        kind = self.text_kind(kind)
        with self._lock:
            if kind not in self._grounders:
                if self._index_grounder is None:
                    if os.path.exists(self.index_cache):
                        index = TermIndex.load(self.index_cache)
                    else:
                        index = build_term_index(self.tags_csv, self.movies_csv)
                        index.save(self.index_cache)
                    self._index_grounder = TextGrounder(
                        self.item_ids,
                        index,
                        self.titles,
                        self.item_codes,
                        self.cluster_map,
                        self.labels,
                        concepts=self.concepts,
                    )
                base = self._index_grounder
                if self.text_encoder:
                    grounder = copy.copy(base)
                    grounder._embedded = {}
                    # The word map is fitted on the grounder's own term weights.
                    grounder.text_map, grounder.encode = self._text_map(base, kind)
                elif kind in TEXT_EVIDENCE_KINDS:
                    raise ValueError(
                        f"text evidence {kind} needs STEERING_TEXT_ENCODER (the artifact's encoder)"
                    )
                else:
                    grounder = base
                self._grounders[kind] = grounder
            return self._grounders[kind]

    def _evidence_map(self, kind: str) -> EvidenceConceptMap:
        path = f"{self.text_map_cache}_evidence.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"text evidence {kind} needs {path}; build it with {EVIDENCE_BUILDER} "
                f"(for the encoder {self.text_encoder})"
            )
        m = EvidenceConceptMap.load(path, kind, item_ids=self.item_ids)
        if m.encoder != self.text_encoder:
            raise ValueError(
                f"{path} was built with {m.encoder}, "
                f"but STEERING_TEXT_ENCODER is {self.text_encoder}"
            )
        if m.cluster_ids != [str(c) for c in self.cluster_map]:
            raise ValueError(
                f"{path} was built for other concepts; rebuild it with {EVIDENCE_BUILDER}"
            )
        return m

    def _embedder(self):
        """The sentence encoder as ``embed(texts, prefix)`` (built once; one encoder serves every kind)."""
        if self._embed_fn is None:
            from sentence_transformers import SentenceTransformer

            with _ENCODER_LOCK:  # two first requests must not load the model twice
                model = SentenceTransformer(self.text_encoder, device="cpu")

            def _embed(texts, prefix):
                with _ENCODER_LOCK:  # one tokenizer/model shared by gthread request threads
                    return model.encode(
                        [prefix + t for t in texts], batch_size=64, normalize_embeddings=True
                    )

            self._embed_fn = _embed
        return self._embed_fn

    def _text_map(self, grounder: Optional[TextGrounder] = None, kind: Optional[str] = None):
        """The sentence encoder and the kind's map onto the concepts (built once,
        cached). The words and fusion maps need ``grounder`` for the term contrasts."""
        kind = self.text_kind(kind)
        query_prefix, doc_prefix = encoder_prefixes(self.text_encoder)
        cluster_ids = [str(c) for c in self.cluster_map]
        embed = self._embedder()

        def encode(text):
            return embed([text], query_prefix)[0]

        if kind in TEXT_EVIDENCE_KINDS:
            return self._evidence_map(kind), encode

        def query_mean():  # the query side's centre: the mean concept label
            return embed([self.labels[c] for c in self.cluster_map], query_prefix).mean(axis=0)

        def cached(cls, part, valid=lambda m: True):
            path = f"{self.text_map_cache}_{part}.npz"
            if not os.path.exists(path):
                return None, path
            try:
                m = cls.load(path)
            except (KeyError, ValueError, OSError):
                return None, path  # another map kind or an older format: rebuild
            return (m if m.cluster_ids == cluster_ids and valid(m) else None), path

        def documents_map(cls):
            part = "prototype" if cls is PrototypeConceptMap else "ridge"
            # A cache from before the evidence was stored is rebuilt too.
            m, path = cached(cls, part, lambda m: getattr(m, "docs", None) is not None)
            if m is None:
                docs = movie_documents(self.item_ids, self.movies_csv, self.plots_csv, self.tags_csv)
                m = cls.fit(embed(docs, doc_prefix), self.concepts, query_mean(), cluster_ids=cluster_ids)
                m.save(path)
            return m

        def words_map():
            if grounder is None:
                raise ValueError("the word map is fitted on a grounder's term contrasts")
            terms, contrasts = grounder.word_contrasts()
            m, path = cached(WordConceptMap, "words", lambda m: m.terms == terms)
            if m is None:
                m = WordConceptMap.fit(
                    terms,
                    embed(terms, query_prefix),
                    contrasts,
                    grounder.concept_std,
                    query_mean(),
                    cluster_ids=cluster_ids,
                )
                m.save(path)
            return m

        if kind == "words":
            text_map = words_map()
        elif kind == "fusion":
            text_map = FusionConceptMap(documents_map(PrototypeConceptMap), words_map())
        else:
            text_map = documents_map(PrototypeConceptMap if kind == "prototype" else TextConceptMap)
        return text_map, encode

    @property
    def suggestions(self) -> SuggestionEngine:
        with self._lock:
            if self._suggestions is None:
                cluster_ids = [str(c) for c in self.cluster_map]
                gram = None
                if os.path.exists(self.gram_cache):
                    cached = np.load(self.gram_cache)
                    # Stale if the semantic clusters were rebuilt since.
                    if [str(c) for c in cached["cluster_ids"]] == cluster_ids:
                        gram = cached["gram"]
                if gram is None:
                    gram, _ = user_concept_gram(
                        self.ratings_csv,
                        self.index_of,
                        self.item_embeddings,
                        self.steering,
                        self.cluster_map,
                    )
                    np.savez_compressed(
                        self.gram_cache, gram=gram, cluster_ids=np.array(cluster_ids)
                    )
                self._suggestions = SuggestionEngine(
                    self.steering, cluster_ids, concept_ease(gram), self.labels, self.concepts
                )
            return self._suggestions

    # -- the second registry: every unit its own concept (study option slider_pool units_*) ----------------
    def steering_for(self, registry: str = REGISTRY_CONCEPT) -> ShareSteering:
        """The steering of a study's registry. The concept one is ``self.steering`` (unchanged); the unit one is the same
        class over ``unit_<n>`` -> [n], so a single unit's direction follows the concept's rule (its own activation-weighted
        centroid of the movies minus the catalogue mean, ...) and nothing else changes."""
        if registry == REGISTRY_CONCEPT:
            return self.steering
        if registry != REGISTRY_UNIT:
            raise ValueError(f"unknown slider registry: {registry!r}")
        with self._lock:
            if self._unit_steering is None:
                self._unit_steering = ShareSteering(
                    *self._steering_args, load_semantic_clusters(self.model_id, REGISTRY_UNIT)["cluster_map"]
                )
            return self._unit_steering

    def unit_names(self) -> Dict[str, str]:
        """Atom id ("unit_<n>") -> the whole-set name of the unit (looked up at run time, never baked into the artifact)."""
        return {c["cluster_id"]: c["label"] for c in load_semantic_clusters(self.model_id, REGISTRY_UNIT)["clusters"]}

    def _bars(self, out: dict, cfg: dict, registry: str) -> None:
        """``out["shown"]`` (the read-only bars) from ``out["code"]``. Concept study: the artifact's labels, merged by label
        (as always). Single-unit study: every atom named by the unit registry, merged by unit; the logged code carries the
        same names (``code`` of the request and of each clause or round), so one study logs one family of names."""
        n = int(cfg.get("top_n", 5))
        if registry == REGISTRY_CONCEPT:
            out["shown"] = text_bridge_top_shown(out["code"], n)
            return
        names = self.unit_names()
        out["code"] = text_bridge_name_code(out["code"], names)
        for part in list(out.get("clauses") or []) + list(out.get("rounds") or []):
            part["code"] = text_bridge_name_code(part.get("code") or [], names)
        out["shown"] = text_bridge_top_shown(out["code"], n, by_atom=True)

    # -- slider values ------------------------------------------------------
    def cluster_values(self, neuron_adjustments: Dict, registry: str = REGISTRY_CONCEPT) -> Dict[str, float]:
        """Neuron map from the iteration controller -> slider value per cluster.

        The controller expands a cluster's slider value v to every neuron of the
        cluster as v * SLIDER_AMPLIFICATION (and accumulates across iterations),
        so the cluster value is the mean neuron value divided by that factor."""
        sums, counts = defaultdict(float), defaultdict(int)
        steering = self.steering_for(registry)
        for nid, value in (neuron_adjustments or {}).items():
            cluster = steering.neuron_to_cluster.get(int(nid))
            if cluster is not None:
                sums[cluster] += float(value)
                counts[cluster] += 1
        return {
            c: float(np.clip(sums[c] / counts[c] / self.slider_scale, -1.0, 1.0))
            for c in sums
            if abs(sums[c]) > 1e-9
        }

    # -- the three entry points ----------------------------------------------
    def rank(
        self,
        seed,
        neuron_adjustments: Dict,
        alpha_max: float,
        *,
        operator: str = "latent-share",
        beta: Optional[float] = None,
        text_vector=None,
        registry: str = REGISTRY_CONCEPT,
    ) -> dict:
        """Base and steered ELSA scores. ``operator`` is the strategy's edit:
        ``latent-share`` (alpha_max, Section 11.2), ``latent-additive`` (beta,
        Section 12), ``latent-centroid`` (beta, Section 13) or ``latent-encoder``
        (beta, Section 15); beta defaults per operator; with no slider
        value all return the ELSA scores. ``text_vector`` (design A, Section 16) is the
        request's vector in ELSA space: a step operator adds beta * text_vector to its step. ``registry``: whose ids the
        slider values carry, "concept" (default) or "unit" (study option slider_pool units_*)."""
        if operator not in LATENT_STRATEGIES:
            raise ValueError(f"unknown latent operator: {operator!r}")
        if beta is None:
            beta = default_latent_beta(operator)  # each operator's own default (A-23)
        state = self.steering.user_state(np.asarray(seed, dtype=np.float64))
        step = self.steering_for(registry)  # the study's registry: the concepts, or every unit its own concept
        values = self.cluster_values(neuron_adjustments, registry)
        text_shift = None
        if text_vector is not None and operator in ("latent-centroid", "latent-encoder"):
            text_shift = float(beta) * np.asarray(text_vector, dtype=np.float64)
        z_new = (
            step.edit_with_operator(
                state.z, values, operator, alpha_max=alpha_max, beta=beta, state=state
            )
            if values
            else state.z
        )
        if text_shift is not None:
            # The request's step is added to the sliders' step in ELSA space, then decoded as one.
            base_shift = (
                step.step_shift(values, operator, beta, state)
                if values
                else np.zeros_like(state.h)
            )
            z_new = self.steering._edit_from_shift(state, base_shift + text_shift)
        if operator in ("latent-centroid", "latent-encoder"):
            # The step is defined in ELSA space, so its size is reported there:
            # |delta_h| / |h| (the minimum-norm code edit spreads over all units
            # and its L1 size says nothing about the list).
            shift = (
                step.step_shift(values, operator, beta, state)
                if values
                else np.zeros_like(state.h)
            )
            if text_shift is not None:
                shift = shift + text_shift
            moved = float(np.linalg.norm(shift) / max(np.linalg.norm(state.h), 1e-12))
        else:
            # Half the L1 change relative to the profile mass: the share of the
            # profile moved (latent-share: total-variation distance when only
            # raising; latent-additive: 0.5 * beta * sum |v_c| / m).
            moved = float(0.5 * np.abs(z_new - state.z).sum() / max(state.z.sum(), 1e-12))
        return {
            "base_scores": self.steering.scores(state),
            "scores": self.steering.scores(state, z_new),
            "cluster_values": values,
            "moved_share": moved,
        }

    def ground(self, text: str, kind: Optional[str] = None) -> List[dict]:
        """Request -> grounded phrases, with the text map ``kind`` (an
        approach's ``text_evidence``; default STEERING_TEXT_MAP)."""
        phrases = ground_request(text, self.grounder_for(kind))
        for phrase in phrases:
            movie_ids = [self.item_ids[i] for i in phrase.pop("evidence", [])]
            phrase["evidence"] = [
                {"movie_id": m, "title": self.titles.get(m, str(m))} for m in movie_ids
            ]
            phrase["words"] = [
                {"term": t, "p": round(float(p), 2)} for t, p in phrase.get("words", [])
            ]
        return phrases

    def _text_centroid_artifact(self):
        if self._text_centroid is None:
            if not self.text_encoder:
                raise ValueError("text-centroid needs STEERING_TEXT_ENCODER (the artifact's encoder)")
            path = text_centroid_artifact_path(self.text_map_cache_dir, self.text_encoder)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"text-centroid needs {path}; build it with {TEXT_CENTROID_BUILDER}"
                )
            art = TextCentroidArtifact.load(path)
            self._text_centroid = (art, check_text_centroid_artifact(art, self.text_encoder, self.item_ids))
        return self._text_centroid

    def _text_bridge_artifact(self):
        if self._text_bridge is None:
            if not self.text_encoder:
                raise ValueError("text-bridge needs STEERING_TEXT_ENCODER (the artifact's encoder)")
            path = text_bridge_artifact_path(self.text_map_cache_dir, self.text_encoder)
            if not os.path.exists(path):
                raise FileNotFoundError(f"text-bridge needs {path}; build it with {TEXT_BRIDGE_BUILDER}")
            art = TextBridgeArtifact.load(path)
            rows = check_text_bridge_artifact(art, self.text_encoder, self.item_ids, self.steering.items.shape[1])
            self._text_bridge = (art, rows)
        return self._text_bridge

    def text_bridge(self, text: str, cfg: dict, beta: float, clauses=None, registry: str = REGISTRY_CONCEPT) -> dict:
        """Text -> vector bridge -> SAE steering (docs/equations.md §17): the request's step in ELSA space
        (``out["step"]``, norm ``step_norm``), the code and everything logged. ``beta`` is the operator's beta,
        used only for the default step norm (one full slider step). ``clauses`` (the block's active clauses with their
        counts, service/text_requests.py) is bridged clause by clause instead of ``text``. ``registry`` only decides the
        names of the bars and of the logged code (``_bars``); the step is the same."""
        art, item_rows = self._text_bridge_artifact()
        query_prefix, doc_prefix = encoder_prefixes(self.text_encoder)
        if not art.query_prompt:  # the frozen bridge embeds the clause like a document (no query prompt)
            query_prefix = doc_prefix
        embed = self._embedder()
        step_norm = cfg.get("step_norm")
        if step_norm is None:
            step_norm = art.step_norm or text_bridge_default_step_norm(self.steering.centroids, beta)
        out = text_bridge_request_step(
            text, lambda q: embed([q], query_prefix)[0], art, self.steering.items, item_rows, cfg, step_norm,
            clauses=clauses,
        )
        self._bars(out, cfg, registry)
        out["atom_kind"] = art.atom_kind
        return out

    def example_step(self, rounds, cfg: dict, beta: float, registry: str = REGISTRY_CONCEPT) -> dict:
        """Condition C (clicks, recommendation/example_step.py): the block's accumulated step from the marked
        movies (``rounds`` = each request's marks), one full slider step per marked group, coded over the same
        SAE decoder atoms as the text bridge for the read-only bars. ``beta`` only sets the default step norm."""
        art, _rows = self._text_bridge_artifact()
        step_norm = cfg.get("step_norm")
        if step_norm is None:
            step_norm = art.step_norm or text_bridge_default_step_norm(self.steering.centroids, beta)
        if getattr(self, "_catalogue_mean", None) is None:
            self._catalogue_mean = self.steering.items.mean(axis=0)  # the centroid step's "mean of all movies"
        out = example_block_step(rounds, self.steering.items, self.index_of, self._catalogue_mean, art, cfg, step_norm)
        self._bars(out, cfg, registry)
        out["atom_kind"] = art.atom_kind
        return out

    @property
    def text_map_cache_dir(self) -> str:
        return os.path.dirname(self.text_map_cache)

    def text_centroid(self, text: str, cfg: dict) -> dict:
        """Design A (docs/equations.md §16): the request's vector in ELSA space, its evidence movies
        and its read-back onto the concepts, with the knobs ``cfg`` (``text_centroid`` config)."""
        art, item_rows = self._text_centroid_artifact()
        if cfg.get("source") and cfg["source"] != art.source:
            raise ValueError(
                f"text_centroid.source is {cfg['source']!r}, but the artifact holds {art.source!r}; "
                f"set the config or rebuild with {TEXT_CENTROID_BUILDER}"
            )
        query_prefix, _ = encoder_prefixes(self.text_encoder)
        embed = self._embedder()
        out = text_centroid_request_vector(
            text,
            lambda q: embed([q], query_prefix)[0],
            art,
            item_rows,
            self.steering.items,
            cfg,
        )
        n_ev = int(cfg.get("evidence_movies", 5))
        for p in out["phrases"]:
            p["evidence"] = [
                {"movie_id": self.item_ids[r], "title": self.titles.get(self.item_ids[r], str(self.item_ids[r]))}
                for r in p["rows"][:n_ev]
            ]
        rb = text_centroid_read_back(
            out["vector"], self.steering.centroids, self.steering.centroid_ids,
            int(cfg.get("readback_top", 5)),
        )
        out.update(read_back=rb["values"], fidelity=rb["fidelity"], source=art.source)
        return out

    def suggest(
        self,
        seed,
        alpha_max: float,
        exclude_movie_ids: Iterable[int] = (),
        *,
        operator: str = "latent-share",
        beta: Optional[float] = None,
    ) -> List[dict]:
        if beta is None:
            beta = default_latent_beta(operator)
        state = self.steering.user_state(np.asarray(seed, dtype=np.float64))
        exclude = [self.index_of[int(m)] for m in exclude_movie_ids if int(m) in self.index_of]
        rows = self.suggestions.suggest(
            state, alpha_max, exclude_items=exclude, operator=operator, beta=beta
        )
        for row in rows:
            movie_ids = [self.item_ids[i] for i in row.pop("entering_item_indices")]
            row["description"] = self.descriptions.get(row["cluster_id"], "")
            row["preview"] = [
                {"movie_id": m, "title": self.titles.get(m, str(m))} for m in movie_ids[:3]
            ]
        return rows


def get_latent_runtime(recommender, model_id: str) -> LatentRuntime:
    with _LOCK:
        if model_id not in _RUNTIMES:
            recommender.load()
            _RUNTIMES[model_id] = LatentRuntime(recommender, model_id)
        return _RUNTIMES[model_id]
