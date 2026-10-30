"""Runtime wiring of latent share steering (``latent_steering.py``) into the app.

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
finds the tag terms a phrase means; their tag contrasts give the meaning).
Each part is cached as ``data/text_map_<model>_<dataset>_<encoder>_<part>.npz``
(the fusion reuses the prototype and words parts).
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..constants import DEFAULT_DATASET_VARIANT, SLIDER_AMPLIFICATION
from .latent_steering import (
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
from .semantic_registry import load_semantic_clusters

_RUNTIMES: Dict[str, "LatentRuntime"] = {}
_LOCK = threading.Lock()
TEXT_MAP_KINDS = ("fusion", "prototype", "ridge", "words")


class LatentRuntime:
    def __init__(self, recommender, model_id: str, dataset_variant: str = DEFAULT_DATASET_VARIANT):
        self.slider_scale = float(SLIDER_AMPLIFICATION)
        sae = recommender.sae_model
        weights = {name: p.detach().cpu().numpy() for name, p in sae.named_parameters()}
        registry = load_semantic_clusters(model_id)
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
        self.steering = ShareSteering(
            self.item_embeddings,
            weights["encoder_w"],
            weights["encoder_b"],
            weights["decoder_w"],
            weights["decoder_b"],
            sae.k,
            self.item_codes,
            self.cluster_map,
        )
        dataset_dir = os.path.join(recommender.server_dir, "static", "datasets", dataset_variant)
        self.tags_csv = os.path.join(dataset_dir, "tags.csv")
        self.movies_csv = os.path.join(dataset_dir, "movies.csv")
        self.ratings_csv = os.path.join(dataset_dir, "ratings.csv")
        self.plots_csv = os.path.join(dataset_dir, "plots.csv")
        self.text_encoder = os.environ.get("STEERING_TEXT_ENCODER", "").strip() or None
        self.text_map_kind = os.environ.get("STEERING_TEXT_MAP", "fusion").strip().lower()
        if self.text_map_kind not in TEXT_MAP_KINDS:
            self.text_map_kind = "fusion"
        # A prefix: every part of a map is cached as <prefix>_<part>.npz.
        self.text_map_cache = os.path.join(
            recommender.data_dir,
            f"text_map_{model_id}_{dataset_variant}_{(self.text_encoder or '').split('/')[-1]}",
        )
        self.index_cache = os.path.join(recommender.data_dir, f"text_index_{dataset_variant}.npz")
        self.gram_cache = os.path.join(
            recommender.data_dir, f"concept_gram_{model_id}_{dataset_variant}.npz"
        )
        self._grounder: Optional[TextGrounder] = None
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
        with self._lock:
            if self._grounder is None:
                if os.path.exists(self.index_cache):
                    index = TermIndex.load(self.index_cache)
                else:
                    index = build_term_index(self.tags_csv, self.movies_csv)
                    index.save(self.index_cache)
                grounder = TextGrounder(
                    self.item_ids,
                    index,
                    self.titles,
                    self.item_codes,
                    self.cluster_map,
                    self.labels,
                    concepts=self.concepts,
                )
                if self.text_encoder:
                    # The word map is fitted on the grounder's own term weights.
                    grounder.text_map, grounder.encode = self._text_map(grounder)
                self._grounder = grounder
            return self._grounder

    def _text_map(self, grounder: Optional[TextGrounder] = None):
        """The sentence encoder and its map onto the concepts (built once, cached).
        The words and fusion maps need ``grounder`` for the term contrasts."""
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.text_encoder, device="cpu")
        query_prefix, doc_prefix = encoder_prefixes(self.text_encoder)
        cluster_ids = [str(c) for c in self.cluster_map]

        def embed(texts, prefix):
            return model.encode(
                [prefix + t for t in texts], batch_size=64, normalize_embeddings=True
            )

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

        if self.text_map_kind == "words":
            text_map = words_map()
        elif self.text_map_kind == "fusion":
            text_map = FusionConceptMap(documents_map(PrototypeConceptMap), words_map())
        else:
            text_map = documents_map(
                PrototypeConceptMap if self.text_map_kind == "prototype" else TextConceptMap
            )
        return text_map, lambda text: embed([text], query_prefix)[0]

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

    # -- slider values ------------------------------------------------------
    def cluster_values(self, neuron_adjustments: Dict) -> Dict[str, float]:
        """Neuron map from the iteration controller -> slider value per cluster.

        The controller expands a cluster's slider value v to every neuron of the
        cluster as v * SLIDER_AMPLIFICATION (and accumulates across iterations),
        so the cluster value is the mean neuron value divided by that factor."""
        sums, counts = defaultdict(float), defaultdict(int)
        for nid, value in (neuron_adjustments or {}).items():
            cluster = self.steering.neuron_to_cluster.get(int(nid))
            if cluster is not None:
                sums[cluster] += float(value)
                counts[cluster] += 1
        return {
            c: float(np.clip(sums[c] / counts[c] / self.slider_scale, -1.0, 1.0))
            for c in sums
            if abs(sums[c]) > 1e-9
        }

    # -- the three entry points ----------------------------------------------
    def rank(self, seed, neuron_adjustments: Dict, alpha_max: float) -> dict:
        state = self.steering.user_state(np.asarray(seed, dtype=np.float64))
        values = self.cluster_values(neuron_adjustments)
        z_new = (
            self.steering.edit_from_cluster_values(state.z, values, alpha_max)
            if values
            else state.z
        )
        return {
            "base_scores": self.steering.scores(state),
            "scores": self.steering.scores(state, z_new),
            "cluster_values": values,
            # Half the L1 change relative to the profile mass: the share of the
            # profile moved (total-variation distance when only raising).
            "moved_share": float(0.5 * np.abs(z_new - state.z).sum() / max(state.z.sum(), 1e-12)),
        }

    def ground(self, text: str) -> List[dict]:
        phrases = ground_request(text, self.grounder)
        for phrase in phrases:
            movie_ids = [self.item_ids[i] for i in phrase.pop("evidence", [])]
            phrase["evidence"] = [
                {"movie_id": m, "title": self.titles.get(m, str(m))} for m in movie_ids
            ]
            phrase["words"] = [
                {"term": t, "p": round(float(p), 2)} for t, p in phrase.get("words", [])
            ]
        return phrases

    def suggest(self, seed, alpha_max: float, exclude_movie_ids: Iterable[int] = ()) -> List[dict]:
        state = self.steering.user_state(np.asarray(seed, dtype=np.float64))
        exclude = [self.index_of[int(m)] for m in exclude_movie_ids if int(m) in self.index_of]
        rows = self.suggestions.suggest(state, alpha_max, exclude_items=exclude)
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
