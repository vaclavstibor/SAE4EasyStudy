"""Constants and defaults for the SAE steering plugin."""

import os

try:
    from .recommendation.model_store import DEFAULT_TOPK_SAE_MODEL_ID
except ImportError:
    from model_store import DEFAULT_TOPK_SAE_MODEL_ID


PLUGIN_NAME = "sae_steering"
PLUGIN_VERSION = "0.1.0"
PLUGIN_DESCRIPTION = "SAE-based interpretable and steerable neural recommendations"

DEFAULT_STEERING_MODE = "sliders"
DEFAULT_FEATURE_SELECTION_ALGORITHM = "personalized_grouped_topk"
DEFAULT_BASE_MODEL_ID = "elsa"
DEFAULT_DATASET_VARIANT = "ml-32m-filtered"
DEFAULT_SELECTION_SIGNAL_WEIGHT = 0.5
DEFAULT_SELECTION_SIGNAL_WEIGHT_WITH_FEATURE_CONTROLS = 0.25


class Modalities:
    SLIDERS = "sliders"
    TOGGLES = "toggles"
    TEXT = "text"
    EXAMPLES = "examples"
    RESET = "reset"
    NONE = "none"
    HYBRID = "both"


SUPPORTED_DATASET_VARIANTS = {"ml-32m-filtered"}
SUPPORTED_STEERING_MODES = {
    Modalities.SLIDERS,
    Modalities.TOGGLES,
    Modalities.TEXT,
    Modalities.HYBRID,
    Modalities.NONE,
    # condition C ("clicks"): "more like this" / "less like this" on the movie cards (recommendation/example_step.py)
    Modalities.EXAMPLES,
}
SUPPORTED_FEATURE_SELECTION_ALGORITHMS = {
    "personalized_grouped_topk",
    "global_label_topk",
}

#: Which concepts an approach with concept sliders may offer (study option ``slider_pool``).
#: "intervention_aware" = the catalogue of the naming experiment n4: one slider per SAE feature, named from the effect
#:   of its steering step (456 features for TopKSAE-1024; slider_pools/intervention_aware_<sae>.json; the author's
#:   decision of 2026-12-13 for the three-interface study). It is a catalogue of its own (ids "feature_<n>").
#: The two historical options read the merged concepts (semantic_merged_<sae>.json, ids "cluster_<n>") and are kept
#: for stored studies and reproducibility: "all" = every merged concept (668; the default of a config that names no
#: pool, so that a stored study never changes); "not_mixed" = the merged concepts none of whose SAE units is marked
#: mixed (224 of 668; slider_pools/not_mixed_<sae>.json; the author's decision of 2026-11-28).
DEFAULT_SLIDER_POOL = "all"
INTERVENTION_AWARE_POOL = "intervention_aware"
#: Experimental, for custom configurations only (never a preset): every named SAE feature, one slider per feature
#: (1,023 for TopKSAE-1024: the 456 of the study catalogue plus the 567 others of the same file, which carry limited
#: naming evidence and are shown with a mark). Features are never merged by name.
INTERVENTION_AWARE_ALL_POOL = "intervention_aware_all"
SUPPORTED_SLIDER_POOLS = {"all", "not_mixed", INTERVENTION_AWARE_POOL, INTERVENTION_AWARE_ALL_POOL}

#: The concept catalogue a study steers with; it follows from ``slider_pool`` (recommendation/catalogue.py).
CATALOGUE_MERGED = "merged"
CATALOGUE_INTERVENTION_AWARE = "intervention_aware"
CATALOGUE_INTERVENTION_AWARE_ALL = "intervention_aware_all"

#: How much evidence a feature's name rests on (the ``evidence`` field of a catalogue row): "selected" = a feature of the
#: study catalogue, "limited" = a named feature outside it (shown with a mark, ``semantic_registry.has_limited_evidence``).
EVIDENCE_SELECTED = "selected"
EVIDENCE_LIMITED = "limited"

#: Where a feature stands in the names catalogue, the value of ``name_status`` in the logged rows (service/audit.py):
#: a feature of the study catalogue, one of the other named features (limited naming evidence, shown with a mark) or a
#: feature without a name.
NAME_STATUS_CATALOGUE = "study_catalogue"
NAME_STATUS_LIMITED = "limited_evidence"
NAME_STATUS_UNNAMED = "unnamed"

FUZZY_LABEL_JACCARD_THRESHOLD = 0.65
PROLIFIC_BASE_URL = "https://app.prolific.com/submissions/complete"

TEXT_STEERING_MAX_QUERY_CHARS = 200

#: Server-side gain applied to a slider delta before it is accumulated per
#: neuron (see docs/equations.md §2).
SLIDER_AMPLIFICATION = 2.0

DEFAULT_TEXT_COMPOSITION_MODE = "replace"
#: "accumulate" is the text bridge's mode: the requests in force add up (service/text_requests.py). The old text paths
#: do not know it and treat it as the default (routes/steering/actions.py), so they behave as before.
SUPPORTED_TEXT_COMPOSITION_MODES = {"replace", "add", "intersect", "accumulate"}

DEFAULT_RERANKING_STRATEGY = "feature-conditioned"
SUPPORTED_RERANKING_STRATEGIES = {
    # Adaptive additive blend (the current default). Adds a clamped
    # γ · sae_scores term on top of CF + genre. See sae_recommender.py
    # and docs/equations.md §10.
    "feature-conditioned",
    # Latent-space perturbation. Builds a SAE-derived direction in
    # ELSA's item-embedding space, adds α · direction to the user
    # seed, then ranks with pure CF (no additive SAE term). See
    # docs/equations.md §10.2.
    "latent-perturbation",
    # Hard-constraint filter. Keeps only candidates whose SAE score
    # is at least τ × max(positive sae score), then ranks the
    # surviving subset by base CF + genre. See docs/equations.md §10.3.
    "constrained-subset",
    # Latent share steering (Knots-to-Knobs style). Edits the user's SAE code
    # with signed concept steps -- a step towards = convex combination toward
    # the concept, a step away = the same mass moved away from it -- and decodes
    # the edit with the reconstruction error kept, so no edit = pure ELSA. No genre
    # bonus, gain or clamp. Also switches text steering to grounded concepts and
    # enables steering suggestions. See docs/equations.md §11.
    "latent-share",
    # Latent additive steering (the textbook edit, thesis Eq. 2.11/2.12). Edits
    # the user's SAE code as z' = z + β · Σ v_c p_c, with β in raw activation
    # units and the same for every user: no (1 - A) shrink, no caps, no clip and
    # no re-applied TopK. Decoded like latent-share (reconstruction error kept,
    # so no edit = pure ELSA), with the same grounded text and suggestions.
    # See docs/equations.md §12.
    "latent-additive",
    # Latent centroid steering (the centroid step). Moves the user's ELSA
    # representation towards the centroid of the movies that activate a concept,
    # h' = h + β · Σ v_c δ_c, and expresses the move as the minimum-norm edit of the
    # SAE code that decodes to it, so the same decoding with the error kept applies.
    # Same grounded text and suggestions. See docs/equations.md §13.
    "latent-centroid",
    # Latent encoder steering. Moves h by β · σ_h · Σ v_c d_c, with d_c the
    # centred minimum-norm direction whose encoder pre-activations on the
    # concept's units are exactly the concept's prototype w_c (W_{e,M} d_c = w_c).
    # Same grounded text and suggestions. See docs/equations.md §15.
    "latent-encoder",
    # Latent feature steering (the SAE feature step). Moves h by eta_s * Sum_c v_c unit(Sum_u p_cu d_u): along the
    # unit-length decoder rows of the concept's units, weighted by the concept's prototype p_c. The same mechanism as
    # the text bridge's step (units named, a step in the recommender's space); here the person sets the weights.
    "latent-feature",
}

#: Default α used by the ``latent-perturbation`` strategy. The seed
#: gain ``α · direction`` is small on purpose — strong perturbations
#: easily push the seed off the CF-trained manifold and produce
#: nonsense. Researchers can override via ``conf['latent_perturbation_alpha']``.
DEFAULT_LATENT_PERTURBATION_ALPHA = 0.30

#: Default τ used by the ``constrained-subset`` strategy. Items whose
#: ``sae_score >= τ · max_positive_sae_score`` survive the filter and
#: are ranked by base CF + genre. Setting τ=0 effectively disables the
#: hard constraint (any item with non-negative SAE score passes).
DEFAULT_CONSTRAINED_SUBSET_TAU = 0.25


def get_default_models():
    """Default A/B models if study config is missing."""
    return [
        {
            "id": "approach_a",
            "name": "Approach A",
            "base": DEFAULT_BASE_MODEL_ID,
            "sae": DEFAULT_TOPK_SAE_MODEL_ID,
            "steering_mode": "sliders",
            "feature_selection_algorithm": DEFAULT_FEATURE_SELECTION_ALGORITHM,
        },
        {
            "id": "approach_b",
            "name": "Approach B",
            "base": DEFAULT_BASE_MODEL_ID,
            "sae": DEFAULT_TOPK_SAE_MODEL_ID,
            "steering_mode": "none",
            "feature_selection_algorithm": DEFAULT_FEATURE_SELECTION_ALGORITHM,
        },
    ]

#: Default α_max used by the ``latent-share`` strategy: a slider at its
#: maximum moves this fraction of the user's concept mass into the concept
#: (Knots to Knobs' α; their qualitative example uses 0.15).
DEFAULT_LATENT_SHARE_ALPHA_MAX = 0.20

#: Default β used by the ``latent-additive`` strategy: raw activation units
#: added at a full slider; 3.7 = 0.2 x 18.5, the median SAE-code mass of seeds
#: built from 5 liked movies of dataset users (2000 users with >= 20 likes), so
#: a full slider moves about as much as latent-share's alpha_max = 0.2 for a
#: typical user; unlike latent-share it is not rescaled per user.
DEFAULT_LATENT_ADDITIVE_BETA = 3.7

#: Default β used by the ``latent-centroid`` strategy, in units of the ELSA
#: representation (unit item embeddings): h' = h + β · Σ v_c δ_c. Calibrated so
#: that one full slider replaces on average the same share of the top-20 page
#: as ``latent-share`` at alpha_max = 0.2 on the slider chapter's offline protocol
#: (bench-taste/calibrate_centroid.py, out/calibrate_centroid.txt).
DEFAULT_LATENT_CENTROID_BETA = 2.15

#: Default β used by the ``latent-encoder`` strategy: the step h' = h + β · σ_h ·
#: Σ v_c d_c with σ_h the per-user standard deviation of the SAE input
#: standardisation. 12.0123 gives the same list change as the ``latent-share``
#: operator at alpha_max = 0.2 (bench-taste/out/spike_encoder_step.txt, M3).
DEFAULT_LATENT_ENCODER_BETA = 12.0123

#: Default step length eta_s of the ``latent-feature`` strategy (the config key ``slider_step_norm``): the length of
#: one full slider. It equals the ``step_norm`` of the shipped text-bridge artifact (0.264525), so a slider, a text
#: clause and a click request are equally long by default. The study proposal sets 0.1322625 in its config.
DEFAULT_SLIDER_STEP_NORM = 0.264525

#: Influence-label thresholds (Low below the first, Medium below the second) for
#: the moved share each latent operator reports. latent-share and latent-additive
#: report half the L1 change of the code over its mass, where a full step away is
#: 0.10 (Medium). latent-centroid reports |delta_h| / |h|, where one full slider on
#: the median concept is 0.57 for a typical 5-movie seed (|h| = 0.47) and a quarter
#: slider 0.14, so its bands are set to read the same way: Low / Medium / High.
LATENT_INFLUENCE_THRESHOLDS = {
    "latent-share": (0.05, 0.15),
    "latent-additive": (0.05, 0.15),
    "latent-centroid": (0.30, 0.90),
    # latent-encoder reports |delta_h| / |h| like latent-centroid; the same bands
    # are used until the encoder step's own size has been calibrated.
    "latent-encoder": (0.30, 0.90),
    # latent-feature reports |delta_h| / |h| as well; a full slider is eta_s long (see DEFAULT_SLIDER_STEP_NORM), the
    # same bands are used until its size has been calibrated against the others.
    "latent-feature": (0.30, 0.90),
}

#: Strategies served by the latent backend (``recommendation/latent_runtime.py``):
#: they edit the user's SAE code, rank by ELSA only, ground text on the concept
#: sliders and offer steering suggestions.
LATENT_STRATEGIES = frozenset(
    {"latent-share", "latent-additive", "latent-centroid", "latent-encoder", "latent-feature"}
)

#: Operators with a β knob: (study/approach config key, default).
LATENT_BETA_KNOBS = {
    "latent-additive": ("latent_additive_beta", DEFAULT_LATENT_ADDITIVE_BETA),
    "latent-centroid": ("latent_centroid_beta", DEFAULT_LATENT_CENTROID_BETA),
    "latent-encoder": ("latent_encoder_beta", DEFAULT_LATENT_ENCODER_BETA),
    # latent-feature: its "beta" is the step length itself (no sigma, no direction scale), so it is a length in the
    # recommender's space, like the text step_norm.
    "latent-feature": ("slider_step_norm", DEFAULT_SLIDER_STEP_NORM),
}


def default_latent_beta(operator):
    """The default β of a latent operator (None for latent-share, which has none)."""
    knob = LATENT_BETA_KNOBS.get(str(operator or "").strip().lower())
    return knob[1] if knob else None


def latent_beta(operator, params=None):
    """β of a latent operator from the reranking params, else its default; the one
    place that chooses it (None for latent-share)."""
    knob = LATENT_BETA_KNOBS.get(str(operator or "").strip().lower())
    if knob is None:
        return None
    return float((params or {}).get(knob[0], knob[1]))


def is_latent_strategy(strategy) -> bool:
    """True for a reranking strategy served by the latent backend."""
    return str(strategy or "").strip().lower() in LATENT_STRATEGIES


#: How grounded text maps a phrase onto the concepts when a sentence encoder
#: is set (STEERING_TEXT_ENCODER): the four maps of equations.md §11.3 and the
#: text evidence variants T0-T2 of §14 (read from a prebuilt artifact). A study
#: picks one per approach (``text_evidence``); STEERING_TEXT_MAP is the default.
TEXT_MAP_KINDS = ("fusion", "prototype", "ridge", "words", "t0", "t1", "t2")
TEXT_EVIDENCE_KINDS = ("t0", "t1", "t2")
#: Design A of the thesis (docs/equations.md §16): the request picks example movies, not
#: concepts. Not a concept map, so it is not in TEXT_MAP_KINDS (no grounder is built for it).
TEXT_CENTROID_KIND = "text-centroid"
#: The text -> vector bridge -> SAE steering line (docs/equations.md §17). Also not a concept map.
TEXT_BRIDGE_KIND = "text-bridge"
TEXT_EVIDENCE_CHOICES = TEXT_MAP_KINDS + (TEXT_CENTROID_KIND, TEXT_BRIDGE_KIND)
#: Placeholder defaults of ``text_centroid`` until the thesis gate (PLAN_AMENDMENTS A8) freezes them.
DEFAULT_TEXT_CENTROID = {
    "k": 20,  # movies a phrase picks
    "source": "reviews",  # which per-movie text vectors the artifact holds: "reviews" | "doc"
    "weights": "uniform",  # "uniform" | "softmax" (of the cosine, temperature softmax_tau)
    "softmax_tau": 0.05,
    "stoplist": (
        "i", "id", "want", "give", "show", "me", "some", "any", "please", "something",
        "movie", "movies", "film", "films", "the", "a", "an", "of", "with", "to", "for",
    ),
    "snap_to_sliders": False,  # True: the read-back values act through the centroid step
    "readback_top": 5,  # concepts shown as read-only slider values
    "evidence_movies": 5,  # evidence movies shown per phrase
}
#: Frozen knobs of ``text_bridge`` (bench-taste/out/text_bridge_freeze.txt, PLAN_AMENDMENTS A11; the primary test
#: bench-taste/out/text_bridge_primary.txt passed). Frozen method: kernel bridge (beta 1, clause embedded like a
#: document) + signed OMP, k 20, over the SAE decoder rows. beta and step_norm are read from the artifact (None).
TEXT_BRIDGE_FORMS = ("linear", "kernel")
TEXT_BRIDGE_DICTIONARIES = ("unit", "concept", "decoder", "dense")  # dense = ablation, no SAE
DEFAULT_TEXT_BRIDGE = {
    "form": "kernel",  # frozen: "linear" | "kernel"
    "beta": None,  # kernel attention sharpness on z-scored cosines; None = the artifact's (frozen: 1.0)
    "k": 20,  # frozen: OMP sparsity (atoms per clause)
    "nonneg": False,  # frozen: signed OMP
    "dictionary": "decoder",  # frozen: "unit" | "concept" | "decoder" | "dense"
    "step_norm": None,  # None = the artifact's (frozen: 0.264525 = one full slider step); else a float
    "top_n": 5,  # atoms shown read-only
    # Exploratory, OFF in the study: later clauses attend within the first clause's pool (docs/TEXT_BRIDGE.md).
    "conditional_pool": False,
    "stoplist": (
        "i", "id", "want", "give", "show", "me", "some", "any", "please", "something",
        "movie", "movies", "film", "films", "the", "a", "an", "of", "with", "to", "for",
    ),
}
#: Condition C ("clicks", recommendation/example_step.py; THREEWAY.md): what acts and the code shown read-only.
#: act "dense" = the request's difference of means (mean "more" - mean "less", or against the mean of all movies when
#: one side is empty) acts, "coded" = its SAE code's direction acts (as the text bridge applies). The code and the step
#: norm are the text bridge's frozen ones and stay selectable here (they follow T if its method changes): signed OMP
#: k 20 over the artifact's decoder atoms, 5 bars, step_norm None = the artifact's 0.264525 (one full slider step) per
#: request.
EXAMPLE_STEP_ACTS = ("dense", "coded")
DEFAULT_EXAMPLE_STEP = {
    "act": "dense",
    "k": DEFAULT_TEXT_BRIDGE["k"],
    "nonneg": DEFAULT_TEXT_BRIDGE["nonneg"],
    "dictionary": DEFAULT_TEXT_BRIDGE["dictionary"],
    "top_n": DEFAULT_TEXT_BRIDGE["top_n"],
    "step_norm": DEFAULT_TEXT_BRIDGE["step_norm"],
}
DEFAULT_TEXT_MAP = "fusion"


def default_text_map() -> str:
    """STEERING_TEXT_MAP if it names a kind, else fusion."""
    kind = os.environ.get("STEERING_TEXT_MAP", "").strip().lower()
    return kind if kind in TEXT_MAP_KINDS else DEFAULT_TEXT_MAP
