"""Study config normalization and active-model resolution."""

from flask import session

from .constants import (
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_CONSTRAINED_SUBSET_TAU,
    DEFAULT_DATASET_VARIANT,
    DEFAULT_FEATURE_SELECTION_ALGORITHM,
    DEFAULT_LATENT_ADDITIVE_BETA,
    DEFAULT_LATENT_CENTROID_BETA,
    DEFAULT_LATENT_ENCODER_BETA,
    DEFAULT_LATENT_PERTURBATION_ALPHA,
    DEFAULT_EXAMPLE_STEP,
    DEFAULT_LATENT_SHARE_ALPHA_MAX,
    DEFAULT_RERANKING_STRATEGY,
    DEFAULT_SELECTION_SIGNAL_WEIGHT,
    DEFAULT_SELECTION_SIGNAL_WEIGHT_WITH_FEATURE_CONTROLS,
    DEFAULT_SLIDER_POOL,
    DEFAULT_STEERING_MODE,
    DEFAULT_TEXT_BRIDGE,
    DEFAULT_TEXT_CENTROID,
    DEFAULT_TEXT_COMPOSITION_MODE,
    DEFAULT_TOPK_SAE_MODEL_ID,
    SUPPORTED_DATASET_VARIANTS,
    SUPPORTED_FEATURE_SELECTION_ALGORITHMS,
    SUPPORTED_RERANKING_STRATEGIES,
    SUPPORTED_SLIDER_POOLS,
    SUPPORTED_STEERING_MODES,
    SUPPORTED_TEXT_COMPOSITION_MODES,
    UNIT_SLIDER_POOLS,
    EXAMPLE_STEP_ACTS,
    TEXT_BRIDGE_DICTIONARIES,
    TEXT_BRIDGE_FORMS,
    TEXT_EVIDENCE_CHOICES,
    Modalities,
    default_text_map,
    get_default_models,
)
from .modalities.examples import DEFAULT_EXAMPLE_TOP_K, DEFAULT_EXAMPLE_WEIGHT
from .modalities.text import DEFAULT_TEXT_TOP_K, DEFAULT_TEXT_WEIGHT
from .modalities.toggles import DEFAULT_TOGGLE_WEIGHT


def approach_label(idx: int) -> str:
    if 0 <= idx < 26:
        return f"Approach {chr(65 + idx)}"
    return f"Approach {idx + 1}"


def normalize_steering_mode(mode: str) -> str:
    mode = (mode or DEFAULT_STEERING_MODE).strip().lower()
    if mode in SUPPORTED_STEERING_MODES:
        return mode
    return DEFAULT_STEERING_MODE


def derive_steering_mode_from_modalities(
    raw_modalities=None, fallback: str = DEFAULT_STEERING_MODE
) -> str:
    if isinstance(raw_modalities, str):
        raw_modalities = [raw_modalities]
    modalities = {
        str(item or "").strip().lower() for item in raw_modalities or [] if str(item or "").strip()
    }
    has_sliders = Modalities.SLIDERS in modalities
    has_toggles = Modalities.TOGGLES in modalities
    has_text = Modalities.TEXT in modalities
    has_examples = Modalities.EXAMPLES in modalities
    if has_toggles:
        return Modalities.TOGGLES
    if has_sliders and has_text:
        return Modalities.HYBRID
    if has_sliders:
        return Modalities.SLIDERS
    if has_text:
        return Modalities.TEXT
    if has_examples:
        return Modalities.EXAMPLES  # condition C: the marks on the movie cards are the control
    if modalities <= {Modalities.RESET} or not modalities:
        return Modalities.NONE if raw_modalities is not None else normalize_steering_mode(fallback)
    return normalize_steering_mode(fallback)


def derive_enabled_modalities(mode: str, raw_modalities=None) -> list:
    mode = normalize_steering_mode(mode)
    if isinstance(raw_modalities, str):
        raw_modalities = [raw_modalities]
    normalized = []
    for item in raw_modalities or []:
        value = str(item or "").strip().lower()
        if value:
            normalized.append(value)
    if not normalized:
        if mode == Modalities.NONE:
            normalized = []
        elif mode == Modalities.TEXT:
            normalized = [Modalities.TEXT, Modalities.RESET]
        elif mode == Modalities.TOGGLES:
            normalized = [Modalities.TOGGLES, Modalities.RESET]
        elif mode == Modalities.HYBRID:
            normalized = [Modalities.SLIDERS, Modalities.TEXT, Modalities.RESET]
        elif mode == Modalities.EXAMPLES:
            normalized = [Modalities.EXAMPLES, Modalities.RESET]
        else:
            normalized = [Modalities.SLIDERS, Modalities.RESET]
    deduped = []
    for item in normalized:
        if item == Modalities.TOGGLES and Modalities.SLIDERS in deduped:
            deduped = [existing for existing in deduped if existing != Modalities.SLIDERS]
        if item == Modalities.SLIDERS and Modalities.TOGGLES in deduped:
            deduped = [existing for existing in deduped if existing != Modalities.TOGGLES]
        if item not in deduped:
            deduped.append(item)
    return deduped


def normalize_feature_selection_algorithm(algorithm: str) -> str:
    algorithm = (algorithm or DEFAULT_FEATURE_SELECTION_ALGORITHM).strip().lower()
    if algorithm in SUPPORTED_FEATURE_SELECTION_ALGORITHMS:
        return algorithm
    return DEFAULT_FEATURE_SELECTION_ALGORITHM


def normalize_slider_pool(pool) -> str:
    pool = str(pool or DEFAULT_SLIDER_POOL).strip().lower()
    if pool in SUPPORTED_SLIDER_POOLS:
        return pool
    return DEFAULT_SLIDER_POOL


#: The steering modes whose page offers concept controls by hand (the slider or toggle grid and the concept search).
SLIDER_OFFERING_MODES = (Modalities.SLIDERS, Modalities.TOGGLES, Modalities.HYBRID)


def slider_registry_of(conf) -> str:
    """The cluster registry the study's concepts come from (study option ``slider_pool``): "concept" (the 668 concepts of
    the first naming round; "all" and "not_mixed") or "unit" (every SAE unit its own concept, named by the second round;
    "units_all" and "units_not_mixed"). One study uses one registry everywhere: the sliders, the search, the pool check,
    the step, the bars of T and C, the log."""
    from .recommendation.semantic_registry import REGISTRY_CONCEPT, REGISTRY_UNIT

    pool = normalize_slider_pool((conf or {}).get("slider_pool"))
    return REGISTRY_UNIT if pool in UNIT_SLIDER_POOLS else REGISTRY_CONCEPT


def registry_kw(conf) -> dict:
    """``{"registry": "unit"}`` for a single-unit study, ``{}`` otherwise: keyword arguments for ``load_semantic_clusters``
    and the like, so that every call of a concept study keeps its old form."""
    registry = slider_registry_of(conf)
    return {} if registry == "concept" else {"registry": registry}


def slider_pool_of(conf, model):
    """The concept ids this approach may offer as sliders (study option ``slider_pool``), or None = every concept
    of the registry: the default "all", and every approach that offers no concept by hand (text, examples, none; their
    read-only bars explain a step and may name any concept). A single-unit study always names its ids, "units_all"
    included (so that a concept id, "cluster_<n>", is refused)."""
    pool = normalize_slider_pool((conf or {}).get("slider_pool"))
    if pool == DEFAULT_SLIDER_POOL:
        return None
    if normalize_steering_mode((model or {}).get("steering_mode")) not in SLIDER_OFFERING_MODES:
        return None
    from .recommendation.semantic_registry import load_slider_pool

    return load_slider_pool(pool, (model or {}).get("sae") or DEFAULT_TOPK_SAE_MODEL_ID)


def normalize_text_composition_mode(mode) -> str:
    mode = str(mode or DEFAULT_TEXT_COMPOSITION_MODE).strip().lower()
    if mode in SUPPORTED_TEXT_COMPOSITION_MODES:
        return mode
    return DEFAULT_TEXT_COMPOSITION_MODE


def normalize_text_evidence(kind, default=None) -> str:
    """How grounded text maps a phrase onto the concepts (``text_evidence``):
    fusion, prototype, ridge, words or the text evidence t0 / t1 / t2. Unknown
    or empty -> ``default`` (the study's value for an approach), else the
    server's STEERING_TEXT_MAP, else fusion."""
    kind = str(kind or "").strip().lower()
    if kind in TEXT_EVIDENCE_CHOICES:
        return kind
    return default if default in TEXT_EVIDENCE_CHOICES else default_text_map()


def normalize_text_centroid(raw, default=None) -> dict:
    """The knobs of ``text_evidence = "text-centroid"`` (design A): ``raw`` over ``default`` (the
    study's value for an approach) over DEFAULT_TEXT_CENTROID. Bad values fall back one level."""
    base = dict(DEFAULT_TEXT_CENTROID)
    for layer in (default, raw):
        if not isinstance(layer, dict):
            continue
        for key in base:
            if key not in layer:
                continue
            value = layer[key]
            try:
                if key in ("k", "readback_top", "evidence_movies"):
                    value = int(value)
                    if value < 1:
                        continue
                elif key == "softmax_tau":
                    value = float(value)
                    if not value > 0:
                        continue
                elif key == "source":
                    value = str(value).strip().lower()
                    if value not in ("reviews", "doc"):
                        continue
                elif key == "weights":
                    value = str(value).strip().lower()
                    if value not in ("uniform", "softmax"):
                        continue
                elif key == "snap_to_sliders":
                    value = value is True or str(value).strip().lower() in ("true", "1", "yes")
                elif key == "stoplist":
                    if isinstance(value, str):
                        value = value.replace(",", " ").split()
                    value = tuple(str(w).strip().lower() for w in value if str(w).strip())
            except (TypeError, ValueError):
                continue
            base[key] = value
    base["stoplist"] = tuple(base["stoplist"])
    return base


def normalize_text_bridge(raw, default=None) -> dict:
    """The knobs of ``text_evidence = "text-bridge"``: ``raw`` over ``default`` (the study's value for an
    approach) over DEFAULT_TEXT_BRIDGE (the frozen values). Bad values fall back one level."""
    base = dict(DEFAULT_TEXT_BRIDGE)
    for layer in (default, raw):
        if not isinstance(layer, dict):
            continue
        for key in base:
            if key not in layer:
                continue
            value = layer[key]
            try:
                if key in ("k", "top_n"):
                    value = int(value)
                    if value < 1:
                        continue
                elif key == "beta":
                    if value is not None:
                        value = float(value)
                        if not value > 0:
                            continue
                elif key in ("nonneg", "conditional_pool"):
                    if not isinstance(value, bool):
                        continue
                elif key == "step_norm":
                    if value is not None:
                        value = float(value)
                        if not value > 0:
                            continue
                elif key == "form":
                    value = str(value).strip().lower()
                    if value not in TEXT_BRIDGE_FORMS:
                        continue
                elif key == "dictionary":
                    value = str(value).strip().lower()
                    if value not in TEXT_BRIDGE_DICTIONARIES:
                        continue
                elif key == "stoplist":
                    if isinstance(value, str):
                        value = value.replace(",", " ").split()
                    value = tuple(str(w).strip().lower() for w in value if str(w).strip())
            except (TypeError, ValueError):
                continue
            base[key] = value
    base["stoplist"] = tuple(base["stoplist"])
    return base


def normalize_example_step(raw, default=None) -> dict:
    """The knobs of condition C (``example_step``): ``raw`` over ``default`` (the study's value) over
    DEFAULT_EXAMPLE_STEP (the text bridge's frozen code). Bad values fall back one level."""
    base = dict(DEFAULT_EXAMPLE_STEP)
    for layer in (default, raw):
        if not isinstance(layer, dict):
            continue
        for key in base:
            if key not in layer:
                continue
            value = layer[key]
            try:
                if key in ("k", "top_n"):
                    value = int(value)
                    if value < 1:
                        continue
                elif key == "nonneg":
                    if not isinstance(value, bool):
                        continue
                elif key == "step_norm":
                    if value is not None:
                        value = float(value)
                        if not value > 0:
                            continue
                elif key == "act":
                    value = str(value).strip().lower()
                    if value not in EXAMPLE_STEP_ACTS:
                        continue
                elif key == "dictionary":
                    value = str(value).strip().lower()
                    if value not in TEXT_BRIDGE_DICTIONARIES or value == "dense":  # C's bars need a code
                        continue
            except (TypeError, ValueError):
                continue
            base[key] = value
    return base


def normalize_reranking_strategy(strategy) -> str:
    strategy = str(strategy or DEFAULT_RERANKING_STRATEGY).strip().lower()
    if strategy in SUPPORTED_RERANKING_STRATEGIES:
        return strategy
    return DEFAULT_RERANKING_STRATEGY


def get_reranking_settings(conf: dict, model_cfg: dict):
    """Study-level reranking strategy plus its parameters. Strategy-specific
    knobs live on the approach and fall back to study level, then constants."""
    conf = conf or {}
    model_cfg = model_cfg or {}

    def knob(name, default):
        return float(model_cfg.get(name, conf.get(name, default)))

    strategy = normalize_reranking_strategy(conf.get("reranking_strategy"))
    params = {
        "latent_perturbation_alpha": knob(
            "latent_perturbation_alpha", DEFAULT_LATENT_PERTURBATION_ALPHA
        ),
        "constrained_subset_tau": knob("constrained_subset_tau", DEFAULT_CONSTRAINED_SUBSET_TAU),
        "latent_share_alpha_max": knob("latent_share_alpha_max", DEFAULT_LATENT_SHARE_ALPHA_MAX),
        "latent_additive_beta": knob("latent_additive_beta", DEFAULT_LATENT_ADDITIVE_BETA),
        "latent_centroid_beta": knob("latent_centroid_beta", DEFAULT_LATENT_CENTROID_BETA),
        "latent_encoder_beta": knob("latent_encoder_beta", DEFAULT_LATENT_ENCODER_BETA),
    }
    registry = slider_registry_of(conf)
    if registry != "concept":  # single-unit sliders: the recommender reads the sliders' ids as units (rank(registry=))
        params["slider_registry"] = registry
    return strategy, params


def normalize_dataset_variant(dataset_id: str) -> str:
    dataset_id = (dataset_id or DEFAULT_DATASET_VARIANT).strip().lower()
    if dataset_id in SUPPORTED_DATASET_VARIANTS:
        return dataset_id
    return DEFAULT_DATASET_VARIANT


def default_selection_signal_weight(steering_mode: str) -> float:
    mode = normalize_steering_mode(steering_mode)
    if mode in {Modalities.SLIDERS, Modalities.HYBRID, Modalities.TOGGLES, Modalities.EXAMPLES}:
        return DEFAULT_SELECTION_SIGNAL_WEIGHT_WITH_FEATURE_CONTROLS
    return DEFAULT_SELECTION_SIGNAL_WEIGHT


def selection_signal_weight_of(conf: dict, model: dict) -> float:
    """How strongly the movies a participant selects feed the next list (the approach's
    ``selection_signal_weight``, else the study's, else 0.5). 0 = selections are an outcome only."""
    conf = conf or {}
    return float((model or {}).get("selection_signal_weight", conf.get("selection_signal_weight", 0.5)))


def selections_feed_recommendations(conf: dict, model: dict) -> bool:
    """False at weight 0: no code path may let a selection change the profile (seed, genres, examples)."""
    return selection_signal_weight_of(conf, model) > 0


def get_study_dataset_variant(conf: dict) -> str:
    return normalize_dataset_variant((conf or {}).get("dataset"))


def list_size_error(conf):
    """A clear message when the configured number of movies per list is not an even whole number, else None.
    The list is shown in full rows (study.css, layoutGrid), so only even numbers are offered. Absent = default 20."""
    raw = (conf or {}).get("num_recommendations")
    if raw is None:
        return None
    try:
        if isinstance(raw, bool) or (isinstance(raw, float) and raw != int(raw)):
            raise ValueError
        n = int(raw)
    except (TypeError, ValueError):
        return "Movies per list must be a whole number; use an even number such as 20."
    if n < 2 or n % 2:
        return "Movies per list must be an even number of at least 2 (the list is shown in full rows); use 20, for example."
    return None


def normalize_study_config(conf):
    conf = dict(conf or {})
    conf["skip_participation_details"] = conf.get("skip_participation_details", True)
    conf["disable_demographics"] = conf.get("disable_demographics", True)
    conf["show_general_features"] = conf.get("show_general_features", False)
    conf["dataset"] = normalize_dataset_variant(conf.get("dataset"))
    conf["randomize_approach_order"] = bool(conf.get("randomize_approach_order", True))
    conf["text_steering_top_k"] = max(1, int(conf.get("text_steering_top_k", DEFAULT_TEXT_TOP_K)))
    conf["example_selection_top_k"] = max(
        1, int(conf.get("example_selection_top_k", DEFAULT_EXAMPLE_TOP_K))
    )
    conf["use_selected_movies_as_examples"] = bool(
        conf.get("use_selected_movies_as_examples", False)
    )
    conf["toggle_default_weight"] = float(conf.get("toggle_default_weight", DEFAULT_TOGGLE_WEIGHT))
    conf["text_steering_weight"] = float(conf.get("text_steering_weight", DEFAULT_TEXT_WEIGHT))
    conf["example_selection_weight"] = float(
        conf.get("example_selection_weight", DEFAULT_EXAMPLE_WEIGHT)
    )
    conf["selection_signal_weight"] = float(
        conf.get(
            "selection_signal_weight",
            default_selection_signal_weight(conf.get("steering_mode", DEFAULT_STEERING_MODE)),
        )
    )
    conf["feature_selection_algorithm"] = normalize_feature_selection_algorithm(
        conf.get("feature_selection_algorithm")
    )
    conf["slider_pool"] = normalize_slider_pool(conf.get("slider_pool"))
    raw_text_cfg = conf.get("text_steering") if isinstance(conf.get("text_steering"), dict) else {}
    conf["text_steering"] = {
        "composition_mode": normalize_text_composition_mode(
            (raw_text_cfg or {}).get("composition_mode")
        ),
        "max_query_chars": int((raw_text_cfg or {}).get("max_query_chars") or 200),
    }
    conf["reranking_strategy"] = normalize_reranking_strategy(conf.get("reranking_strategy"))
    conf["text_evidence"] = normalize_text_evidence(conf.get("text_evidence"))
    conf["text_centroid"] = normalize_text_centroid(conf.get("text_centroid"))
    conf["text_bridge"] = normalize_text_bridge(conf.get("text_bridge"))
    conf["example_step"] = normalize_example_step(conf.get("example_step"))

    legacy_mode = normalize_steering_mode(conf.get("steering_mode", DEFAULT_STEERING_MODE))
    conf["enabled_modalities"] = derive_enabled_modalities(
        legacy_mode,
        conf.get("enabled_modalities"),
    )
    raw_models = conf.get("models") or []
    if not raw_models:
        raw_models = get_default_models()
        if not conf.get("enable_comparison", False):
            raw_models = raw_models[:1]

    models = []
    for idx, raw_model in enumerate(raw_models):
        model = dict(raw_model or {})
        model["id"] = model.get("id") or f"approach_{idx + 1}"
        model["name"] = model.get("name") or approach_label(idx)
        model["base"] = model.get("base") or DEFAULT_BASE_MODEL_ID
        model["sae"] = model.get("sae") or DEFAULT_TOPK_SAE_MODEL_ID
        raw_enabled_modalities = model.get("enabled_modalities", conf["enabled_modalities"])
        model["steering_mode"] = derive_steering_mode_from_modalities(
            raw_enabled_modalities,
            fallback=model.get("steering_mode", legacy_mode),
        )
        model["enabled_modalities"] = derive_enabled_modalities(
            model["steering_mode"],
            raw_enabled_modalities,
        )
        model["feature_selection_algorithm"] = normalize_feature_selection_algorithm(
            model.get("feature_selection_algorithm", conf["feature_selection_algorithm"])
        )
        model["text_steering_top_k"] = max(
            1,
            int(model.get("text_steering_top_k", conf["text_steering_top_k"])),
        )
        model["example_selection_top_k"] = max(
            1,
            int(model.get("example_selection_top_k", conf["example_selection_top_k"])),
        )
        model["use_selected_movies_as_examples"] = bool(
            model.get("use_selected_movies_as_examples", conf["use_selected_movies_as_examples"])
        )
        model["toggle_default_weight"] = float(
            model.get("toggle_default_weight", conf["toggle_default_weight"])
        )
        model["text_steering_weight"] = float(
            model.get("text_steering_weight", conf["text_steering_weight"])
        )
        model["example_selection_weight"] = float(
            model.get("example_selection_weight", conf["example_selection_weight"])
        )
        model["selection_signal_weight"] = float(
            model.get(
                "selection_signal_weight", default_selection_signal_weight(model["steering_mode"])
            )
        )
        model["text_composition_mode"] = normalize_text_composition_mode(
            model.get("text_composition_mode", conf["text_steering"]["composition_mode"])
        )
        model["text_evidence"] = normalize_text_evidence(
            model.get("text_evidence"), conf["text_evidence"]
        )
        model["text_centroid"] = normalize_text_centroid(
            model.get("text_centroid"), conf["text_centroid"]
        )
        model["text_bridge"] = normalize_text_bridge(model.get("text_bridge"), conf["text_bridge"])
        model["example_step"] = normalize_example_step(model.get("example_step"), conf["example_step"])
        models.append(model)

    conf["models"] = models
    conf["approach_count"] = len(models)
    conf["enable_comparison"] = len(models) > 1

    comparison_mode = (conf.get("comparison_mode") or "").strip().lower()
    if len(models) <= 1:
        comparison_mode = "none"
    elif len(models) > 2:
        # Side-by-side is a strict two-approach contract — there are
        # exactly two recommendation columns, one shared slider grid,
        # one shared text input. With three or more approaches the
        # layout has nowhere to put approach 3+, so the study auto-
        # falls back to sequential and the participant walks approaches
        # one at a time. See design-decisions.md §22.
        comparison_mode = "sequential"
    elif comparison_mode not in {"side_by_side", "sequential"}:
        comparison_mode = "sequential"
    conf["comparison_mode"] = comparison_mode

    if models:
        conf["steering_mode"] = models[0]["steering_mode"]
    else:
        conf["steering_mode"] = legacy_mode

    return conf


def model_page_control(conf, model):
    """(steering_mode, enabled_modalities) the steering page renders for one approach of a sequential study.

    The single place both the steering page and the regression test (every approach renders its control:
    sliders, or the text box) read the control from."""
    conf = conf or {}
    model = model or {}
    mode = model.get("steering_mode", conf.get("steering_mode", DEFAULT_STEERING_MODE))
    modalities = model.get("enabled_modalities", conf.get("enabled_modalities", []))
    return mode, list(modalities or [])


def get_active_model_config(conf, phase_idx=None):
    from .service.participation import get_effective_models

    conf = normalize_study_config(conf)
    models = get_effective_models(conf)
    if not models:
        return {
            "id": "single",
            "name": "Approach A",
            "base": DEFAULT_BASE_MODEL_ID,
            "sae": DEFAULT_TOPK_SAE_MODEL_ID,
            "steering_mode": DEFAULT_STEERING_MODE,
            "enabled_modalities": derive_enabled_modalities(DEFAULT_STEERING_MODE),
            "feature_selection_algorithm": DEFAULT_FEATURE_SELECTION_ALGORITHM,
        }
    if phase_idx is None:
        phase_idx = session.get("current_phase", 0)
    return models[min(max(int(phase_idx), 0), len(models) - 1)]


def get_active_sae_model_id(conf, phase_idx=None):
    model_id = get_active_model_config(conf, phase_idx).get("sae", DEFAULT_TOPK_SAE_MODEL_ID)
    if not model_id or str(model_id).strip().lower() == "none":
        return DEFAULT_TOPK_SAE_MODEL_ID
    return model_id


def get_phase_questionnaire_filename(conf, phase_idx=None):
    conf = normalize_study_config(conf)
    model = get_active_model_config(conf, phase_idx)
    return model.get("phase_questionnaire_file") or conf.get("phase_questionnaire_file")


def get_audit_approach_indices(conf, current_phase: int) -> list:
    """Return the list of approach indices a single steering action affects.

    *Sequential* study (or single-approach study): the action happened in
    exactly one approach, so the list is ``[current_phase]``.

    *Side-by-side* study: there is one shared slider grid + one shared
    text input that drives **both** recommendation columns. From each
    approach's perspective, the action did happen — they just happen
    to share the same underlying delta. So the audit fans the same row
    out to both ``SaeApproachRun`` rows. Without this fan-out, the
    Modalities dashboard would show all steering events under approach 0
    and approach 1 would look like an inert ghost (see design-decisions
    §22).

    The fan-out only applies to *shared* events (slider/toggle
    adjustments, text prompts, example movies, global resets). *Movie
    feedback* (likes / neutrals) is intrinsically per-column — the
    participant clicked one card in one list — and is routed via
    ``list_id`` instead, NOT through this helper.
    """
    conf = normalize_study_config(conf)
    # ``get_effective_models`` would also work but reads the participant's
    # randomised order from Flask session — and we do not need that here
    # because the fan-out decision is purely structural (count + mode).
    # Avoiding the session access keeps the helper testable from any
    # context (including non-request tests).
    models = list(conf.get("models", []))
    if (
        conf.get("comparison_mode") == "side_by_side"
        and conf.get("enable_comparison")
        and len(models) >= 2
    ):
        return [0, 1]
    return [int(current_phase or 0)]


def get_steering_subtitle(steering_mode: str) -> str:
    steering_mode = normalize_steering_mode(steering_mode)
    if steering_mode == Modalities.EXAMPLES:
        return "Mark movies to steer your recommendations."
    if steering_mode == Modalities.TEXT:
        return "Describe what you want to steer your recommendations."
    if steering_mode == Modalities.HYBRID:
        return "Write text or adjust features to steer your recommendations."
    if steering_mode == Modalities.NONE:
        return "Review recommendations and select movies you would watch."
    return "Adjust features to steer your recommendations."


def get_steering_guidance(steering_mode: str) -> str:
    steering_mode = normalize_steering_mode(steering_mode)
    if steering_mode == Modalities.EXAMPLES:
        return (
            "Start by reviewing the current recommendations, then mark movies you want more or less "
            "like before getting updated recommendations."
        )
    if steering_mode == Modalities.TEXT:
        return (
            "Start by reviewing the current recommendations, then describe the kind of "
            "change you want in your own words before getting updated recommendations."
        )
    if steering_mode == Modalities.HYBRID:
        return (
            "Start by reviewing the current recommendations, then either write what you "
            "want or adjust the discovered concepts before getting updated recommendations."
        )
    if steering_mode == Modalities.NONE:
        return (
            "Start by reviewing the current recommendations, select what you would watch, "
            "and then continue to the next recommendation update."
        )
    return (
        "Start by reviewing the current recommendations, adjust the discovered concepts "
        "below, and then get updated recommendations."
    )
