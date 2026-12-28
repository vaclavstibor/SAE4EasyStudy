"""Study configs the create form starts from.

Each preset is a shipped config file (a file the tests also read), so a study created from the form equals the file
exactly (plus the recruitment fields the form adds: the Prolific completion code, an optional study name only the
researcher sees, the participants needed). "three-way-study" is the form's fixed design, "Interface comparison"
(sliders, text, examples), and the base of its custom configuration; "interface-study" is the earlier two-interface
study (sliders, text), which the form offers only among its legacy configurations.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

PRESETS = (
    {
        "id": "three-way-study",
        "name": "Interface comparison",
        # the approved step (SAE feature step, one step of the common length per action) with the intervention-aware
        # slider catalogue; study_s_t_c.json is the earlier centroid-step configuration (kept for stored studies)
        "source": "qa/configs/study_s_t_c_feature.json",
        # the form's first value of "Participants needed" for this design: the planned sample of the thesis study.
        # A recruitment field, not part of the file; it only sets the target shown on the results page.
        "participants_needed": 60,
    },
    {
        "id": "interface-study",
        "name": "Two-interface study",
        "source": "qa/configs/study_s_vs_t.json",
    },
)

#: How each page control is named in plain words (the create form and the administration page say the same).
CONTROL_WORDS = {
    "sliders": "sliders",
    "text": "text",
    "examples": "examples",
    "both": "sliders and text",
    "toggles": "toggles",
    "none": "no steering",
}


def design_words(config):
    """'3 approaches: sliders, text, examples' for a steering config (what its approaches let participants do)."""
    models = (config or {}).get("models") or []
    if not models:
        return "1 approach: %s" % CONTROL_WORDS.get((config or {}).get("steering_mode", "sliders"), "sliders")
    controls = [CONTROL_WORDS.get(m.get("steering_mode") or (config or {}).get("steering_mode", "sliders"), "?")
                for m in models]
    return "%d approach%s: %s" % (len(models), "" if len(models) == 1 else "es", ", ".join(controls))


def load_study_presets():
    """[{id, name, source, design, config}] for every preset whose file is present, in the form's order."""
    out = []
    for preset in PRESETS:
        path = REPO_ROOT / preset["source"]
        if not path.is_file():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        out.append({**preset, "design": design_words(config), "config": config})
    return out


#: How each latent strategy is named in plain words (the create form says the same).
STEP_WORDS = {"latent-feature": "SAE feature step", "latent-centroid": "Centroid step"}


def slider_pool_size(pool, model_id=None):
    """How many controls a slider pool offers, read from the data (None when the data cannot be read)."""
    from .constants import CATALOGUE_MERGED, DEFAULT_TOPK_SAE_MODEL_ID
    from .recommendation.semantic_registry import load_semantic_clusters, load_slider_pool

    model_id = model_id or DEFAULT_TOPK_SAE_MODEL_ID
    try:
        if pool == "all":
            return len(load_semantic_clusters(model_id, CATALOGUE_MERGED)["clusters"])
        return len(load_slider_pool(pool, model_id))
    except Exception:  # the line then names no number
        return None


def study_setup_lines(config):
    """What a study was set up with, in plain words, read from its stored configuration (the researcher's pages show
    these lines so that the catalogue, the step and the goal can be checked): the slider catalogue with its size, the
    step, whether a goal is asked and, when the study restricts them, which movies a list may recommend."""
    from .constants import DEFAULT_TOPK_SAE_MODEL_ID
    from .study_config import (
        SLIDER_OFFERING_MODES,
        candidate_movies_of,
        normalize_reranking_strategy,
        normalize_slider_pool,
        normalize_steering_mode,
    )

    config = config or {}
    models = config.get("models") or [{}]
    modes = [normalize_steering_mode(m.get("steering_mode") or config.get("steering_mode")) for m in models]
    pool = normalize_slider_pool(config.get("slider_pool"))
    model_id = next((m.get("sae") for m in models if m.get("sae")), None) or DEFAULT_TOPK_SAE_MODEL_ID
    if not any(mode in SLIDER_OFFERING_MODES for mode in modes):
        catalogue = "none (no approach offers sliders)"
    else:
        size = slider_pool_size(pool, model_id)
        count = "%s " % format(size, ",") if size is not None else ""
        study_size = slider_pool_size("intervention_aware", model_id)
        limited = ", %s with limited naming evidence" % format(size - study_size, ",") if size and study_size else ""
        catalogue = {
            "intervention_aware": "%sSAE features, intervention-aware names" % count,
            "intervention_aware_all": "experimental, all %snamed SAE features%s" % (count, limited),
            "not_mixed": "earlier catalogue, %sgrouped concepts without a mixed feature" % count,
            "all": "earlier catalogue, every one of %sgrouped concepts" % count,
        }.get(pool, pool)
    strategy = normalize_reranking_strategy(config.get("reranking_strategy"))
    if not config.get("require_goal"):
        goal = "not asked"
    elif str(config.get("goal_scope") or "").strip().lower() == "block":
        goal = "asked before each approach"
    else:
        goal = "asked once, before the first approach"
    lines = [
        "Slider catalogue: %s" % catalogue,
        "Step: %s" % STEP_WORDS.get(strategy, strategy),
        "Goal: %s" % goal,
    ]
    try:
        restricted = candidate_movies_of(config) == "reviewed"
    except ValueError as exc:  # a mistyped setting: the page says so (every list of such a study fails)
        lines.append("Recommended movies: INVALID SETTING (%s)" % exc)
        return lines
    if restricted:  # a study without the setting keeps its three lines
        lines.append("Recommended movies: only movies with reviews, in every approach")
    return lines
