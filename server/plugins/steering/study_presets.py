"""Study configs the create form offers as one click, in the order it shows them.

Each preset is a shipped config file (a file the tests also read), so a study
created from the form equals the file exactly (plus the recruitment fields the form adds: the Prolific completion
code, and an optional study name only the researcher sees). The three-way interface study (sliders, text, clicks) is
the one planned for December 2026; the two-way study (sliders, text) is the pre-registered one.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

PRESETS = (
    {
        "id": "three-way-study",
        "name": "Three-way interface study: sliders, text, clicks",
        # the approved step (SAE feature step, one step of the common length per action) with the intervention-aware
        # slider catalogue; study_s_t_c.json is the earlier centroid-step configuration (kept for stored studies)
        "source": "qa/configs/study_s_t_c_feature.json",
    },
    {
        "id": "interface-study",
        "name": "Two-way interface study: sliders vs text",
        "source": "qa/configs/study_s_vs_t.json",
    },
)

#: How each page control is named in plain words (the create form and the administration page say the same).
CONTROL_WORDS = {
    "sliders": "sliders",
    "text": "text",
    "examples": "clicks",
    "both": "sliders and text",
    "toggles": "toggles",
    "none": "no steering",
}


def design_words(config):
    """'3 approaches: sliders, text, clicks' for a steering config (what its approaches let participants do)."""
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
