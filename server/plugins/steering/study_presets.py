"""Study configs the create form offers as one click.

The interface study is the frozen, pre-registered config (qa/configs/study_s_vs_t.json, the same file the
walkthrough and the tests use), so a study created from the form equals the shipped config exactly.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

PRESETS = (
    {
        "id": "interface-study",
        "name": "Interface study: sliders (centroid step) vs text (text bridge)",
        "source": "qa/configs/study_s_vs_t.json",
    },
)


def load_study_presets():
    """[{id, name, source, config}] for every preset whose file is present."""
    out = []
    for preset in PRESETS:
        path = REPO_ROOT / preset["source"]
        if not path.is_file():
            continue
        out.append({**preset, "config": json.loads(path.read_text(encoding="utf-8"))})
    return out
