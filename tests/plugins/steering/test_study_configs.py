"""The planned study (S vs T) and the demo, as QA configs (item 8).

Runs without torch/tensorflow:  python -m pytest --noconftest tests/plugins/steering/test_study_configs.py
"""

import json
import sys
import types
from pathlib import Path

import pytest

try:
    import imdb  # noqa: F401
except ImportError:  # pragma: no cover
    stub = types.ModuleType("imdb")
    stub.Cinemagoer = object
    sys.modules["imdb"] = stub

from server.plugins.steering.results import attention_checks  # noqa: E402
from server.plugins.steering.study_config import normalize_study_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "qa" / "configs"
QUESTIONNAIRES = ROOT / "server" / "static" / "questionnairs"


def _load(name):
    raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
    return raw, normalize_study_config(raw)


def test_study_config_is_the_frozen_design():
    raw, conf = _load("study_s_vs_t.json")
    assert [m["id"] for m in conf["models"]] == ["s", "t"] and conf["approach_count"] == 2
    assert conf["comparison_mode"] == "sequential" and conf["randomize_approach_order"] is True
    assert conf["reranking_strategy"] == "latent-centroid"
    assert conf["interaction_mode"] == "cumulative"
    assert conf["num_iterations"] == 3 and conf["num_recommendations"] == 20
    s, t = conf["models"]
    # S: sliders + concept search; T: text only, the text bridge (A11, frozen), read-only atom bars
    assert s["steering_mode"] == "sliders" and s["enabled_modalities"] == ["sliders", "reset"]
    # both get the same reset button (app session 2026-11-19: general features are the same in S and T)
    assert t["steering_mode"] == "text" and t["enabled_modalities"] == ["text", "reset"]
    assert t["text_suggestions"] is False  # one static example for everyone, no personalised chips
    assert t["text_evidence"] == "text-bridge" and t["text_composition_mode"] == "replace"
    # the frozen text-bridge knobs (bench-taste/out/text_bridge_freeze.txt); beta and step_norm come from the artifact
    tb = t["text_bridge"]
    assert (tb["form"], tb["k"], tb["nonneg"], tb["dictionary"], tb["top_n"]) == ("kernel", 20, False, "decoder", 5)
    assert tb["beta"] is None and tb["step_norm"] is None
    # the selection weight is 0.25 in both (the text-only default would be 0.5: A-9)
    assert s["selection_signal_weight"] == t["selection_signal_weight"] == 0.25
    assert conf["require_goal"] is True and conf["questionnaire_file"].endswith("final_questionnaire.html")
    # the participant-visible text names no condition and states no hypothesis
    intro = raw["text_overrides"]["study_intro"].lower()
    for leak in ("slider", "text", "hypothes", "new", "better"):
        assert leak not in intro.replace("textbook", ""), leak
    assert "approach a" in intro and "approach b" in intro


def test_study_config_questionnaire_files_exist_and_carry_attention_checks():
    _, conf = _load("study_s_vs_t.json")
    files = {m["phase_questionnaire_file"] for m in conf["models"]} | {conf["questionnaire_file"]}
    for name in files:
        assert (QUESTIONNAIRES / name).is_file(), name
    for model in conf["models"]:
        spec = attention_checks.load_spec(model["phase_questionnaire_file"])
        assert spec and "p_attention_check" in spec


def test_demo_config_has_sliders_text_and_hybrid():
    _, conf = _load("demo_hybrid.json")
    assert [m["steering_mode"] for m in conf["models"]] == ["sliders", "text", "both"]
    assert [m["id"] for m in conf["models"]] == ["s", "t", "hybrid"]
    assert conf["reranking_strategy"] == "latent-centroid" and conf["comparison_mode"] == "sequential"
    assert conf["models"][2]["enabled_modalities"] == ["sliders", "text", "reset"]
    assert not conf.get("require_goal")


def test_walkthrough_defaults_to_the_study_config_and_the_old_config_is_untouched():
    walk = (ROOT / "qa" / "walkthrough.py").read_text(encoding="utf-8")
    assert 'DEFAULT_CONFIG = QA_DIR / "configs" / "study_s_vs_t.json"' in walk
    assert (CONFIGS / "study_s_t0_t2.json").is_file()
