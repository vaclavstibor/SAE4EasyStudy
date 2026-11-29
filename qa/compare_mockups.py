#!/usr/bin/env python3
"""Side-by-side images: the approved mockup at the left, the real page in the same state at the right (rebuild of
2026-11-28 to docs/plan-2026-11-26/ui_mockups/). The real pages come from a run of

    python qa/ui_inprocess.py --check --order s,t,c --out <shots>

(the order s,t,c makes S part 1, T part 2 and C part 3, as in the mockups). Each state is found by its shot name; both
images keep their native pixels, so sizes and spacing can be compared directly.

    python qa/compare_mockups.py --shots <shots> --out qa/screenshots/2026-11-28-rebuild
    python qa/ui_inprocess.py --admin-mockup --out <admin shots>
    python qa/compare_mockups.py --researcher --shots <admin shots> --out qa/screenshots/2026-11-28-rebuild
    python qa/ui_inprocess.py --dashboard --out <dashboard shots>
    python qa/compare_mockups.py --dashboard --shots <dashboard shots> --out qa/screenshots/2026-11-28-rebuild
"""

import argparse
import glob
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
MOCKUPS = REPO.parent / "docs" / "plan-2026-11-26" / "ui_mockups"

# compare_<name>: (mockup file, shot-name pattern in the run). The states: S with two sliders moved (+0.60, -0.40) and
# two movies selected; T with the mockup's request applied; C with two "more" and one "less" marks; the consent page;
# the elicitation with two picks; the goal page; a block questionnaire with two answers; the final page with Approach B
# ranked 1st in the first question.
PAIRS = {
    "steer_s_1440x900": ("steer_s_1440x900.png", "*_S1_it1_two_sliders_moved_1440x900.png"),
    "steer_s_1366x650": ("steer_s_1366x650.png", "*_S1_it1_two_sliders_moved_1366x650.png"),
    "steer_t_1440x900": ("steer_t_1440x900.png", "*_T2_it1_text_applied_1440x900.png"),
    "steer_t_1366x650": ("steer_t_1366x650.png", "*_T2_it1_text_applied_1366x650.png"),
    "steer_c_1440x900": ("steer_c_1440x900.png", "*_C3_it1_marks_2more_1less_1440x900.png"),
    "steer_c_1366x650": ("steer_c_1366x650.png", "*_C3_it1_marks_2more_1less_1366x650.png"),
    "p_intro": ("p_intro_1440x900.png", "*_intro_consent_direct_entry_1440.png"),
    "p_elicitation": ("p_elicitation_1440x900.png", "*_elicitation_two_picked_1440.png"),
    "p_goal": ("p_goal_1440x900.png", "*_block1_goal_1440.png"),
    "p_questionnaire": ("p_questionnaire_1440x900.png", "*_questionnaire_two_answered_1440.png"),
    "p_final": ("p_final_1440x900.png", "*_final_comparison_tie_cleared_1440.png"),
}
# the researcher pages (python qa/ui_inprocess.py --admin-mockup --out <shots>): three studies, one unnamed and
# deactivated; the three-way study chosen with a name typed; the custom design with a different questionnaire on C
RESEARCHER_PAIRS = {
    "admin": ("admin_1440x900.png", "*_admin_studies_1440.png"),
    "create": ("create_1440x900.png", "*_create_three_way_named_1440.png"),
    "create_custom": ("create_custom_1440x900.png", "*_create_custom_each_pasted_1440.png"),
}
# the study dashboard and the participant page (python qa/ui_inprocess.py --dashboard --out <shots>): the simulated
# study named, with a number of participants needed, people in it at different places; a finisher's steps
DASHBOARD_PAIRS = {
    "dashboard": ("dashboard_1440x900.png", "*_dashboard_use_1440.png"),
    "journey": ("journey_1440x900.png", "*_journey_finisher_1440.png"),
}
GAP, HEAD = 24, 34


def side_by_side(left: Path, right: Path, out: Path):
    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB")
    w, h = a.width + GAP + b.width, max(a.height, b.height) + HEAD
    img = Image.new("RGB", (w, h), (255, 255, 255))
    img.paste(a, (0, HEAD))
    img.paste(b, (a.width + GAP, HEAD))
    d = ImageDraw.Draw(img)
    d.rectangle([a.width, 0, a.width + GAP - 1, h], fill=(225, 29, 72))
    d.text((8, 10), "MOCKUP (approved): %s  %dx%d" % (left.name, a.width, a.height), fill=(0, 0, 0))
    d.text((a.width + GAP + 8, 10), "APP (in-process): %s  %dx%d" % (right.name, b.width, b.height), fill=(0, 0, 0))
    img.save(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", required=True, help="the --out folder of qa/ui_inprocess.py --check --order s,t,c")
    ap.add_argument("--out", default=str(REPO / "qa" / "screenshots" / "2026-11-28-rebuild"))
    ap.add_argument("--mockups", default=str(MOCKUPS))
    ap.add_argument("--researcher", action="store_true", help="the researcher pages (shots of --admin-mockup)")
    ap.add_argument("--dashboard", action="store_true", help="the dashboard and the participant page (shots of --dashboard)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    missing = 0
    pairs = DASHBOARD_PAIRS if a.dashboard else RESEARCHER_PAIRS if a.researcher else PAIRS
    for name, (mock, pattern) in pairs.items():
        found = sorted(glob.glob(os.path.join(a.shots, pattern)))
        if not found or not (Path(a.mockups) / mock).is_file():
            print("missing: %s (%s, %s)" % (name, mock, pattern))
            missing += 1
            continue
        target = out / ("compare_%s.png" % name)
        side_by_side(Path(a.mockups) / mock, Path(found[-1]), target)
        print("%s <- %s + %s" % (target, mock, Path(found[-1]).name))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
