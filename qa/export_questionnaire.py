"""Write qa/questionnaire_review.md: everything a participant reads or answers, as one readable standalone document.

It covers the intro and the consent, the goal page, the questionnaire after each block, the final questionnaire for each
comparison format (best_worst and ranking), and a table of the response formats. The text comes from the files the app
serves (templates and questionnaire HTML) and from a study config, so a change of wording shows up here after a rerun.
No browser, no model, no database: Jinja and the standard library only.

    python qa/export_questionnaire.py [--config qa/configs/study_s_t_c.json] [--out qa/questionnaire_review.md]

Run it from the repository root. The recall aid is shown with an invented example (marked as such).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SKIP = {"script", "style"}
BLOCK_TEXT = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "legend"}


class Items(HTMLParser):
    """HTML to a flat list of items: heading, paragraph, bullet, question, anchors, radio, select, textarea."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.buf = None  # (kind, [text])
        self.skip = 0
        self.stack = []
        self.label = None  # text of an option label (inside a label that holds a radio)
        self.in_label = False
        self.label_has_input = False
        self.label_attrs = {}
        self.select = None
        self.option = None
        self.card_header = False
        self.span_texts = []
        self.in_anchor = False

    # -- helpers
    def _flush(self):
        if self.buf:
            kind, parts = self.buf
            text = re.sub(r"\s+", " ", "".join(parts)).strip()
            if text:
                self.items.append((kind, text))
        self.buf = None

    def _start(self, kind):
        self._flush()
        self.buf = (kind, [])

    # -- parser
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        self.stack.append((tag, cls))
        if tag in SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "div" and "card-header" in cls:
            self._start("card")
        elif tag == "div" and "likert-anchors" in cls:
            self._start("anchors")
            self.in_anchor = True
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._start("h")
        elif tag == "legend":
            self._start("q")
        elif tag in ("p", "li"):
            if self.in_label:
                return
            self._start("li" if tag == "li" else "p")
        elif tag == "label":
            self.in_label, self.label_has_input, self.label_attrs = True, False, {"class": cls, "for": a.get("for")}
            self._flush()
            self.buf = ("label", [])
        elif tag == "input" and a.get("type") in ("radio", "checkbox"):
            self.label_has_input = True
            self.items.append(("radio", a.get("name"), a.get("value"), "required" in a))
            self.buf = ("optlabel", [])
            self.items.append(("optlabel_slot",))
        elif tag == "select":
            self._flush()
            self.select = {"name": a.get("name"), "required": "required" in a, "options": []}
        elif tag == "option" and self.select is not None:
            self.option = [a.get("value"), []]
        elif tag == "textarea":
            self._flush()
            self.items.append(("textarea", a.get("name"), "required" in a, a.get("maxlength"), a.get("placeholder")))
        elif tag == "br" and self.buf:
            self.buf[1].append(" ")

    def handle_endtag(self, tag):
        if self.stack:
            self.stack.pop()
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "label":
            if self.label_has_input:
                text = re.sub(r"\s+", " ", "".join(self.buf[1])).strip() if self.buf else ""
                self.items = [
                    (("optlabel", text) if it == ("optlabel_slot",) and idx == self._last_slot() else it)
                    for idx, it in enumerate(self.items)
                ]
                self.buf = None
            else:
                cls = self.label_attrs.get("class") or []
                self._flush_label("font-weight-bold" in cls or self.label_attrs.get("for"))
            self.in_label = False
        elif tag == "div" and self.in_anchor:
            self._flush()
            self.in_anchor = False
        elif tag in BLOCK_TEXT or tag == "div":
            if not self.in_label:
                self._flush()
        elif tag == "span" and self.in_anchor and self.buf:
            self.buf[1].append(" | ")
        elif tag == "option" and self.select is not None and self.option is not None:
            self.select["options"].append((self.option[0], re.sub(r"\s+", " ", "".join(self.option[1])).strip()))
            self.option = None
        elif tag == "select" and self.select is not None:
            self.items.append(("select", self.select))
            self.select = None

    def _last_slot(self):
        for idx in range(len(self.items) - 1, -1, -1):
            if self.items[idx] == ("optlabel_slot",):
                return idx
        return -1

    def _flush_label(self, as_question):
        if self.buf:
            kind, parts = self.buf
            text = re.sub(r"\s+", " ", "".join(parts)).strip()
            self.buf = None
            if text:
                self.items.append(("q" if as_question else "p", text))

    def handle_data(self, data):
        if self.skip:
            return
        if self.option is not None:
            self.option[1].append(data)
        elif self.buf is not None:
            self.buf[1].append(data)
        elif data.strip():  # loose text in a div or span (a caption): keep it as a paragraph
            self.buf = ("p", [data])

    def finish(self):
        self._flush()
        return self.items


def parse(html):
    p = Items()
    p.feed(html)
    p.close()
    return p.finish()


def _scale(values):
    try:
        nums = [int(v) for v in values]
    except (TypeError, ValueError):
        return None
    return nums if nums == list(range(nums[0], nums[0] + len(nums))) else None


def to_markdown(items, heading_shift=0):
    """Items to Markdown lines. A question collects the controls that follow it."""
    out, i, n = [], 0, len(items)
    pending = None  # question text waiting for its control

    def emit_question(text, detail):
        out.append("- **%s**" % text if text else "- (no question text)")
        for line in detail:
            out.append("  - " + line)

    while i < n:
        it = items[i]
        kind = it[0]
        if kind == "h":
            out += ["", "#" * (4 + heading_shift) + " " + it[1], ""]
        elif kind == "card":
            out += ["", "**" + it[1] + "**", ""]
        elif kind == "p":
            out += [it[1], ""]
        elif kind == "li":
            out.append("- " + it[1])
        elif kind == "q":
            pending = it[1]
            nxt = items[i + 1] if i + 1 < n else None
            if nxt is None or nxt[0] in ("q", "h", "card"):  # a question with nothing to answer
                emit_question(pending, ["(no control)"])
                pending = None
        elif kind in ("radio", "optlabel", "optlabel_slot"):
            name, group = it[1] if kind == "radio" else None, []
            j = i
            while j < n and items[j][0] in ("radio", "optlabel", "optlabel_slot"):
                if items[j][0] == "radio":
                    group.append([items[j][1], items[j][2], "", items[j][3]])
                elif items[j][0] == "optlabel" and group:
                    group[-1][2] = items[j][1]
                j += 1
            anchors = items[j][1].strip(" |").split(" | ") if j < n and items[j][0] == "anchors" else None
            # a radio group is one name; several names in a row are several questions
            by_name = {}
            for g in group:
                by_name.setdefault(g[0], []).append(g)
            for nm, opts in by_name.items():
                if nm is None:  # a tick box without a field (the consent confirmation)
                    out.append("- tick box (must be ticked to continue): %s" % (opts[0][2] or ""))
                    continue
                values = [o[1] for o in opts]
                req = "required" if any(o[3] for o in opts) else "optional"
                scale = _scale(values)
                detail = []
                if scale:
                    detail.append("choose one: %d to %d (%s)" % (scale[0], scale[-1], req))
                    if anchors:
                        a = [x.strip() for x in anchors if x.strip()]
                        if len(a) == 3:
                            detail.append("anchors: %d = %s; %d = %s; %d = %s" % (
                                scale[0], a[0], scale[len(scale) // 2], a[1], scale[-1], a[2]))
                        else:
                            detail.append("anchors: " + " / ".join(a))
                else:
                    detail.append("choose one (%s): %s" % (req, "; ".join(
                        "%s" % (o[2] or o[1]) + ("" if (o[2] or o[1]) == o[1] else " [%s]" % o[1]) for o in opts)))
                detail.append("field `%s`" % nm)
                if pending is None:
                    m = re.match(r"^(r\d_\w+)_([A-Z])$", nm or "")
                    if m:
                        pending = "%s: place for Approach %s" % (m.group(1), m.group(2))
                emit_question(pending, detail)
                pending = None
            if anchors:
                j += 1
            i = j
            continue
        elif kind == "select":
            s = it[1]
            labels = [(v, t) for v, t in s["options"] if v]
            emit_question(pending, [
                "choose one from a list (%s): %s" % ("required" if s["required"] else "optional",
                                                      "; ".join(t for _, t in labels)),
                "field `%s`" % s["name"]])
            pending = None
        elif kind == "textarea":
            _, nm, req, maxlen, ph = it
            emit_question(pending, [
                "free text (%s, at most %s characters%s)" % ("required" if req else "optional", maxlen or "?",
                                                              (", placeholder: " + ph) if ph else ""),
                "field `%s`" % nm])
            pending = None
        elif kind == "anchors":
            pass
        i += 1
    return out


def jinja_text(template_name, **ctx):
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader([str(ROOT / "server/plugins/steering/templates"),
                                         str(ROOT / "server/platform/participant_flow/templates")]), autoescape=True)
    env.globals.update(url_for=lambda *a, **k: "#", csrf_token=lambda: "")
    return env.get_template(template_name).render(**ctx)


def fill(html, values):
    """Replace the %%TOKEN%% placeholders the server fills; a token without a value disappears (as in the app). A part
    between %%WHEN NAME%% and %%END NAME%% stays unless ``values`` holds NAME with a false value (as in the app)."""
    html = re.sub(r"%%WHEN ([A-Z_]+)%%\s*(.*?)%%END \1%%\s*",
                  lambda m: m.group(2) if values.get(m.group(1), True) else "", html, flags=re.S)
    return re.sub(r"%%([A-Z_]+)%%", lambda m: values.get(m.group(1), ""), html)


def example_recall(goal, steered=False):
    from server.plugins.steering.service import recall

    blocks = [
        {"name": "Approach A", "selected": [
            {"list_number": 1, "title": "Example Movie One", "url": "", "movie_id": 1},
            {"list_number": 4, "title": "Example Movie Two", "url": "", "movie_id": 2}],
         "steered": recall.STEERING_LINES["sliders"] if steered else ""},
        {"name": "Approach B", "selected": [], "steered": recall.STEERING_LINES["text"] if steered else ""},
        {"name": "Approach C", "selected": [{"list_number": 2, "title": "Example Movie Three", "url": "", "movie_id": 3}],
         "steered": recall.STEERING_LINES["examples"] if steered else ""},
    ]
    return recall.render_selected_recall_html(blocks, goal, 3)


def build(conf_path: Path):
    from server.plugins.steering.service import channel, goals, ranking
    from server.plugins.steering.study_config import grid_columns_of, normalize_study_config

    raw = json.loads(conf_path.read_text(encoding="utf-8"))
    conf = normalize_study_config(raw)
    md = []
    add = md.append
    add("# Questionnaire review: everything a participant reads or answers")
    add("")
    add("Status: generated from `%s` and the files the app serves. PROPOSED, NOT APPROVED. Regenerate with "
        "`python qa/export_questionnaire.py`; do not edit by hand." % conf_path.relative_to(ROOT))
    add("")
    add("Study keys that change what is shown: selection_scope `%s`, goal_scope `%s`, final_comparison_format `%s` "
        "(this file shows both formats), grid_rows %d (%d columns for %d movies), allow_finish_early %s, "
        "click_history_editable %s." % (
            conf["selection_scope"], conf["goal_scope"], conf["final_comparison_format"], conf["grid_rows"],
            grid_columns_of(conf), conf["num_recommendations"], conf["allow_finish_early"],
            conf["click_history_editable"]))
    add("")

    # 1 intro and consent
    add("## 1. Intro and consent")
    add("")
    page = jinja_text(
        "study_intro.html", title="Movie recommendation study", subtitle=conf.get("study_subtitle", "Interactive Recommendation Study"),
        custom_intro_html=(conf.get("text_overrides") or {}).get("study_intro"),
        time_estimate=conf.get("time_estimate", "10-15 minutes"), min_resolution_width=conf.get("min_resolution_width", 1280),
        min_resolution_height=conf.get("min_resolution_height", 600), num_iterations=conf.get("num_iterations", 3),
        has_questionnaire=True, notes=conf.get("intro_notes", ["There are no right or wrong answers (except for attention checks).",
                                                                "Your data is anonymous and used for research purposes only."]),
        study_parts=[], min_resolution_error=conf.get("min_resolution_error", ""), num_phases=3,
        steering_label_a="", steering_label_b="", channel="direct", continuation_url="", participant_code="(a code is shown here)", study_author_contact=None, start_button_text="Continue",
        consent_compensation=channel.CONSENT_COMPENSATION[channel.DIRECT],
        consent_withdrawal=channel.CONSENT_WITHDRAWAL[channel.DIRECT])
    body = page.split("<body", 1)[-1].split(">", 1)[-1]   # without the rest of the <body ...> tag
    body = re.sub(r"<header.*?</header>", "", body, flags=re.S)
    add("\n".join(to_markdown(parse(body))).strip())
    add("")
    add("The consent text above is the direct-recruitment version; the Prolific version differs in the compensation and the "
        "withdrawal sentence (service/channel.py).")
    add("")

    # 2 goal page
    add("## 2. Goal page")
    add("")
    for scope, label in (("study", "goal_scope study (default): asked once before the first block"),
                         ("block", "goal_scope block (earlier behaviour): asked before each block")):
        html = jinja_text("goal_entry.html", scope=scope, approach_name="Your goal" if scope == "study" else "Approach A",
                          title="Your goal", goal_text="", error=None, max_chars=goals.GOAL_MAX_CHARS, part=1, parts=3)
        body = html.split("<main", 1)[-1].split("</main>", 1)[0]
        add("### %s" % label)
        add("")
        add("\n".join(to_markdown(parse("<main" + body + "</main>"))).strip())
        add("")

    # 3 block questionnaire
    add("## 3. Questionnaire after each block")
    add("")
    add("Shown after each of the three blocks, with the approach's neutral label (A, B or C) and the participant's one goal.")
    add("")
    block_file = ROOT / "server/static/questionnairs/sae_interface_study_block_questionnaire.html"
    block_html = fill(block_file.read_text(encoding="utf-8"), {
        "APPROACH": "Approach A", "GOAL": "(the goal the participant wrote)",
        "GOAL_LABEL": "Your goal" if conf["goal_scope"] == "study" else "Your goal for Approach A",
        "GOAL_ASKED": bool(conf.get("require_goal"))})
    add("\n".join(to_markdown(parse(block_html.split("</style>", 1)[-1]))).strip())
    add("")

    # 4 final questionnaire, both formats
    final_file = ROOT / "server/static/questionnairs" / conf["questionnaire_file"]
    for fmt in ranking.FORMATS:
        add("## 4%s. Final questionnaire, comparison format `%s`" % ("a" if fmt == ranking.FORMATS[0] else "b", fmt))
        add("")
        add("Block labels A, B, C are the participant's random mapping to S, T, C; the recall aid below uses invented movies.")
        add("")
        html = fill(final_file.read_text(encoding="utf-8"), {
            "RECALL_HTML": example_recall("(the participant's one goal)", bool(conf.get("recall_steering_line"))),
            "RECALL_INTRO": "Here are the movies you selected in each approach.",
            "RANKING_HTML": ranking.render_comparison_html(["A", "B", "C"], fmt),
            "COMPARISON_HINT": ranking.HINTS[fmt]})
        add("\n".join(to_markdown(parse(html.split("</style>", 1)[-1]))).strip())
        add("")

    # 5 response formats
    add("## 5. Response formats")
    add("")
    add("| Item group | Format | Stored as |")
    add("| --- | --- | --- |")
    add("| Block questionnaire | 7-point agreement scale, anchors Strongly disagree / Indifferent / Strongly agree | `approach-questionnaire` answers, field names above |")
    add("| Attention check in the block questionnaire | one item, passes on 1 to 3 | same event, `p_attention_check` |")
    add("| Comparison, best_worst (default) | two single choices per topic: the approach chosen most, then the approach chosen least among the other two | raw `<topic>_best`, `<topic>_worst`; derived order in `rank_conditions` and `rank_pairwise` (best = 1, middle = 2, worst = 3, no ties) |")
    add("| Comparison, ranking (earlier) | each approach a different place 1 to 3, per topic | `<topic>_<label>`, `rank_conditions`, `rank_pairwise` |")
    add("| Demographics, purpose, comment | choices and free text | `final-questionnaire` answers |")
    add("| Study goal | free text, at most %d characters | `study-goal` (goal_scope study) or `goal-text` per block (goal_scope block) |" % goals.GOAL_MAX_CHARS)
    add("")
    return "\n".join(md) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(ROOT / "qa/configs/study_s_t_c.json"))
    ap.add_argument("--out", default=str(ROOT / "qa/questionnaire_review.md"))
    args = ap.parse_args(argv)
    text = build(Path(args.config).resolve())
    Path(args.out).write_text(text, encoding="utf-8")
    print("wrote %s (%d lines)" % (args.out, text.count("\n")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
