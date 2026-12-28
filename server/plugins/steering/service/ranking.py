"""Final page of the three-way study: the participant compares the approaches on each criterion (no ties).

Two formats (study option ``final_comparison_format``): ``best_worst`` (default since 2026-12-11) asks two single-choice
questions per criterion, one after the other: the approach chosen most (all three offered), then the one chosen least
(only the two that remain offered); the server rebuilds the complete order (best, middle, worst) from the two answers and
writes it into the fields the ranking wrote (``rank_conditions``, ``rank_pairwise``), so the planned pairwise tests and the
analysis loader run unchanged; the raw answers are kept (``<criterion>_best``, ``<criterion>_worst``). The participant never
sees a rank. ``ranking`` is the earlier grid, described next.

Ranking answers: ``<criterion>_<label>`` = "1" (best) .. "k" (worst), e.g. ``r3_more_control_B`` = "1". The server checks
that every criterion is a ranking (each rank used once, every approach ranked) and maps it back to the conditions:
``rank_conditions`` = {criterion: {condition id: rank}} and ``rank_pairwise`` = {criterion: {"s_vs_t": winner, ...}}
(the pairwise choice read from the ranks, for every pair of conditions in config order). The field names are the ones
the three-way analysis reads (study/analysis/fields.py). Pure (no Flask, no database); ``render_ranking_html``
escapes every value.
"""

from __future__ import annotations

import html
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

#: (criterion field, the question): overall preference, recommendation quality, control, ease (the order of F1-F4).
CRITERIA: Tuple[Tuple[str, str], ...] = (
    ("r1_preference", "Rank the approaches by how much you preferred them overall."),
    ("r2_better_recs", "Rank the approaches by how good their recommendations were."),
    ("r3_more_control", "Rank the approaches by how much control they gave you over the recommendations."),
    ("r4_easier", "Rank the approaches by how easy they were to use."),
)
RANK_FIELDS = tuple(field for field, _ in CRITERIA)
TIE_MESSAGE = "Please give each approach a different place in every question (1st, 2nd and 3rd)."

#: best_worst format: per criterion (the question for the approach chosen most, the question for the one chosen least).
BEST_WORST_QUESTIONS: Dict[str, Tuple[str, str]] = {
    "r1_preference": ("Which approach did you prefer overall?", "Which approach did you prefer the least?"),
    "r2_better_recs": ("Which approach gave you the best recommendations?",
                       "Which approach gave you the worst recommendations?"),
    "r3_more_control": ("Which approach gave you the most control over the recommendations?",
                        "Which approach gave you the least control over the recommendations?"),
    "r4_easier": ("Which approach was the easiest to use?", "Which approach was the hardest to use?"),
}
BEST_WORST_MESSAGE = ("Please answer both questions of every topic, and choose a different approach in the second question "
                      "than in the first.")
FORMATS = ("best_worst", "ranking")
HINTS = {
    "ranking": "For each question, give every approach a different place: 1st is the best.",
    "best_worst": "Each topic has two short questions. The second one shows only the two approaches you did not choose first.",
}


def comparison_required(conf: dict) -> bool:
    """True when the study's final page is the three-way page that compares the approaches (its file name ends in
    ``_ranks.html``): a post without any comparison answer is then refused, never stored as if it were complete."""
    return str((conf or {}).get("questionnaire_file") or "").endswith("_ranks.html")


def best_field(criterion: str) -> str:
    return "%s_best" % criterion


def worst_field(criterion: str) -> str:
    return "%s_worst" % criterion


def is_best_worst_page(answers: dict) -> bool:
    keys = {best_field(f) for f in RANK_FIELDS} | {worst_field(f) for f in RANK_FIELDS}
    return any(key in keys for key in (answers or {}))


def read_best_worst(answers: dict, labels: Sequence[str]):
    """``(ranks, problems, raw)`` from the two answers of every criterion. ``ranks`` = {criterion: {label: rank}} with
    best = 1, the remaining one = 2, worst = 3 (exactly the dict ``read_ranks`` returns for the same order, so what
    follows is shared); ``raw`` = {criterion: {"best": label, "worst": label}}. A criterion is valid when both answers
    name an approach and the two differ (the second question never offers the first choice; a tampered post is refused
    here). Exactly three approaches are needed."""
    labels = list(labels)
    problems: List[str] = []
    ranks: Dict[str, Dict[str, int]] = {}
    raw: Dict[str, Dict[str, str]] = {}
    if len(labels) != 3:
        return {}, ["best and worst need exactly three approaches"], {}
    for field in RANK_FIELDS:
        best = str((answers or {}).get(best_field(field), "")).strip()
        worst = str((answers or {}).get(worst_field(field), "")).strip()
        if best not in labels:
            problems.append("%s: no valid first choice (the approach chosen most)" % field)
            continue
        if worst not in labels:
            problems.append("%s: no valid second choice (the approach chosen least)" % field)
            continue
        if best == worst:
            problems.append("%s: the same approach is chosen most and least" % field)
            continue
        middle = next(label for label in labels if label not in (best, worst))
        ranks[field] = {best: 1, middle: 2, worst: 3}
        raw[field] = {"best": best, "worst": worst}
    return ranks, problems, raw


def derived_rank_answers(ranks: Dict[str, Dict[str, int]]) -> Dict[str, str]:
    """The answers the ranking grid would have posted for ``ranks`` (``<criterion>_<label>`` = "1".."3"): stored beside
    the raw best/worst answers so that a reader of the raw answers finds the same fields in both formats."""
    return {rank_field(field, label): str(rank) for field, by_label in ranks.items() for label, rank in by_label.items()}


def best_worst_conditions(raw: Dict[str, Dict[str, str]], label_to_condition: Dict[str, str]) -> Dict[str, Dict[str, str]]:
    return {field: {"best": label_to_condition[v["best"]], "worst": label_to_condition[v["worst"]]}
            for field, v in raw.items()}


def rank_field(criterion: str, label: str) -> str:
    return "%s_%s" % (criterion, label)


def is_ranking_page(answers: dict) -> bool:
    """True when the post holds the ranking grid's fields (``<criterion>_<label>``); the best/worst fields
    (``<criterion>_best``, ``<criterion>_worst``) are another format (``is_best_worst_page``)."""
    prefixes = tuple(f + "_" for f in RANK_FIELDS)
    return any(
        str(key).startswith(prefixes) and str(key).rsplit("_", 1)[-1] not in ("best", "worst")
        for key in (answers or {})
    )


def read_ranks(answers: dict, labels: Sequence[str]) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
    """``({criterion: {label: rank}}, problems)``; a criterion is valid when the ranks are exactly 1..k."""
    k = len(labels)
    ranks: Dict[str, Dict[str, int]] = {}
    problems: List[str] = []
    for field in RANK_FIELDS:
        got: Dict[str, int] = {}
        for label in labels:
            raw = (answers or {}).get(rank_field(field, label))
            try:
                value = int(str(raw).strip())
            except (TypeError, ValueError):
                problems.append("%s: no rank for approach %s" % (field, label))
                continue
            if not 1 <= value <= k:
                problems.append("%s: rank %r of approach %s is not 1..%d" % (field, raw, label, k))
                continue
            got[label] = value
        if len(got) == k and sorted(got.values()) != list(range(1, k + 1)):
            problems.append("%s: two approaches share a place" % field)
        ranks[field] = got
    return ranks, problems


def ranks_to_conditions(ranks: Dict[str, Dict[str, int]], label_to_condition: Dict[str, str]) -> Dict[str, Dict[str, int]]:
    return {field: {label_to_condition[label]: rank for label, rank in by_label.items()}
            for field, by_label in ranks.items()}


def pairwise_from_ranks(rank_conditions: Dict[str, Dict[str, int]], conditions: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """For every pair (a, b) of conditions in config order, the one ranked higher: {"s_vs_t": "s", ...}."""
    out: Dict[str, Dict[str, str]] = {}
    for field, by_cond in rank_conditions.items():
        out[field] = {
            "%s_vs_%s" % (a, b): (a if by_cond[a] < by_cond[b] else b)
            for a, b in combinations(conditions, 2)
            if a in by_cond and b in by_cond
        }
    return out


_PLACES = {1: "1st", 2: "2nd", 3: "3rd"}

# The page's own help for the second question (no rule is hidden from the server, which refuses a tampered post): the
# second question stays hidden until the first is answered and then offers only the other two approaches. Without
# JavaScript both questions show all three approaches. Registered once from an image's onload, as the ranking's script.
# The image stands before the questions and can load while the page is still being read, so the first pass over the
# questions waits for the whole page (DOMContentLoaded comes after the form is mounted): a pass made earlier met a
# half-read question (an error) or none (the second questions stayed visible with all three approaches).
_BW_JS = (
    "(function(){if(window.__bestWorstWired)return;window.__bestWorstWired=true;"
    "function sync(box){var best=box.querySelector('.bw-best input:checked');"
    "var second=box.querySelector('.bw-worst');var inputs=second.querySelectorAll('input');"
    "if(!best){second.style.display='none';inputs.forEach(function(i){i.checked=false;i.disabled=true;});return;}"
    "second.style.display='';inputs.forEach(function(i){var same=i.value===best.value;"
    "if(same&&i.checked)i.checked=false;i.disabled=same;i.required=!same;"
    "i.closest('label').style.display=same?'none':'';});}"
    "function all(){document.querySelectorAll('.bw-question').forEach(sync);}"
    "document.addEventListener('change',function(e){var t=e.target;if(!t||!t.closest)return;"
    "var box=t.closest('.bw-question');if(box)sync(box);});"
    "if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',all);else all();})();"
)

# The page's own check (no ties): choosing a place clears it for the other approaches of that question, and the
# submit is stopped with a message while a question is incomplete. Registered once from an image's onload, the way
# the questionnaire files inject their behaviour (a <script> inside the Vue-mounted form does not run).
_JS = (
    "(function(){if(window.__rankingWired)return;window.__rankingWired=true;"
    "document.addEventListener('change',function(e){var t=e.target;"
    "if(!t||!t.dataset||!t.dataset.rankGroup)return;var q=t.closest('.ranking-question');if(!q)return;"
    "q.querySelectorAll('input[type=radio]').forEach(function(o){if(o!==t&&o.value===t.value)o.checked=false;});"
    "q.classList.remove('ranking-invalid');});"
    "document.addEventListener('submit',function(e){var bad=[];"
    "document.querySelectorAll('.ranking-question').forEach(function(q){"
    "var n=q.querySelectorAll('.ranking-row').length,seen={};"
    "q.querySelectorAll('input:checked').forEach(function(i){seen[i.value]=1;});"
    "var ok=Object.keys(seen).length===n;q.classList.toggle('ranking-invalid',!ok);if(!ok)bad.push(q);});"
    "var msg=document.getElementById('ranking-message');"
    "if(bad.length){e.preventDefault();e.stopPropagation();if(msg)msg.style.display='';"
    "bad[0].scrollIntoView({behavior:'smooth',block:'center'});}else if(msg){msg.style.display='none';}"
    "},true);})();"
)


def shown_name(label: str, names: Optional[Dict[str, str]] = None) -> str:
    """What the participant reads for the option with key ``label``: its name when the study shows the approaches by
    name (``names`` = {letter: name}, approach_naming "names"), else "Approach <letter>". Not escaped."""
    name = str((names or {}).get(label) or "").strip()
    return name or "Approach %s" % label


def render_ranking_html(block_labels: Sequence[str], error: str = "", names: Optional[Dict[str, str]] = None) -> str:
    """The ranking questions: one table per criterion, a row per approach, a column per place. The rows are in the
    fixed order A, B, C (orchestrator 2026-11-27: the random label mapping already balances the position of each
    condition), whatever order ``block_labels`` (the neutral letters) come in. ``names`` ({letter: name}) only changes
    the text of a row; the fields and the order are those of the letters."""
    block_labels = sorted(block_labels)
    k = len(block_labels)
    places = [_PLACES.get(r, "%dth" % r) for r in range(1, k + 1)]
    parts = ['<div class="ranking" id="ranking">',
             '<img src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" alt="" '
             'style="display:none" onload="%s">' % html.escape(_JS, quote=True),
             '<div class="alert alert-warning ranking-message" id="ranking-message" role="alert"%s>%s</div>'
             % ("" if error else ' style="display:none"', html.escape(error or TIE_MESSAGE))]
    for field, question in CRITERIA:
        parts.append('<div class="form-group ranking-question" data-criterion="%s">' % html.escape(field))
        parts.append('<label class="font-weight-bold">%s</label>' % html.escape(question))
        parts.append('<table class="ranking-table"><thead><tr><th></th>%s</tr></thead><tbody>'
                     % "".join("<th>%s</th>" % p for p in places))
        for label in block_labels:
            name = html.escape(rank_field(field, label))
            cells = "".join(
                '<td><label class="ranking-cell"><input type="radio" name="%s" value="%d" data-rank-group="%s"%s>'
                '<span>%s</span></label></td>'
                % (name, r, html.escape(field), " required" if r == 1 else "", places[r - 1])
                for r in range(1, k + 1)
            )
            parts.append('<tr class="ranking-row" data-label="%s"><th scope="row">%s</th>%s</tr>'
                         % (html.escape(label), html.escape(shown_name(label, names)), cells))
        parts.append("</tbody></table></div>")
    parts.append("</div>")
    return "".join(parts)


def render_best_worst_html(block_labels: Sequence[str], error: str = "", names: Optional[Dict[str, str]] = None) -> str:
    """The best/worst questions: for every criterion two single-choice questions, one after the other. The rows are in
    the fixed order A, B, C (as the ranking). Every value is escaped. Each question is a fieldset with radio buttons
    (keyboard: arrow keys inside a group, Tab between groups); no rank is ever shown. ``names`` ({letter: name}) only
    changes the text of an option; its value and its place are those of the letter."""
    block_labels = sorted(block_labels)
    parts = ['<div class="ranking best-worst" id="ranking">',
             '<img src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" alt="" '
             'style="display:none" onload="%s">' % html.escape(_BW_JS, quote=True)]
    if error:
        parts.append('<div class="alert alert-warning ranking-message" id="ranking-message" role="alert">%s</div>'
                     % html.escape(error))
    for field, _ in CRITERIA:
        best_q, worst_q = BEST_WORST_QUESTIONS[field]
        parts.append('<div class="form-group bw-question" data-criterion="%s">' % html.escape(field))
        for suffix, question, name in (("best", best_q, best_field(field)), ("worst", worst_q, worst_field(field))):
            parts.append('<fieldset class="bw-step bw-%s"><legend class="font-weight-bold h6">%s</legend>'
                         '<div class="choice-row">' % (suffix, html.escape(question)))
            for i, label in enumerate(block_labels):
                parts.append('<label><input type="radio" name="%s" value="%s"%s><span>%s</span></label>'
                             % (html.escape(name), html.escape(label), " required" if i == 0 else "",
                                html.escape(shown_name(label, names))))
            parts.append("</div></fieldset>")
        parts.append("</div>")
    parts.append("</div>")
    return "".join(parts)


def render_comparison_html(block_labels: Sequence[str], fmt: str = "best_worst", error: str = "",
                           names: Optional[Dict[str, str]] = None) -> str:
    """The comparison questions of the configured format (``final_comparison_format``)."""
    if fmt == "ranking":
        return render_ranking_html(block_labels, error, names)
    return render_best_worst_html(block_labels, error, names)
