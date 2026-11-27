"""Final page of the three-way study: the participant ranks the approaches on each criterion (no ties).

Answers: ``<criterion>_<label>`` = "1" (best) .. "k" (worst), e.g. ``r3_more_control_B`` = "1". The server checks
that every criterion is a ranking (each rank used once, every approach ranked) and maps it back to the conditions:
``rank_conditions`` = {criterion: {condition id: rank}} and ``rank_pairwise`` = {criterion: {"s_vs_t": winner, ...}}
(the pairwise choice read from the ranks, for every pair of conditions in config order). The field names are the ones
the three-way analysis reads (study/analysis/fields.py). Pure (no Flask, no database); ``render_ranking_html``
escapes every value.
"""

from __future__ import annotations

import html
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

#: (criterion field, the question): overall preference, recommendation quality, control, ease (the order of F1-F4).
CRITERIA: Tuple[Tuple[str, str], ...] = (
    ("r1_preference", "Rank the approaches by how much you preferred them overall."),
    ("r2_better_recs", "Rank the approaches by how good their recommendations were."),
    ("r3_more_control", "Rank the approaches by how much control they gave you over the recommendations."),
    ("r4_easier", "Rank the approaches by how easy they were to use."),
)
RANK_FIELDS = tuple(field for field, _ in CRITERIA)
TIE_MESSAGE = "Please give each approach a different place in every question (1st, 2nd and 3rd)."


def rank_field(criterion: str, label: str) -> str:
    return "%s_%s" % (criterion, label)


def is_ranking_page(answers: dict) -> bool:
    return any(str(key).startswith(tuple(f + "_" for f in RANK_FIELDS)) for key in (answers or {}))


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


def render_ranking_html(block_labels: Sequence[str], error: str = "") -> str:
    """The ranking questions: one table per criterion, a row per approach, a column per place. The rows are in the
    fixed order A, B, C (orchestrator 2026-11-27: the random label mapping already balances the position of each
    condition), whatever order ``block_labels`` (the neutral letters) come in."""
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
            parts.append('<tr class="ranking-row"><th scope="row">Approach %s</th>%s</tr>' % (html.escape(label), cells))
        parts.append("</tbody></table></div>")
    parts.append("</div>")
    return "".join(parts)
