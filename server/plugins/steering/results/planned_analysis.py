"""The planned analysis of the three-interface study, laid out as the thesis reports it (Questionnaires tab; author,
2026-12-17: "what we will evaluate in the thesis text I need to see, so that I have a running picture").

This is a VIEW FOR ORIENTATION. The numbers of the thesis come from the analysis script run on the anonymised export
(the thesis repository, ``study/analysis``); the definitions here are copied from it and must stay equal to it:

- a pairwise choice "X over Y" on a criterion is read from the final page's order of the three approaches (rank 1 = best;
  ``rank_conditions`` of the first final-questionnaire event): X has the smaller rank. No ties, so every complete
  participant counts in every pair;
- per criterion and pair: the number choosing the first-named approach, its share, the 95 % Wilson interval and the exact
  two-sided sign test against one half;
- family 1 (H1 to H3): sliders against text on control, ease and quality, Holm over the three at 0.05; family 2 (H4 to
  H9): examples against sliders and against text on the same criteria, Holm over the six; overall preference: the same
  statistics for the three pairs, each at 0.05, not corrected;
- a rating is coded -3 .. 3 (the answer 1 .. 7 minus 4); an index is the mean of its items and is missing when one item
  is missing; per interface: mean, standard deviation (n - 1), n; the paired difference is the mean over participants
  who have the index for both interfaces; Cronbach's alpha per index and interface over complete answers (at least
  three participants);
- a complete case finished the study and has the three block questionnaires and four valid orders; the exclusions are
  those of the analysis script in its order (repeated entry, attention checks, time rule, incomplete log, no selection),
  and a participant counts under the first that applies;
- a finished participant without a verdict of the completeness check is never counted as valid. The analysis script
  stops on such a case; here it has a row of its own.

Not computed here (named on the page): the bootstrap intervals and the Wilcoxon tests of the rating differences, the sign
audit, the order effects and everything that needs the blind coding of free text.

The blind rule (results/dashboard.py, the author's decision of 2026-11-28): while the study is open the dashboard shows
no rating and no choice. Every row of the report keeps what a participant ANSWERED under the key ``values``;
``without_values`` removes every such key and leaves the rows, the columns and how many participants each holds.
The report never names a questionnaire field.

The statistics and the report are pure functions (``report(people, ...)``); ``people_of_study`` reads the database.
"""

from __future__ import annotations

import math
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CONDITIONS = ("s", "t", "c")
LETTER = {"s": "S", "t": "T", "c": "C"}
#: criterion -> the final page's field (study/analysis/fields.py RANK)
RANK = {"overall": "r1_preference", "quality": "r2_better_recs", "control": "r3_more_control", "ease": "r4_easier"}
CRITERION_LABEL = {"control": "Control", "ease": "Ease", "quality": "Quality", "overall": "Overall"}
CONFIRM = ("control", "ease", "quality")
FAMILY1 = (("s", "t"),)
FAMILY2 = (("c", "s"), ("c", "t"))
#: the nine tests in the order of the thesis table: (id, criterion, first, second, family)
HYPOTHESES = (
    ("H1", "control", "s", "t", 1), ("H2", "ease", "s", "t", 1), ("H3", "quality", "s", "t", 1),
    ("H4", "control", "c", "s", 2), ("H5", "control", "c", "t", 2), ("H6", "ease", "c", "s", 2),
    ("H7", "ease", "c", "t", 2), ("H8", "quality", "c", "s", 2), ("H9", "quality", "c", "t", 2),
)
#: index -> its items (study/analysis/load.py INDICES)
INDICES = {
    "control": ("p2a_control", "p2b_convergence", "p2d_correction_ease"),
    "control_wo_p2d": ("p2a_control", "p2b_convergence"),
    "ease": ("e1_easy_to_use", "e3_capabilities"),
    "understanding": ("e2_quick_understanding",),
    "concepts_clear": ("x1_concepts_clear",),
    "quality": ("p1a_accuracy", "p1b_novelty", "p1c_diversity"),
    "goal_met": ("g1_goal_met",),
    "satisfaction": ("p5a_satisfaction",),
}
#: the rows of the thesis table of rating indices, in its order: (index, label, what it is made of, in words)
INDEX_ROWS = (
    ("control", "Control", "mean of 3 items"),
    ("control_wo_p2d", "Control without correction item", "mean of 2 items"),
    ("ease", "Ease of use", "mean of 2 items (UMUX-Lite)"),
    ("quality", "Quality", "mean of 3 items"),
    ("satisfaction", "Satisfaction", "single item"),
    ("understanding", "Quick understanding", "single item"),
    ("concepts_clear", "Names clear", "single item"),
)
GOAL_ROW = ("goal_met", "Goal met", "single item")
DIFFERENCES = (("s", "t"), ("c", "s"), ("c", "t"))
Z975 = 1.959963984540054  # Phi^-1(0.975)
TEXT_UNDO = "undo"  # the trigger of a text event that is no request (study/analysis/fields.py TEXT_UNDO)
ALPHA = 0.05
MIN_ALPHA_ROWS = 3
#: why a complete case is not valid, in the order of the analysis script (study/analysis/threeway.py EXCLUSIONS):
#: (key, label, how it is decided). "no_verdict" is not a reason of that script, which stops on such a participant (with
#: --allow-missing-check it counts them under the incomplete log, so the row stands next to it).
EXCLUSIONS = (
    ("attention", "Attention", "more than one of the three checks failed"),
    ("time", "Time", "total under 5 minutes or a block under 1 minute"),
    ("log", "Incomplete log", "the completeness check failed, or a block has no recorded start or end"),
    ("no_verdict", "No completeness result", "finished, but the completeness check has no result; the analysis stops until "
                                             "the check is run again"),
    ("no_selection", "No selection", "no movie selected in any block"),
)
NOT_HERE = (
    "the bootstrap interval and the Wilcoxon test of each rating difference",
    "the sign audit of the text requests and the order effects",
    "exclusions and codings that need a person reading free text (blind coding)",
)
SOURCE_NOTE = ("For orientation. The numbers of the thesis come from the analysis script run on the anonymised export; "
               "this view applies the same definitions to the live data.")
OPEN_NOTE = ("The study is open: each table shows its rows and how many participants it would use, never what they "
             "answered. The values appear here when the study is closed.")


# ---- statistics (pure; equal to study/analysis/stats.py) --------------------------------------------------------------


def sign_test_two_sided(k: int, n: int) -> Optional[float]:
    """Exact two-sided sign test of k successes in n trials against one half (doubled tail, capped at 1)."""
    if n <= 0:
        return None
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1))  # integers: exact
    return min(1.0, 2.0 * tail / 2 ** n)


def wilson_ci(k: int, n: int, z: float = Z975) -> Optional[Tuple[float, float]]:
    """Wilson score interval of a share."""
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def holm(pvals: Dict[object, Optional[float]], alpha: float = ALPHA) -> Dict[object, Tuple[Optional[float], bool]]:
    """Holm's step-down procedure: {name: (adjusted p, rejected at alpha)}. A missing p is never rejected."""
    items = sorted(((k, v) for k, v in pvals.items() if v is not None), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[object, Tuple[Optional[float], bool]] = {k: (None, False) for k in pvals}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = (running, running <= alpha)
    return out


def item_value(answers: Optional[dict], name: str) -> Optional[float]:
    """A 7-point item coded -3 .. 3 (the answer 1 .. 7 minus 4); None when missing or not 1 .. 7."""
    try:
        v = int(str((answers or {}).get(name, "")).strip())
    except ValueError:
        return None
    return float(v - 4) if 1 <= v <= 7 else None


def index_value(answers: Optional[dict], items: Sequence[str]) -> Optional[float]:
    vals = [item_value(answers, i) for i in items]
    return None if any(v is None for v in vals) else sum(vals) / len(vals)


def mean_sd(values: Iterable[float]) -> dict:
    """{"n", "mean", "sd"}: the standard deviation with n - 1, None below two values."""
    vals = [float(v) for v in values]
    return {"n": len(vals), "mean": statistics.mean(vals) if vals else None,
            "sd": statistics.stdev(vals) if len(vals) > 1 else None}


def cronbach_alpha(table: Sequence[Sequence[float]]) -> Optional[float]:
    """Cronbach's alpha of the item columns of complete rows (at least two items and three rows)."""
    k = len(table[0]) if table else 0
    if k < 2 or len(table) < MIN_ALPHA_ROWS:
        return None
    item_var = sum(statistics.variance(col) for col in zip(*table))
    total_var = statistics.variance([sum(r) for r in table])
    return None if total_var == 0 else k / (k - 1) * (1 - item_var / total_var)


# ---- one participant (a plain dict) -----------------------------------------------------------------------------------


def _int(v) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def read_ranks(payload: dict) -> Dict[str, Dict[str, Optional[int]]]:
    """{field: {condition: rank}} of a final-questionnaire event: the order the app mapped back to the conditions, else
    the raw answers under the participant's own letters (the ranking grid of earlier studies)."""
    out: Dict[str, Dict[str, Optional[int]]] = {}
    mapped = payload.get("rank_conditions")
    answers = payload.get("answers") if isinstance(payload.get("answers"), dict) else {}
    letters = payload.get("label_to_condition")
    for field in RANK.values():
        ranks: Dict[str, Optional[int]] = {}
        if isinstance(mapped, dict) and isinstance(mapped.get(field), dict):
            ranks = {str(c): _int(v) for c, v in mapped[field].items()}
        elif isinstance(letters, dict):
            for letter, cond in letters.items():
                key = "%s_%s" % (field, letter)
                if key in answers:
                    ranks[str(cond)] = _int(answers[key])
        if ranks:
            out[field] = ranks
    return out


def person(pid, events: Iterable[dict], *, finished: bool, duration_s: Optional[float] = None,
           complete_flag: Optional[bool] = None, duplicate: bool = False, n_blocks: int = 3,
           time_excluded: Optional[bool] = None) -> dict:
    """One participant's record from their server events (dicts with ``type``, ``approach_id``, ``approach_index`` and
    ``payload``), as the analysis script reads them from the export: the first block questionnaire and the first final
    questionnaire count; a text request counts when it found something, whatever button sent it (an undo re-applies the
    previous request and is not a request); an example request counts when it carried a mark."""
    blocks: Dict[int, dict] = {}

    def block(index) -> Optional[dict]:
        pos = _int(index)
        if pos is None:
            return None
        return blocks.setdefault(pos, {"condition": None, "started": False, "answers": None, "attention_passed": None,
                                       "selected": None, "text_found": 0, "example_marked": 0})

    ranks: Dict[str, Dict[str, Optional[int]]] = {}
    final = False
    for e in events:
        t, pay = e.get("type"), e.get("payload") if isinstance(e.get("payload"), dict) else {}
        if t == "final-questionnaire":
            if not final:
                final, ranks = True, read_ranks(pay)
            continue
        b = block(e.get("approach_index"))
        if b is None:
            continue
        cond = e.get("approach_id") or None
        if t == "approach-started":
            b["started"] = True
            b["condition"] = b["condition"] or cond
        elif t == "approach-complete":
            b["selected"] = pay.get("final_liked_count")
            b["condition"] = b["condition"] or cond
        elif t == "approach-questionnaire":
            if b["answers"] is None:  # the first submission counts
                b["answers"] = pay.get("answers") if isinstance(pay.get("answers"), dict) else {}
                b["attention_passed"] = pay.get("attention_check_passed")
                b["condition"] = cond or b["condition"]
        elif t == "text-steering-parsed" and pay.get("trigger") != TEXT_UNDO:
            b["text_found"] += int(_text_found(pay))
        elif t == "example-steering-applied":
            if (pay.get("more_movie_ids") or []) or (pay.get("less_movie_ids") or []):
                b["example_marked"] += 1
    return {"pid": pid, "duplicate": bool(duplicate), "finished": bool(finished), "complete_flag": complete_flag,
            "time_excluded": time_excluded, "duration_s": duration_s, "blocks": blocks, "ranks": ranks, "final": final,
            "n_blocks": int(n_blocks)}


def _text_found(pay: dict) -> bool:
    if isinstance(pay.get("changed"), bool):
        return pay["changed"]
    bridge = pay.get("text_bridge")
    if isinstance(bridge, dict) and isinstance(bridge.get("clauses"), list):
        return any(isinstance(c, dict) and c.get("code") for c in bridge["clauses"])
    return bool(pay.get("cluster_adjustments"))


def valid_ranking(ranks, conds: Sequence[str] = CONDITIONS) -> bool:
    return (isinstance(ranks, dict) and set(ranks) == set(conds)
            and sorted(v for v in ranks.values() if isinstance(v, int)) == list(range(1, len(conds) + 1)))


def stage(p: dict) -> str:
    """Where a participant who has not finished is: ``before``, ``block<k>`` (1-based) or ``final``."""
    blocks = p["blocks"]
    if not any(b["started"] for b in blocks.values()):
        return "before"
    for pos in range(p["n_blocks"]):
        if blocks.get(pos) is None or blocks[pos]["answers"] is None:
            return "block%d" % (pos + 1)
    return "final"


def incomplete_reason(p: dict, conds: Sequence[str] = CONDITIONS) -> Optional[str]:
    """None for a complete case: finished, the block questionnaires of the three conditions and four valid orders."""
    if not p["finished"]:
        return "not finished"
    blocks = p["blocks"]
    for pos in range(len(conds)):
        if blocks.get(pos) is None or blocks[pos]["condition"] is None or not blocks[pos]["answers"]:
            return "a block questionnaire is missing"
    if sorted(blocks[pos]["condition"] for pos in range(len(conds))) != sorted(conds):
        return "the blocks are not the three conditions"
    if not p["final"]:
        return "the final questions are missing"
    if any(not valid_ranking(p["ranks"].get(field), conds) for field in RANK.values()):
        return "an order of the approaches is missing or not valid"
    return None


def exclusion_reasons(p: dict, conds: Sequence[str] = CONDITIONS) -> List[str]:
    """The keys of EXCLUSIONS that apply to a complete case, in the order of the analysis script."""
    out = []
    positions = range(len(conds))
    if sum(1 for pos in positions if p["blocks"][pos]["attention_passed"] is False) > 1:
        out.append("attention")
    if p["time_excluded"] is True:
        out.append("time")
    if p["complete_flag"] is False or p["time_excluded"] is None:  # an undecided time: a block has no start or no end
        out.append("log")
    if p["complete_flag"] is None:
        out.append("no_verdict")
    if all(p["blocks"][pos]["selected"] == 0 for pos in positions):
        out.append("no_selection")
    return out


# ---- the report -------------------------------------------------------------------------------------------------------


def population(people: List[dict], target: Optional[int] = None) -> Tuple[dict, List[dict], List[dict]]:
    """(the participants table, the valid participants, all completers). Counts only: who took part, never an answer."""
    unique = [p for p in people if not p["duplicate"]]
    n_blocks = max([p["n_blocks"] for p in people] or [len(CONDITIONS)])
    stages = {"before": 0, "final": 0, **{"block%d" % (i + 1): 0 for i in range(n_blocks)}}
    completers, other = [], 0
    for p in unique:
        why = incomplete_reason(p)
        if why is None:
            completers.append(p)
        elif not p["finished"]:
            stages[stage(p)] += 1
        else:
            other += 1
    first = {key: 0 for key, _, _ in EXCLUSIONS}
    anyr = {key: 0 for key, _, _ in EXCLUSIONS}
    valid = []
    for p in completers:
        reasons = exclusion_reasons(p)
        for r in reasons:
            anyr[r] += 1
        if reasons:
            first[reasons[0]] += 1
        else:
            valid.append(p)
    # the analysis stops on every finished participant without a verdict, a complete case or not
    anyr["no_verdict"] = sum(1 for p in unique if p["finished"] and p["complete_flag"] is None)
    table = {
        "started": len(people),
        "duplicates": len(people) - len(unique),
        "not_finished": {"before_first_block": stages["before"],
                         "in_block": [stages["block%d" % (i + 1)] for i in range(n_blocks)],
                         "final_page": stages["final"]},
        "finished_incomplete": other,
        "completers": len(completers),
        "excluded": [{"key": key, "label": label, "rule": rule, "first": first[key], "any": anyr[key]}
                     for key, label, rule in EXCLUSIONS],
        "valid": len(valid),
        "target": target,
    }
    return table, valid, completers


def make_rows(people: List[dict], index_rows=INDEX_ROWS) -> List[dict]:
    """One row per complete case: the orders, and every index per condition."""
    rows = []
    for p in people:
        by_cond = {b["condition"]: b for b in p["blocks"].values() if b["condition"]}
        idx = {name: {c: index_value((by_cond.get(c) or {}).get("answers"), INDICES[name]) for c in CONDITIONS}
               for name, _, _ in index_rows}
        rows.append({"ranks": p["ranks"], "idx": idx, "blocks": by_cond, "p": p})
    return rows


def prefers(row: dict, criterion: str, x: str, y: str) -> bool:
    """X over Y on a criterion: X has the smaller rank (1 = best)."""
    ranks = row["ranks"][RANK[criterion]]
    return ranks[x] < ranks[y]


def share_test(rows: List[dict], criterion: str, x: str, y: str) -> dict:
    k, n = sum(1 for r in rows if prefers(r, criterion, x, y)), len(rows)
    return {"k": k, "share": (k / n) if n else None, "ci": wilson_ci(k, n), "p": sign_test_two_sided(k, n)}


def _pair_label(criterion: str, x: str, y: str) -> str:
    return "%s, %s\u2013%s" % (CRITERION_LABEL[criterion], LETTER[x], LETTER[y])


def confirmatory(rows: List[dict]) -> List[dict]:
    """The nine tests (Holm within each family) and the three overall pairs (not corrected), in the thesis order."""
    n = len(rows)
    tests = {h[0]: share_test(rows, h[1], h[2], h[3]) for h in HYPOTHESES}
    out = []
    for family in (1, 2):
        ids = [h[0] for h in HYPOTHESES if h[4] == family]
        adjusted = holm({i: tests[i]["p"] for i in ids})
        for hid, criterion, x, y, fam in HYPOTHESES:
            if fam != family:
                continue
            v = dict(tests[hid])
            v["p_holm"], v["reject"] = adjusted[hid]
            if v["reject"]:
                v["decision"] = "rejected: more chose %s" % LETTER[x if v["share"] > 0.5 else y]
            else:
                v["decision"] = "not rejected" if n else None
            out.append({"id": hid, "label": _pair_label(criterion, x, y), "criterion": criterion, "pair": [x, y],
                        "family": family, "n": n, "values": v})
    for x, y in FAMILY1 + FAMILY2:
        v = share_test(rows, "overall", x, y)
        v.update(p_holm=None, reject=None, decision="none (not corrected)")
        out.append({"id": "", "label": _pair_label("overall", x, y), "criterion": "overall", "pair": [x, y],
                    "family": None, "n": n, "values": v})
    return out


def indices(rows: List[dict], index_rows=INDEX_ROWS) -> List[dict]:
    """Per index: mean, SD and n per interface; the mean paired difference per pair; Cronbach's alpha per interface."""
    out = []
    for name, label, made_of in index_rows:
        items = INDICES[name]
        per = {c: mean_sd(r["idx"][name][c] for r in rows if r["idx"][name][c] is not None) for c in CONDITIONS}
        diffs, n_pairs = {}, {}
        for x, y in DIFFERENCES:
            d = [r["idx"][name][x] - r["idx"][name][y] for r in rows
                 if r["idx"][name][x] is not None and r["idx"][name][y] is not None]
            key = "%s-%s" % (x, y)
            n_pairs[key] = len(d)
            diffs[key] = statistics.mean(d) if d else None
        alpha = None
        if len(items) > 1:
            alpha = {}
            for c in CONDITIONS:
                table = []
                for r in rows:
                    answers = (r["blocks"].get(c) or {}).get("answers")
                    vals = [item_value(answers, i) for i in items]
                    if all(v is not None for v in vals):
                        table.append(vals)
                alpha[c] = cronbach_alpha(table)
        out.append({"key": name, "label": label, "made_of": made_of, "single_item": len(items) == 1,
                    "n": {c: per[c]["n"] for c in CONDITIONS}, "n_pairs": n_pairs,
                    "values": {"mean": {c: per[c]["mean"] for c in CONDITIONS},
                               "sd": {c: per[c]["sd"] for c in CONDITIONS}, "diff": diffs, "alpha": alpha}})
    return out


def best_worst(rows: List[dict]) -> List[dict]:
    """Per criterion: how often each interface was named best (rank 1) and worst (the last rank)."""
    out = []
    last = len(CONDITIONS)
    for criterion in CONFIRM + ("overall",):
        field = RANK[criterion]
        out.append({"criterion": criterion, "label": CRITERION_LABEL[criterion] if criterion != "ease" else "Ease of use",
                    "n": len(rows),
                    "values": {"best": {c: sum(1 for r in rows if r["ranks"][field][c] == 1) for c in CONDITIONS},
                               "worst": {c: sum(1 for r in rows if r["ranks"][field][c] == last) for c in CONDITIONS}}})
    return out


def samples(valid_rows: List[dict], completer_rows: List[dict]) -> List[dict]:
    """The five samples of the sensitivity table with the nine shares of each (the family's Holm is not repeated)."""
    subsets = (
        ("Valid", "the main sample", valid_rows),
        ("All completers", "every complete case, without the exclusions", completer_rows),
        ("No failed attention check", "valid, and no check failed",
         [r for r in valid_rows if all(b["attention_passed"] is not False for b in r["p"]["blocks"].values())]),
        ("Text request with a recognised clause", "valid, and a text request found something, whatever button sent it",
         [r for r in valid_rows if (r["blocks"].get("t") or {}).get("text_found", 0) > 0]),
        ("Example request had a mark", "valid, and a list request of the examples carried a mark",
         [r for r in valid_rows if (r["blocks"].get("c") or {}).get("example_marked", 0) > 0]),
    )
    out = []
    for label, rule, sub in subsets:
        shares = {}
        for hid, criterion, x, y, _ in HYPOTHESES:
            shares[hid] = share_test(sub, criterion, x, y)["share"]
        out.append({"label": label, "rule": rule, "n": len(sub), "values": {"shares": shares}})
    return out


def applies(conf: dict) -> Optional[str]:
    """None when the design is the three-interface study this analysis is planned for, else why it is not."""
    ids = sorted(str(m.get("id")) for m in (conf.get("models") or []))
    if ids != sorted(CONDITIONS):
        return "this design does not compare the three interfaces S, T and C (its approaches: %s)" % (
            ", ".join(ids) or "none")
    if not str(conf.get("questionnaire_file") or "").endswith("_ranks.html"):
        return "this design has no final page that compares the three approaches"
    return None


def report(people: List[dict], conf: dict) -> dict:
    """The planned analysis for the Questionnaires tab (see the module docstring)."""
    why = applies(conf)
    if why is not None:
        return {"applies": False, "why": why}
    target = _int(conf.get("participants_needed"))
    index_rows = INDEX_ROWS + ((GOAL_ROW,) if conf.get("require_goal") else ())
    table, valid, completers = population(people, target)
    valid_rows, completer_rows = make_rows(valid, index_rows), make_rows(completers, index_rows)
    names = {str(m.get("id")): m.get("name") for m in conf.get("models") or []}
    return {
        "applies": True,
        "conditions": [{"id": c, "letter": LETTER[c], "name": names.get(c)} for c in CONDITIONS],
        "participants": table,
        "confirmatory": confirmatory(valid_rows),
        "indices": indices(valid_rows, index_rows),
        "best_worst": best_worst(valid_rows),
        "samples": samples(valid_rows, completer_rows),
        "differences": ["%s-%s" % pair for pair in DIFFERENCES],
        "not_here": list(NOT_HERE),
        "source_note": SOURCE_NOTE,
    }


def without_values(node):
    """The report without what the participants answered: every ``values`` entry is removed, in place (the rows, their
    labels and their numbers of participants stay)."""
    if isinstance(node, dict):
        node.pop("values", None)
        for child in node.values():
            without_values(child)
    elif isinstance(node, list):
        for child in node:
            without_values(child)
    return node


# ---- the live database ------------------------------------------------------------------------------------------------

_WITH_PAYLOAD = ("approach-started", "approach-complete", "approach-questionnaire", "final-questionnaire",
                 "text-steering-parsed", "example-steering-applied")


def people_of_study(study, conf: dict, excluded: Iterable[int] = ()) -> List[dict]:
    """One record per participation that counts (test and withdrawn left out), with the exclusion facts the export
    computes: a repeated entry of the same Prolific ID, the completeness verdict and the time rule."""
    from server.platform.eventlog import export
    from server.platform.eventlog.models import StudyCompleteness, StudyEvent
    from server.platform.persistence.base_models import Participation
    from server.platform.persistence.db import db

    left_out = set(excluded)
    parts = [p for p in Participation.query.filter(Participation.user_study_id == study.id).order_by(Participation.id)
             if p.id not in left_out]
    if not parts:
        return []
    ids = [p.id for p in parts]
    repeats = export.repeat_entries(parts)
    checks = {c.participation_id: c.complete for c in
              StudyCompleteness.query.filter(StudyCompleteness.participation_id.in_(ids))}
    events: Dict[int, List[dict]] = {pid: [] for pid in ids}
    cols = (StudyEvent.participation_id, StudyEvent.seq, StudyEvent.type, StudyEvent.approach_id,
            StudyEvent.approach_index, StudyEvent.iteration, StudyEvent.server_ts)
    base = db.session.query(*cols, StudyEvent.payload).filter(
        StudyEvent.study_id == study.id, StudyEvent.source == "server", StudyEvent.type.in_(_WITH_PAYLOAD))
    lists = db.session.query(*cols).filter(  # the first list of a block starts its clock: no payload needed
        StudyEvent.study_id == study.id, StudyEvent.source == "server", StudyEvent.type == "recommendations-shown",
        StudyEvent.iteration == 1)
    for row in list(base.all()) + [tuple(r) + (None,) for r in lists.all()]:
        pid, seq, typ, approach_id, approach_index, iteration, server_ts, payload = row
        if pid in events:
            events[pid].append({"seq": seq, "type": typ, "approach_id": approach_id, "approach_index": approach_index,
                                "iteration": iteration, "server_ts": server_ts, "payload": payload or {}})
    n_blocks = max(1, len(conf.get("models") or []))
    out = []
    for p in parts:
        evs = sorted(events[p.id], key=lambda e: e["seq"] or 0)
        duration = ((p.time_finished - p.time_joined).total_seconds()
                    if p.time_finished and p.time_joined else None)
        blocks = export.block_seconds(evs)
        out.append(person(p.id, evs, finished=p.time_finished is not None, duration_s=duration,
                          complete_flag=checks.get(p.id), duplicate=repeats.get(p.id, False), n_blocks=n_blocks,
                          time_excluded=export.time_excluded(duration, blocks, n_blocks)))
    return out


def planned_payload(study, conf: dict, excluded: Iterable[int] = ()) -> dict:
    """The report of a study from the live database (values included: the caller withholds them while it is open)."""
    if applies(conf) is not None:
        return report([], conf)
    return report(people_of_study(study, conf, excluded), conf)
