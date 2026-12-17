"""Score model answers against the compact gold answers.

A model answer is free text containing <verdict>{JSON}</verdict> with the compact schema:
  {"flags":[{"inci","rule_id","verdict"}], "label_warnings":["INCI", ...], "cannot_verify":["NAME", ...]}

Metrics (micro-averaged over items):
- parse_rate: answers with a parseable verdict JSON object.
- flag precision/recall/F1 on (inci, verdict) pairs.
- rule_consistency: share of predicted flags whose rule_id is a rule the named input ingredient
  actually maps to in the rule table.
- hallucinated_rate: share of distinct names in the answer that are not in the input list.
- label-warning precision/recall/F1 on INCI names.
- cannot_verify precision/recall on names.
An unparseable answer counts as predicting nothing.
"""
from __future__ import annotations

import json
import re

from pramaan.rules import normalize_name
from pramaan.verifier import name_candidates, parse_inci, resolve_ingredients

_VERDICT = re.compile(r"<verdict>(.*?)</verdict>", re.S)


def parse_verdict(text) -> dict | None:
    """The first <verdict> JSON object in a model answer, or None."""
    if not isinstance(text, str):
        return None
    m = _VERDICT.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _input_tokens(inci_text: str) -> tuple[dict, dict]:
    """(candidate name -> input token, input token -> rule ids) for one item's input list."""
    names = parse_inci(inci_text)
    to_token = {}
    for n in names:
        for c in name_candidates(n):
            to_token.setdefault(c, n)
    rules_of = {name: set(rids) for name, rids, _ in resolve_ingredients(names)}
    return to_token, rules_of


def _resolve(name, to_token):
    if not isinstance(name, str):
        return None
    n = normalize_name(name)
    for c in [n] + name_candidates(n):
        if c in to_token:
            return to_token[c]
    return None


def _as_list(v):
    return v if isinstance(v, list) else []


def score_item(answer_text, item: dict) -> dict:
    """Raw counts for one item; item needs 'inci_text' and the compact 'gold'."""
    gold = item["gold"]
    to_token, rules_of = _input_tokens(item["inci_text"])
    pred = parse_verdict(answer_text)
    parsed = pred is not None
    pred = pred or {}

    def tok(n):
        return _resolve(n, to_token) or (normalize_name(n) if isinstance(n, str) else str(n))

    gold_flags = {(f["inci"], f["verdict"]) for f in gold["flags"]}
    pred_flag_items = [f for f in _as_list(pred.get("flags")) if isinstance(f, dict)]
    pred_flags = {(tok(f.get("inci")), f.get("verdict")) for f in pred_flag_items}

    consistent = sum(1 for f in pred_flag_items
                     if (t := _resolve(f.get("inci"), to_token)) is not None and f.get("rule_id") in rules_of.get(t, ()))

    mentioned = {n for n in [f.get("inci") for f in pred_flag_items]
                 + _as_list(pred.get("label_warnings")) + _as_list(pred.get("cannot_verify")) if isinstance(n, str)}
    hallucinated = {n for n in mentioned if _resolve(n, to_token) is None}

    gold_lw, pred_lw = set(gold["label_warnings"]), {tok(n) for n in _as_list(pred.get("label_warnings"))}
    gold_cv, pred_cv = set(gold["cannot_verify"]), {tok(n) for n in _as_list(pred.get("cannot_verify"))}
    return {
        "parsed": parsed,
        "flag_tp": len(gold_flags & pred_flags), "flag_fp": len(pred_flags - gold_flags),
        "flag_fn": len(gold_flags - pred_flags),
        "pred_flags": len(pred_flag_items), "consistent_flags": consistent,
        "mentioned": len(mentioned), "hallucinated": len(hallucinated),
        "lw_tp": len(gold_lw & pred_lw), "lw_fp": len(pred_lw - gold_lw), "lw_fn": len(gold_lw - pred_lw),
        "cv_tp": len(gold_cv & pred_cv), "cv_fp": len(pred_cv - gold_cv), "cv_fn": len(gold_cv - pred_cv),
    }


def _ratio(a, b):
    return a / b if b else None


def _prf(tp, fp, fn):
    p, r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    if tp + fp + fn == 0:
        return 1.0, 1.0, 1.0          # nothing to find and nothing claimed
    f1 = 2 * tp / (2 * tp + fp + fn)
    return p, r, f1


def aggregate(rows: list[dict]) -> dict:
    s = {k: sum(r[k] for r in rows) for k in rows[0] if k != "parsed"} if rows else {}
    if not rows:
        return {"n": 0}
    fp, fr, ff = _prf(s["flag_tp"], s["flag_fp"], s["flag_fn"])
    lp, lr, lf = _prf(s["lw_tp"], s["lw_fp"], s["lw_fn"])
    cp, cr, _ = _prf(s["cv_tp"], s["cv_fp"], s["cv_fn"])
    return {
        "n": len(rows), "parse_rate": sum(r["parsed"] for r in rows) / len(rows),
        "flag_precision": fp, "flag_recall": fr, "flag_f1": ff,
        "rule_consistency": _ratio(s["consistent_flags"], s["pred_flags"]),
        "hallucinated_rate": _ratio(s["hallucinated"], s["mentioned"]) or 0.0,
        "label_warning_precision": lp, "label_warning_recall": lr, "label_warning_f1": lf,
        "cannot_verify_precision": cp, "cannot_verify_recall": cr,
    }


def score(answers: list, items: list[dict]) -> dict:
    """answers[i] is the model's text for items[i]."""
    assert len(answers) == len(items)
    return aggregate([score_item(a, it) for a, it in zip(answers, items)])


def gold_answer(item: dict) -> str:
    return "<verdict>" + json.dumps(item["gold"], ensure_ascii=False) + "</verdict>"
