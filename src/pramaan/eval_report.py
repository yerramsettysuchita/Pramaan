"""Evaluation report on top of pramaan.score: per-item results, splits, explanation checks, bootstrap CIs.

Per item (score_predictions):
  parsed      a <verdict> JSON object was found (score.parse_verdict, after removing any think block)
  exact       parsed and no flag / label-warning / cannot-verify error (score.score_item counts all zero;
              flags compare (ingredient, verdict) as score.py does)
  flags_exact parsed and no flag error
  invented_*  T5 only: invented names that the answer lists under cannot_verify
  expl_*      explanation checks from certify_adapted (annex entries, percentages, regulation numbers,
              medical wording, length <= 600, stated conclusions vs gold); an answer with no explanation
              text fails, an unparsed answer is excluded
Aggregates: score.aggregate (micro-averaged precision/recall/F1 etc.) per arm, per task, and per held-out
split; bootstrap 95% CIs by resampling items (same resample indices for every arm, so differences are paired).
Cross-lingual consistency (val_multi_v1): per source item, whether the verdict parsed in each language equals
the English verdict and the gold verdict (cross_lingual_consistency).
"""
from __future__ import annotations

import random
from collections import Counter

from pramaan.certify_adapted import conclusion_check, explanation_check, explanation_text
from pramaan.eval_infer import answer_text
from pramaan.score import _as_list, _input_tokens, _prf, _resolve, aggregate, parse_verdict, score_item
from pramaan.rules import normalize_name

BOOTSTRAP_SEED = 2026
BOOTSTRAP_N = 1000


def _cv_tokens(pred: dict, to_token: dict) -> set:
    return {(_resolve(n, to_token) or n) for n in (pred.get("cannot_verify") or []) if isinstance(n, str)}


def score_predictions(items: list[dict], records: list[dict]) -> list[dict]:
    """One row per item: score.score_item counts plus exact / explanation / cannot-verify fields."""
    by_id = {r["id"]: r for r in records}
    missing = [it["id"] for it in items if it["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} items have no prediction (first: {missing[:3]})")
    rows = []
    for it in items:
        rec = by_id[it["id"]]
        repeated = bool(rec.get("degenerate_repetition"))
        text = "" if repeated else answer_text(rec)    # degenerate repetition is model behaviour: scored as no answer
        s = score_item(text, it)
        errors = s["flag_fp"] + s["flag_fn"] + s["lw_fp"] + s["lw_fn"] + s["cv_fp"] + s["cv_fn"]
        row = {"id": it["id"], "task": it["task"], "lang": it.get("lang", "en"), "heldout": bool(it.get("heldout_rule_ids")),
               "parse_status": rec.get("parse_status"), "degenerate_repetition": repeated, **s,
               "exact": s["parsed"] and errors == 0,
               "flags_exact": s["parsed"] and s["flag_fp"] + s["flag_fn"] == 0}
        if it.get("invented_names"):
            pred = parse_verdict(text) or {}
            to_token, _ = _input_tokens(it["inci_text"])
            listed = _cv_tokens(pred, to_token)
            row["invented_total"] = len(it["invented_names"])
            row["invented_caught"] = sum((_resolve(n, to_token) or n) in listed for n in it["invented_names"])
        else:
            row["invented_total"] = row["invented_caught"] = 0
        if s["parsed"]:
            expl = explanation_text(text)
            failed = ([{"type": "missing"}] if not expl
                      else explanation_check(it, expl) + conclusion_check(it, expl))
            row["expl_checked"] = True
            row["expl_pass"] = not failed
            row["expl_fail_types"] = sorted({f["type"] for f in failed})
        else:
            row["expl_checked"], row["expl_pass"], row["expl_fail_types"] = False, False, []
        rows.append(row)
    return rows


_COUNT_KEYS = ("flag_tp", "flag_fp", "flag_fn", "pred_flags", "consistent_flags", "mentioned", "hallucinated",
               "lw_tp", "lw_fp", "lw_fn", "cv_tp", "cv_fp", "cv_fn")


def summarize(rows: list[dict]) -> dict:
    """score.aggregate plus exact / flags-exact accuracy, explanation pass rate and invented-name recall."""
    if not rows:
        return {"n": 0}
    agg = aggregate([{k: r[k] for k in ("parsed",) + _COUNT_KEYS} for r in rows])
    checked = [r for r in rows if r["expl_checked"]]
    inv = sum(r["invented_total"] for r in rows)
    agg.update({
        "exact_accuracy": sum(r["exact"] for r in rows) / len(rows),
        "flags_exact_accuracy": sum(r["flags_exact"] for r in rows) / len(rows),
        "explanation_pass_rate": (sum(r["expl_pass"] for r in checked) / len(checked)) if checked else None,
        "explanation_checked": len(checked),
        "invented_name_recall": (sum(r["invented_caught"] for r in rows) / inv) if inv else None,
        "false_cannot_verify_per_item": sum(r["cv_fp"] for r in rows) / len(rows),
    })
    return agg


def by_group(rows: list[dict], key: str) -> dict:
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {g: summarize(v) for g, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def parse_status_counts(rows: list[dict]) -> dict:
    return dict(Counter(r["parse_status"] for r in rows).most_common())


MALFORMED = ("invalid_json", "no_verdict")


def output_stats(records: list[dict], cap: int | None = None) -> dict:
    """Per arm: output length in tokens (mean, p95 nearest-rank, max), outputs that hit the cap
    (finish_reason == "length"), and parse failures split into truncated (no parseable verdict and the cap
    was hit) vs malformed (stopped on its own but invalid JSON or no <verdict> block). ok_partial_schema
    answers parse and are counted separately, not as failures."""
    toks = sorted(int(r.get("n_output_tokens") or 0) for r in records)
    n = len(toks)
    st = Counter(r["parse_status"] for r in records)
    return {
        "n": n, "cap": cap,
        "mean_output_tokens": (sum(toks) / n) if n else None,
        "p95_output_tokens": toks[max(0, -(-95 * n // 100) - 1)] if n else None,
        "max_output_tokens": toks[-1] if n else None,
        "hit_cap": sum(r.get("finish_reason") == "length" for r in records),
        "parse_fail_truncated": st.get("truncated", 0),
        "parse_fail_malformed": sum(st.get(k, 0) for k in MALFORMED),
        "partial_schema": st.get("ok_partial_schema", 0),
        "degenerate_repetition": sum(bool(r.get("degenerate_repetition")) for r in records),
    }


def explanation_failures(rows: list[dict]) -> dict:
    return dict(Counter(t for r in rows for t in r["expl_fail_types"]).most_common())


# --------------------------------------------------------------------------- bootstrap

def _metric_from_sums(rows: list[dict], metric: str):
    if metric == "flag_f1":
        return _prf(sum(r["flag_tp"] for r in rows), sum(r["flag_fp"] for r in rows), sum(r["flag_fn"] for r in rows))[2]
    if metric == "label_warning_f1":
        return _prf(sum(r["lw_tp"] for r in rows), sum(r["lw_fp"] for r in rows), sum(r["lw_fn"] for r in rows))[2]
    if metric == "cannot_verify_recall":
        tp, fn = sum(r["cv_tp"] for r in rows), sum(r["cv_fn"] for r in rows)
        return tp / (tp + fn) if tp + fn else None
    if metric == "explanation_pass_rate":
        checked = [r for r in rows if r["expl_checked"]]
        return sum(r["expl_pass"] for r in checked) / len(checked) if checked else None
    field = {"exact_accuracy": "exact", "flags_exact_accuracy": "flags_exact", "parse_rate": "parsed"}[metric]
    return sum(bool(r[field]) for r in rows) / len(rows)


METRICS = ("exact_accuracy", "flags_exact_accuracy", "parse_rate", "flag_f1", "label_warning_f1",
           "cannot_verify_recall", "explanation_pass_rate")


def bootstrap_indices(n: int, n_boot: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]


def _ci(values: list[float]) -> tuple[float | None, float | None]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None, None
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(round(0.975 * (len(vals) - 1)))]
    return lo, hi


def bootstrap(rows_by_arm: dict[str, list[dict]], metrics=METRICS, n_boot: int = BOOTSTRAP_N,
              seed: int = BOOTSTRAP_SEED, pairs: list[tuple[str, str]] | None = None) -> dict:
    """{arm: {metric: (point, lo, hi)}} and {"A-B": {metric: (diff, lo, hi)}} for the given arm pairs.

    Rows of every arm must be in the same item order (score_predictions keeps the items' order)."""
    arms = list(rows_by_arm)
    n = len(rows_by_arm[arms[0]])
    ids = [r["id"] for r in rows_by_arm[arms[0]]]
    for a in arms:
        assert [r["id"] for r in rows_by_arm[a]] == ids, f"{a}: rows are not in the same item order"
    idx = bootstrap_indices(n, n_boot, seed)
    out = {}
    for a in arms:
        rows = rows_by_arm[a]
        out[a] = {}
        for m in metrics:
            point = _metric_from_sums(rows, m)
            out[a][m] = (point, *_ci([_metric_from_sums([rows[i] for i in s], m) for s in idx]))
    for a, b in pairs or []:
        key = f"{a}-{b}"
        out[key] = {}
        for m in metrics:
            pa, pb = _metric_from_sums(rows_by_arm[a], m), _metric_from_sums(rows_by_arm[b], m)
            diffs = []
            for s in idx:
                va = _metric_from_sums([rows_by_arm[a][i] for i in s], m)
                vb = _metric_from_sums([rows_by_arm[b][i] for i in s], m)
                diffs.append(None if va is None or vb is None else va - vb)
            out[key][m] = (None if pa is None or pb is None else pa - pb, *_ci(diffs))
    return out


def error_examples(items: list[dict], records: list[dict], rows: list[dict], k: int = 3) -> list[dict]:
    """Up to k wrong answers per task (unparsed first, then the most errors), with gold for comparison."""
    by_id = {r["id"]: r for r in records}
    item_by_id = {it["id"]: it for it in items}
    out = []
    for task in sorted({r["task"] for r in rows}):
        wrong = [r for r in rows if r["task"] == task and not r["exact"]]
        wrong.sort(key=lambda r: (r["parsed"], -(r["flag_fp"] + r["flag_fn"] + r["lw_fp"] + r["lw_fn"]
                                                  + r["cv_fp"] + r["cv_fn"]), r["id"]))
        for r in wrong[:k]:
            it = item_by_id[r["id"]]
            out.append({"id": r["id"], "task": task, "parse_status": r["parse_status"], "prompt": it["prompt"],
                        "gold": it["gold"], "answer": by_id[r["id"]].get("text"),
                        "errors": {k2: r[k2] for k2 in ("flag_fp", "flag_fn", "lw_fp", "lw_fn", "cv_fp", "cv_fn")}})
    return out


# --------------------------------------------------------------------------- cross-lingual consistency

def canonical_verdict(text, item: dict) -> tuple | None:
    """The parsed verdict as score.score_item compares it: (sorted (ingredient token, verdict) flags, sorted label
    warnings, sorted cannot-verify names), names resolved against the item's own INCI list. None if unparsed.
    So canonical_verdict(text, item) == gold_canonical(item) exactly when score_predictions marks the item exact."""
    pred = parse_verdict(text)
    if pred is None:
        return None
    to_token, _ = _input_tokens(item["inci_text"])

    def tok(n):
        return _resolve(n, to_token) or (normalize_name(n) if isinstance(n, str) else str(n))

    flags = {(tok(f.get("inci")), f.get("verdict")) for f in _as_list(pred.get("flags")) if isinstance(f, dict)}
    return (tuple(sorted(flags, key=repr)),
            tuple(sorted({tok(n) for n in _as_list(pred.get("label_warnings"))}, key=repr)),
            tuple(sorted({tok(n) for n in _as_list(pred.get("cannot_verify"))}, key=repr)))


def gold_canonical(item: dict) -> tuple:
    g = item["gold"]
    return (tuple(sorted({(f["inci"], f["verdict"]) for f in g["flags"]}, key=repr)),
            tuple(sorted(set(g["label_warnings"]), key=repr)), tuple(sorted(set(g["cannot_verify"]), key=repr)))


def cross_lingual_consistency(items: list[dict], records: list[dict], ref_lang: str = "en") -> dict:
    """For each source item: does the verdict parsed in each language equal the English verdict, and gold?

    items carry source_id and lang (val_multi_v1). An unparsed answer equals nothing (not even another unparsed
    one). Returns {"items": [...per source item...], "per_lang": {...}, "all_langs": {...}}:
      per_lang[lang]: n, parsed, matches_gold (+ rates); for lang != ref_lang also the pairs with the English
        answer: agree_with_en, both_correct, en_only_correct, lang_only_correct, both_wrong (+ agree_rate).
      all_langs: items present in every language, how many have one identical parsed verdict in all of them
        (all_agree) and how many are correct in all of them (all_correct)."""
    by_id = {r["id"]: r for r in records}
    missing = [it["id"] for it in items if it["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} items have no prediction (first: {missing[:3]})")
    groups: dict[str, dict[str, dict]] = {}
    for it in items:
        if "source_id" not in it or "lang" not in it:
            raise ValueError(f"{it['id']}: item has no source_id / lang (not a val_multi item)")
        if it["lang"] in groups.setdefault(it["source_id"], {}):
            raise ValueError(f"{it['source_id']}: more than one {it['lang']} item")
        groups[it["source_id"]][it["lang"]] = it
    langs = sorted({it["lang"] for it in items}, key=lambda l: (l != ref_lang, l))
    per_item = []
    for sid, by_lang in groups.items():
        gold = gold_canonical(next(iter(by_lang.values())))
        verdicts = {l: canonical_verdict(answer_text(by_id[it["id"]]), it) for l, it in by_lang.items()}
        ref = verdicts.get(ref_lang)
        row = {"source_id": sid, "task": next(iter(by_lang.values()))["task"], "langs": {}}
        for l, v in verdicts.items():
            row["langs"][l] = {"parsed": v is not None, "matches_gold": v is not None and v == gold,
                               "matches_en": None if l == ref_lang or ref_lang not in verdicts
                               else (v is not None and v == ref)}
        per_item.append(row)

    def rate(a, b):
        return a / b if b else None

    per_lang = {}
    for l in langs:
        rows = [r["langs"][l] for r in per_item if l in r["langs"]]
        d = {"n": len(rows), "parsed": sum(x["parsed"] for x in rows), "matches_gold": sum(x["matches_gold"] for x in rows)}
        d["parse_rate"], d["gold_rate"] = rate(d["parsed"], d["n"]), rate(d["matches_gold"], d["n"])
        if l != ref_lang:
            pairs = [(r["langs"][ref_lang], r["langs"][l]) for r in per_item if l in r["langs"] and ref_lang in r["langs"]]
            d.update({"pairs": len(pairs), "agree_with_en": sum(x["matches_en"] for _, x in pairs),
                      "both_correct": sum(e["matches_gold"] and x["matches_gold"] for e, x in pairs),
                      "en_only_correct": sum(e["matches_gold"] and not x["matches_gold"] for e, x in pairs),
                      "lang_only_correct": sum(x["matches_gold"] and not e["matches_gold"] for e, x in pairs),
                      "both_wrong": sum(not e["matches_gold"] and not x["matches_gold"] for e, x in pairs)})
            d["agree_rate"] = rate(d["agree_with_en"], d["pairs"])
        per_lang[l] = d
    full = [r for r in per_item if set(r["langs"]) == set(langs)]
    all_agree = 0
    for r in full:
        vs = [canonical_verdict(answer_text(by_id[groups[r["source_id"]][l]["id"]]), groups[r["source_id"]][l])
              for l in langs]
        all_agree += vs[0] is not None and all(v == vs[0] for v in vs)
    all_correct = sum(all(x["matches_gold"] for x in r["langs"].values()) for r in full)
    return {"langs": langs, "items": per_item, "per_lang": per_lang,
            "all_langs": {"items": len(full), "all_agree": all_agree, "all_agree_rate": rate(all_agree, len(full)),
                          "all_correct": all_correct, "all_correct_rate": rate(all_correct, len(full))}}
