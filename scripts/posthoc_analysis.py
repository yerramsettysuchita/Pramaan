"""POST-HOC, not pre-declared analyses of the stored predictions (read-only: no model, no GPU, no network).

Usage: python scripts/posthoc_analysis.py [--out results/posthoc] [--only scope_exceptions]

exact_accuracy on the full set stays the primary metric. Nothing here changes an arm, a prompt, a setting, a prediction
or a frozen file, and no result here is used to choose anything. Every predictions file is checked against the SHA-256
in results/ before it is read (analyse_results.load_records). Intervals use analyse_results.bootstrap itself (item
bootstrap, 1,000 resamples, seed 2026, the same resampled items for every arm).

Writes <out>/<name>.json and <name>.md for
  paired_extra          E4-S0, E4-E0-3shot, E5-E0-3shot on test_v1; E4-E0-3shot on val_multi_v1
  explanation_audit     10 E3 T2 items whose explanation check failed and 5 E0 items whose check passed (random.Random(2026)
                        samples of the sorted ids), with the failing condition; the reading of each text is by hand
  cannot_verify_test    cannot_verify false positives of E3, E4, E5 on test_v1 (classes of scripts/audit_cannot_verify.py)
                        and the exact misses that are correct when cannot_verify alone is ignored
  clean_subset          exact_accuracy and flag_f1 on the items whose gold has no split/OCR artifact name
  scope_exceptions      val_v1 and test_v1: gold flags that are check_scope only because the Annex II entry has an exception
                        the verifier cannot rule out, and how often E3, E4, E5 said not_allowed for exactly those flags
An output file that exists with other content is not overwritten.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyse_results as A  # noqa: E402
import audit_cannot_verify as C  # noqa: E402
from pramaan import eval_infer as ei, eval_report as er, verifier as V  # noqa: E402
from pramaan.certify_adapted import conclusion_check, explanation_check, explanation_text  # noqa: E402
from pramaan.rules import normalize_name  # noqa: E402
from pramaan.score import _as_list, _input_tokens, _resolve, parse_verdict  # noqa: E402

FIRST = "POST-HOC, not pre-declared; exact_accuracy on the full set stays primary"
METRICS = ("exact_accuracy", "flag_f1", "flags_exact_accuracy")
FOOT = "† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong."
OUTPUTS = ROOT / "results" / "kaggle_outputs"
CV_ARMS = ("E3", "E4", "E5")

# Read by hand on 17 Dec 2026 against the gold answer and the rule table; keyed by item so a changed sample fails.
READ_E3 = {
    "test-T2-0852": "Wrong. The ingredient is in Annex V/26, not III/155. The 0.5 % limit and 'exceeds' are right.",
    "test-T2-0860": "Wrong. 1.5 % is not a limit of this rule (2 % general, 4.5 % professional use), and 2.25 % is within the professional limit. The entry is III/15b, the answer says III/15.",
    "test-T2-0914": "Wrong. The rule is III/312, not III/155. The 0.001 % limit and 'within' are right.",
    "test-T2-0963": "Wrong. The rules are III/98 and V/3, not III/155, and 1.5 % is not a limit of either.",
    "test-T2-1057": "Wrong. The rule is V/45, not III/155. The 0.1 % limit is right, the 'scope must be checked' is not.",
    "test-T2-1062": "Wrong. The rule is VI/23, not III/155, and the limit is 10 %, not 5 %. The check misses the second error: 5 % is the concentration in the question, which it accepts.",
    "test-T2-1131": "Wrong. The rules are III/16 and III/16#2, not III/155. The 2 % limit is that of III/16#2; the stricter 1 % is not mentioned.",
    "test-T2-1241": "Wrong. The rules are III/61 and V/7, not III/155; 0.05 % is not a limit of either, and the level does not exceed one.",
    "test-T2-1253": "Wrong. The rule is III/188, not VI/35 (Annex VI is UV filters and has no entry 35), and the limit is 2 %, not 1 %. The check misses the second error: 1 % is the concentration in the question.",
    "test-T2-1288": "Wrong. The rule is III/276, not III/155. The 1 % limit and 'within' are right.",
}
READ_E0 = {
    "test-T1-0262": "Wrong but passes. It calls every ingredient permitted with no unverified name. Gold has 4 flags (COCAMIDE DEA, BHT, BENZYL ALCOHOL twice) and one name that cannot be verified. The sentence names no ingredient, entry or percentage next to the claim, so nothing is checked.",
    "test-T1-0721": "Wrong but passes. It calls sodium fluoride prohibited under Annex II; it is restricted (III/31, 0.15 %). 'Prohibited in ...' is read as a scoped ban and 'Annex II' has no entry number, so neither is checked.",
    "test-T2-1138": "Wrong but passes. It calls the substance prohibited by Annex II; it is restricted (III/9a, 2 %). 'Annex II' has no entry number, and the negative conclusion agrees with the gold verdict over_limit.",
    "test-T2-1154": "Wrong but passes. It states a 0.001 % limit for rinse-off products; the limit is 1 %. The text never writes the ingredient's name, so the percentage is not attributed and not checked.",
    "test-T5-1983": "Wrong but passes. It calls IODOPROPYNYL BUTYLCARBAMATE prohibited; it is allowed up to a limit (V/56). 'Prohibited in ...' is read as a scoped ban and 'Annex II' has no entry number.",
}


def load(mode: str):
    """(items, records by arm, {arm: True when the float32 check did not run})"""
    an = json.loads((ROOT / "results" / f"analysis_{mode}.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "results" / f"results_{mode}.json").read_text(encoding="utf-8"))
    items = A.load_items(mode, an["items_sha256"])
    shas = {a: v["predictions_sha256"] for a, v in res["arms"].items()}
    shas.update({a: v["predictions_sha256"] for a, v in an["unchecked_arms"].items()})
    recs = {}
    for a in shas:                                        # val_multi ran only some arms
        hits = [p for p in OUTPUTS.glob(f"{'test_[AB]' if mode == 'test' else mode}/predictions/{mode}/{a}.jsonl")]
        assert len(hits) == 1, f"{mode} {a}: {hits}"
        recs[a] = A.load_records(hits[0].parent, a, shas[a], items)
    return an, items, recs, {a: a in an["unchecked_arms"] for a in recs}


def boot(rows: dict, pairs=()) -> dict:
    keep, A.METRICS = A.METRICS, METRICS                # the same function, only the three metrics asked for
    try:
        return A.bootstrap(rows, pairs, er.BOOTSTRAP_N)
    finally:
        A.METRICS = keep


def certified_rows(items, recs) -> dict:
    out = {}
    for a in A.CERTIFIED:
        rr, _ = A.certified_records(recs[a], items)
        out[f"{a}_certified"] = er.score_predictions(items, rr)
    return out


def check_against_analysis(b: dict, an: dict) -> int:
    """Every arm interval recomputed here must equal the one in results/analysis_<mode>.json."""
    n = 0
    for a, ms in b.items():
        if a in an["arms"]:
            for m, v in ms.items():
                assert list(v) == list(an["arms"][a]["bootstrap"][m]), f"{a} {m}: {v} != analysis"
                n += 1
    return n


def write(out: Path, name: str, data: dict, md: list[str]) -> None:
    body = json.dumps(data, indent=2, ensure_ascii=False)
    assert body.startswith("{\n")
    js = '{"note": ' + json.dumps(FIRST) + ",\n" + body[2:] + "\n"        # the note is on the first line of the JSON too
    json.loads(js)
    A.write_once(out / f"{name}.json", js.encode("utf-8"))
    A.write_once(out / f"{name}.md", ("\n".join([FIRST, ""] + md) + "\n").encode("utf-8"))
    print(f"wrote {name}.json / .md")


def mark(a, un):
    return f"{a} †" if un.get(a.replace("_certified", "")) else a


# --------------------------------------------------------------------------- the four analyses

def paired_extra(out, test, multi):
    data, md = {"n_boot": er.BOOTSTRAP_N, "seed": er.BOOTSTRAP_SEED, "splits": {}}, ["# Extra paired differences", ""]
    for mode, (an, b, un), pairs in (("test", test, (("E4", "S0"), ("E4", "E0-3shot"), ("E5", "E0-3shot"))),
                                     ("val_multi", multi, (("E4", "E0-3shot"),))):
        n = int(next(iter(an["arms"].values()))["summary"]["n"])
        d = {f"{a}-{c}": {"fp32_check_not_run": [x for x in (a, c) if un[x]], "metrics": {m: list(b[f"{a}-{c}"][m]) for m in METRICS}}
             for a, c in pairs}
        data["splits"][mode] = {"items": n, "pairs": d}
        md += [f"## {mode}_v1 ({n:,} items)", "", "Difference in percentage points [95% interval].", "",
               "| Pair | " + " | ".join(METRICS) + " |", "|---|---|---|---|"]
        md += [f"| {k.replace('-', ' minus ', 1)}{' †' if v['fp32_check_not_run'] else ''} | "
               + " | ".join(A._dci(v["metrics"][m]) for m in METRICS) + " |" for k, v in d.items()]
        md.append("")
    md += ["Item bootstrap: " + f"{er.BOOTSTRAP_N:,} resamples, seed {er.BOOTSTRAP_SEED}, the function of scripts/analyse_results.py. "
           "The E5 pair compares a prompt that holds the oracle rule rows with one that does not.", "", FOOT]
    write(out, "paired_extra", data, md)


def explanation_audit(out, items, recs, rows):
    by = {i["id"]: i for i in items}
    e3 = [r for r in rows["E3"] if r["task"] == "T2" and r["expl_checked"]]
    fails = sorted(r["id"] for r in e3 if not r["expl_pass"])
    passes = sorted(r["id"] for r in rows["E0"] if r["expl_checked"] and r["expl_pass"])
    pick = {"E3": sorted(random.Random(er.BOOTSTRAP_SEED).sample(fails, 10)),
            "E0": sorted(random.Random(er.BOOTSTRAP_SEED).sample(passes, 5))}
    assert set(pick["E3"]) == set(READ_E3) and set(pick["E0"]) == set(READ_E0), pick
    samples = []
    for arm, ids in pick.items():
        rec = {r["id"]: r for r in recs[arm]}
        for i in ids:
            t = explanation_text(ei.answer_text(rec[i]))
            failed = explanation_check(by[i], t) + conclusion_check(by[i], t)
            assert bool(failed) == (arm == "E3")
            samples.append({"arm": arm, "id": i, "concentrations": by[i]["concentrations"], "explanation": t,
                            "gold_flags": [{k: f[k] for k in ("inci", "rule_id", "verdict", "limit_text")}
                                           for f in by[i]["gold_full"]["flags"]],
                            "failed_conditions": failed, "reading": (READ_E3 if arm == "E3" else READ_E0)[i]})
    ans = {a: {r["id"]: ei.answer_text(r) for r in recs[a]} for a in recs}
    t2 = [i["id"] for i in items if i["task"] == "T2"]
    stats = {}
    for a in recs:
        c = [r for r in rows[a] if r["task"] == "T2" and r["expl_checked"]]
        stats[a] = {"t2_checked": len(c), "t2_pass": sum(r["expl_pass"] for r in c),
                    "t2_fail_types": dict(Counter(x for r in c for x in r["expl_fail_types"]).most_common()),
                    "t2_answers_with_EU-III-155": sum("EU-III-155" in ans[a][i] for i in t2)}
    gold155 = sum(f["rule_id"] == "EU-III-155" for i in items for f in i["gold"]["flags"] if i["task"] == "T2")
    concl = ("Genuinely wrong explanations, not a checker artifact: all 10 sampled E3 texts state a false legal fact, in each "
             "case at least the annex entry. The rate is not comparable between arms, though: the check only tests claims it "
             "can attribute (entry numbers, percentages next to a name, plain conclusions), so a vague text passes. All 5 "
             "sampled E0 passes are also wrong. Read a pass as \"no checkable error found\", not as \"correct\".")
    data = {"split": "test_v1", "conclusion": concl, "sampling": "random.Random(2026).sample of the sorted ids; E3: T2 with explanation_pass false; E0: any task, pass true",
            "pool_sizes": {"E3_T2_failed": len(fails), "E0_passed": len(passes)}, "t2_by_arm": stats,
            "gold_T2_flags_with_EU-III-155": gold155, "samples": samples}
    s3 = stats["E3"]
    md = ["# Explanation checker audit (test_v1)", "", f"**Conclusion.** {concl}", "",
          f"**Why E3 fails.** E3 passes on {s3['t2_pass']} of {s3['t2_checked']} T2 items. {s3['t2_answers_with_EU-III-155']} of its "
          f"{len(t2)} T2 answers cite EU-III-155, a rule for 4-tert-butyldihydrocinnamaldehyde that is gold for {gold155} T2 flags. "
          "The adapter learned the sentence pattern and fills the citation with a habitual entry number.", "",
          "| Arm | T2 checked | T2 pass | failure types (items) | T2 answers citing EU-III-155 |", "|---|---|---|---|---|"]
    md += [f"| {a}{' †' if a in ('S0', 'E4') else ''} | {s['t2_checked']} | {s['t2_pass']} | "
           + ", ".join(f"{k} {v}" for k, v in s["t2_fail_types"].items()) + f" | {s['t2_answers_with_EU-III-155']} |" for a, s in stats.items()]
    md += ["", FOOT, ""]
    for arm, title in (("E3", f"## E3, T2, explanation_pass false (10 of {len(fails)})"), ("E0", f"## E0, explanation_pass true (5 of {len(passes)})")):
        md += [title, ""]
        for s in (x for x in samples if x["arm"] == arm):
            md += [f"### {s['id']}", "", f"- Text: {' '.join(s['explanation'].split())}",
                   "- Gold: " + "; ".join(f"{f['inci']} {f['rule_id']} {f['verdict']}" for f in s["gold_flags"]),
                   "- Failing condition: " + ("; ".join(f"`{f['type']}`: claim \"{f['claim']}\", truth: {f['truth']}" for f in s["failed_conditions"]) or "none"),
                   f"- Reading: {s['reading']}", ""]
    write(out, "explanation_audit", data, md)


def cannot_verify_test(out, items, recs, rows, un):
    n, arms = len(items), {}
    for a in CV_ARMS:
        res = C.audit(items, {r["id"]: r for r in recs[a]})
        miss = [r for r in rows[a] if not r["exact"]]
        flip = [r["id"] for r in miss if r["parsed"] and r["flag_fp"] + r["flag_fn"] + r["lw_fp"] + r["lw_fn"] == 0]
        fp_only = [r["id"] for r in rows[a] if r["id"] in set(flip) and r["cv_fn"] == 0]
        arms[a] = {"fp32_check_not_run": un[a], "false_positives": len(res["fp"]), "items_with_false_positives": len({r["id"] for r in res["fp"]}),
                   "fp_by_class": {k: sum(r["class"] == k for r in res["fp"]) for k in C.FP_CLASSES},
                   "fp_by_task": dict(sorted(Counter(r["task"] for r in res["fp"]).items())),
                   "fp_most_common_names": Counter(normalize_name(r["name"]) for r in res["fp"]).most_common(10),
                   "exact": n - len(miss), "exact_misses": len(miss), "misses_correct_without_cannot_verify": len(flip),
                   "of_these_only_false_positives": len(fp_only), "exact_accuracy": (n - len(miss)) / n,
                   "exact_accuracy_if_cannot_verify_ignored": (n - len(miss) + len(flip)) / n, "flipped_ids": flip, "false_positive_rows": res["fp"]}
    md = [f"# cannot_verify on test_v1 ({n:,} items)", "",
          "Classes and rules: docstring of `scripts/audit_cannot_verify.py`, the same as in the validation audit. A false positive is a "
          "name the answer lists under cannot_verify that gold does not. Counts are names.", "",
          "| false positives | " + " | ".join(mark(a, un) for a in CV_ARMS) + " |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(str(arms[a]["fp_by_class"][k]) for a in CV_ARMS) + " |" for k in C.FP_CLASSES]
    md += ["| **all** | " + " | ".join(str(arms[a]["false_positives"]) for a in CV_ARMS) + " |",
           "| items with at least one | " + " | ".join(str(arms[a]["items_with_false_positives"]) for a in CV_ARMS) + " |", "",
           "## If cannot_verify alone were ignored", "", "An exact miss flips when its flags and its label warnings are all right and only "
           "cannot_verify is wrong.", "", "| | " + " | ".join(mark(a, un) for a in CV_ARMS) + " |", "|---|---|---|---|"]
    for lab, key in (("exact answers", "exact"), ("exact misses", "exact_misses"), ("misses that flip to correct", "misses_correct_without_cannot_verify"),
                     ("of these, only extra names (no missed name)", "of_these_only_false_positives")):
        md.append(f"| {lab} | " + " | ".join(f"{arms[a][key]:,}" for a in CV_ARMS) + " |")
    for lab, key in (("exact_accuracy (primary)", "exact_accuracy"), ("exact_accuracy with cannot_verify ignored", "exact_accuracy_if_cannot_verify_ignored")):
        md.append(f"| {lab} | " + " | ".join(A._pct(arms[a][key]) for a in CV_ARMS) + " |")
    md += ["", "## Examples", ""]
    for a in CV_ARMS:
        for k in C.FP_CLASSES:
            ex = [r for r in arms[a]["false_positive_rows"] if r["class"] == k][:3]
            if ex:
                md.append(f"- **{mark(a, un)}, {k}**: " + "; ".join(f"`{r['id']}` {r['name']}" for r in ex))
    md += ["", FOOT]
    write(out, "cannot_verify_test", {"split": "test_v1", "items": n, "arms": arms}, md)


def clean_subset(out, items, rows, un):
    _, index, glossary = V.load_data()
    names = sorted(set(index) | set(glossary))
    cls, bad = {}, {}
    for it in items:
        for g in it["gold"]["cannot_verify"]:
            if g not in cls:                                  # listed=[]: only the artifact rule can apply before "unknown"
                cls[g] = C.classify_fn(g, [], index, glossary, names)
            if cls[g] == "gold split/OCR artifact":
                bad.setdefault(it["id"], []).append(g)
    idx = [k for k, it in enumerate(items) if it["id"] not in bad]
    sub = {a: [rows[a][k] for k in idx] for a in rows}
    b = boot(sub)
    invented = {n for it in items for n in (it.get("invented_names") or [])}
    inv_bad = sorted({g for v in bad.values() for g in v if g in invented})
    tasks = {"all": dict(sorted(Counter(i["task"] for i in items).items())), "clean": dict(sorted(Counter(items[k]["task"] for k in idx).items()))}
    full = {a: {m: er._metric_from_sums(rows[a], m) for m in ("exact_accuracy", "flag_f1")} for a in rows}
    size = lambda it: len(V.parse_inci(it["inci_text"]))
    mean = {"clean": sum(size(items[k]) for k in idx) / len(idx), "removed": sum(size(it) for it in items if it["id"] in bad) / len(bad)}
    data = {"split": "test_v1", "mean_ingredients_per_item": mean, "items_all": len(items), "items_clean": len(idx), "items_removed": len(bad),
            "items_by_task": tasks, "distinct_gold_cannot_verify_names": len(cls),
            "distinct_artifact_names": sum(v == "gold split/OCR artifact" for v in cls.values()),
            "invented_names_the_rule_also_calls_artifacts": inv_bad, "n_boot": er.BOOTSTRAP_N, "seed": er.BOOTSTRAP_SEED,
            "arms": {a: {"fp32_check_not_run": bool(un.get(a.replace("_certified", ""))), "exact_accuracy": list(b[a]["exact_accuracy"]),
                         "flag_f1": list(b[a]["flag_f1"]), "full_set": full[a]} for a in rows},
            "removed_items": bad}
    md = ["# Items whose gold answer has no split / OCR artifact name (test_v1)", "",
          f"**{len(idx):,} of {len(items):,} items** are clean; {len(bad):,} are removed because a gold cannot_verify name is an artifact by the "
          "rule in `scripts/audit_cannot_verify.py` (a mid-name period, known names run together, or a misspelling close to a known name).", "",
          "| items | " + " | ".join(tasks["all"]) + " |", "|---|" + "---|" * len(tasks["all"])]
    md += [f"| {k} | " + " | ".join(str(tasks[k].get(t, 0)) for t in tasks["all"]) + " |" for k in ("all", "clean")]
    md += ["", f"The subset is not a random sample: clean items have {mean['clean']:.1f} ingredients on average, removed items "
           f"{mean['removed']:.1f}. Compare arms within a column; do not compare the clean column with the full-set column as progress.", "",
           "| Arm | exact_accuracy, clean [95%] | flag_f1, clean [95%] | exact_accuracy, full set (primary) | flag_f1, full set |", "|---|---|---|---|---|"]
    md += [f"| {mark(a, un)} | {A._ci(b[a]['exact_accuracy'])} | {A._ci(b[a]['flag_f1'])} | {A._pct(full[a]['exact_accuracy'])} | {A._pct(full[a]['flag_f1'])} |" for a in rows]
    md += ["", f"The rule also calls {len(inv_bad)} of the deliberately invented T5 names artifacts (they resemble a known name); their items are "
           "removed too, as the rule was applied unchanged.", "", f"Certified rows: {A.CERT_NOTE}.", "", FOOT]
    write(out, "clean_subset", data, md)


BAN_PREFIX = "Annex II: prohibited only under a condition the input cannot show: "       # verifier._evaluate_prohibited
EXCEPTION = re.compile(r"\bexcept\b|\bunless\b|with the exception", re.I)                 # the exception wordings it matches


def scope_exceptions(out, splits):
    """splits: {split: (items, records by arm, rows by arm, {arm: float32 check did not run})}"""
    data, rules, texts = {"splits": {}}, V.load_data()[0], {}
    md = ["# Annex II exceptions the verifier cannot rule out", "",
          "The verifier does not read the product description to decide whether an Annex II exception applies. It answers check_scope for such an "
          "entry in every product, so gold does too, also where a product is clearly outside the exception (hydroquinone in a face cream; "
          "the exception is for artificial nail systems). An answer of not_allowed is then scored as wrong.", ""]
    for split, (items, recs, rows, un) in splits.items():
        gold = {}                                                          # (item, ingredient, rule) -> exception text
        other = n_flags = n_scope = 0
        for it in items:
            for f in it["gold_full"]["flags"]:
                n_flags += 1
                n_scope += f["verdict"] == "check_scope"
                if f["verdict"] != "check_scope" or not f["reason"].startswith(BAN_PREFIX):
                    continue
                if EXCEPTION.search(f["reason"][len(BAN_PREFIX):]):
                    gold[it["id"], f["inci"], f["rule_id"]] = f["reason"][len(BAN_PREFIX):]
                    texts[f["rule_id"]] = " ".join((rules[f["rule_id"]]["substance_name"] or "").split())
                else:
                    other += 1
        by_rule = Counter(r for _, _, r in gold)
        d = {"items": len(items), "gold_flags": n_flags, "gold_check_scope_flags": n_scope, "gold_flags_with_open_exception": len(gold),
             "items_with_open_exception": len({i for i, _, _ in gold}), "gold_flags_other_annex_ii_conditions": other,
             "gold_flags_by_rule": dict(by_rule.most_common()), "arms": {}}
        any_rule = {(i, n) for i, n, _ in gold}

        def accept(a, same_rule):
            """Accept not_allowed for the gold flags above, nothing else. -> (flags accepted, ids that become exact)"""
            by_row, cited, flipped = {r["id"]: r for r in rows[a]}, [], []
            by_rec = {r["id"]: r for r in recs[a]}
            for it in items:
                rec = by_rec[it["id"]]
                pred = None if rec.get("degenerate_repetition") else parse_verdict(ei.answer_text(rec))
                to_token, hits = _input_tokens(it["inci_text"])[0], []
                for f in _as_list((pred or {}).get("flags")):
                    if isinstance(f, dict) and f.get("verdict") == "not_allowed":
                        key = [it["id"], _resolve(f.get("inci"), to_token), f.get("rule_id")]
                        if (tuple(key) in gold if same_rule else tuple(key[:2]) in any_rule) and key not in hits:
                            hits.append(key)
                            f["verdict"] = "check_scope"
                cited += hits
                if hits and not by_row[it["id"]]["exact"]:
                    new, = er.score_predictions([it], [{**rec, "text": "<verdict>" + json.dumps(pred, ensure_ascii=False) + "</verdict>"}])
                    if new["exact"]:
                        flipped.append(it["id"])
            return cited, flipped

        for a in CV_ARMS:
            cited, flipped = accept(a, True)
            loose, loose_flipped = accept(a, False)
            exact = sum(bool(r["exact"]) for r in rows[a])
            d["arms"][a] = {"fp32_check_not_run": bool(un.get(a)), "said_not_allowed": len(cited), "items": len({h[0] for h in cited}),
                            "by_rule": dict(Counter(h[2] for h in cited).most_common()), "exact": exact, "exact_misses": len(items) - exact,
                            "misses_that_become_exact": len(flipped), "exact_accuracy": exact / len(items),
                            "exact_accuracy_if_accepted": (exact + len(flipped)) / len(items),
                            "said_not_allowed_any_rule": len(loose), "misses_that_become_exact_any_rule": len(loose_flipped),
                            "flipped_ids": flipped, "flipped_ids_any_rule": loose_flipped, "flags": cited}
        data["splits"][split] = d
        arms = d["arms"]
        md += [f"## {split} ({len(items):,} items)", "",
               f"{d['gold_flags_with_open_exception']:,} of {n_flags:,} gold flags ({n_scope:,} of them check_scope) are check_scope because of an Annex II "
               f"exception clause, in {d['items_with_open_exception']:,} items. Another {other:,} are check_scope because of an Annex II condition that is "
               "not an exception (\"if they contain ...\", \"when used as a fragrance\"); they are not counted below.", "",
               "| | " + " | ".join(mark(a, un) for a in CV_ARMS) + " |", "|---|---|---|---|"]
        for lab, key in (("flags that say not_allowed where gold says check_scope (same ingredient and rule)", "said_not_allowed"), ("items with such a flag", "items"),
                         ("exact answers", "exact"), ("exact misses that become exact if those flags alone are accepted", "misses_that_become_exact"),
                         ("not_allowed for the same ingredient under any rule ID", "said_not_allowed_any_rule"), ("exact misses that become exact if these are accepted", "misses_that_become_exact_any_rule")):
            md.append(f"| {lab} | " + " | ".join(f"{arms[a][key]:,}" for a in CV_ARMS) + " |")
        for lab, key in (("exact_accuracy (primary)", "exact_accuracy"), ("exact_accuracy if accepted", "exact_accuracy_if_accepted")):
            md.append(f"| {lab} | " + " | ".join(A._pct(arms[a][key]) for a in CV_ARMS) + " |")
        md += ["", "Most common rule IDs (10 at most):", "", "| Rule | gold flags | " + " | ".join(f"{mark(a, un)}: not_allowed" for a in CV_ARMS) + " |", "|---|---|---|---|---|"]
        md += [f"| {r} | {n:,} | " + " | ".join(str(arms[a]["by_rule"].get(r, 0)) for a in CV_ARMS) + " |" for r, n in by_rule.most_common(10)]
        md.append("")
    order = sorted(texts, key=lambda r: int(re.sub(r"\D", "", r.split("-")[2])))
    data["exception_texts"] = {r: texts[r] for r in order}
    md += ["## The exception texts", "", "| Rule | Annex II entry |", "|---|---|"] + [f"| {r} | {texts[r].replace('|', '/')} |" for r in order]
    md += ["", "How to read this: exact_accuracy ignores rule IDs, so the any-rule rows are the full cost; E3 and E4 rarely cite the right rule. "
           "Whether a product really is outside an exception was not judged here, and for both entries above no label can show it (the content of natural "
           "essences; the refining history). The \"if accepted\" figures are therefore an upper bound on what resolving the exceptions could give, not a "
           "corrected score. Hydroquinone (EU-II-1339) is in no gold answer of either set. Scoring is unchanged.", "", FOOT]
    assert "EU-II-1339" not in texts
    write(out, "scope_exceptions", data, md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/posthoc")
    ap.add_argument("--only", choices=("scope_exceptions",))
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    an, items, recs, un = load("test")
    rows = {x: er.score_predictions(items, r) for x, r in recs.items()}
    _, vitems, vrecs, vun = load("val")
    vrows = {x: er.score_predictions(vitems, vrecs[x]) for x in CV_ARMS}
    scope_exceptions(out, {"val_v1": (vitems, vrecs, vrows, vun), "test_v1": (items, recs, rows, un)})
    if a.only:
        return 0
    rows.update(certified_rows(items, recs))
    b = boot(rows, (("E4", "S0"), ("E4", "E0-3shot"), ("E5", "E0-3shot")))
    man, mitems, mrecs, mun = load("val_multi")
    mrows = {x: er.score_predictions(mitems, mrecs[x]) for x in ("E4", "E0-3shot")}
    mb = boot(mrows, (("E4", "E0-3shot"),))
    print(f"{check_against_analysis(b, an) + check_against_analysis(mb, man)} arm intervals equal results/analysis_*.json")
    paired_extra(out, (an, b, un), (man, mb, mun))
    explanation_audit(out, items, recs, rows)
    cannot_verify_test(out, items, recs, rows, un)
    clean_subset(out, items, rows, un)
    return 0


if __name__ == "__main__":
    sys.exit(main())
