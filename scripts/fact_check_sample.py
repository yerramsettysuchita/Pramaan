"""Draw, show and report the hand-checked sample of failed Adaption claims. No API calls.

Usage:
  python scripts/fact_check_sample.py draw      print the 50 sampled claims with everything needed to review them
  python scripts/fact_check_sample.py report    join the sample with docs/fact_check_labels.json and write
                                                docs/fact_check_sample.csv, docs/fact_check_spotcheck.md and the
                                                "Hand check" section of docs/ADAPTION_FACT_CHECK.md

Sample design (fixed, recorded in the outputs):
  population  every failed claim of type annex_entry, percentage, conclusion or regulation in
              full_v2_certification.jsonl and full_v3x_certification.jsonl, in file order (medical, missing and
              length are excluded: medical is a wording rule, the other two are not claims about the rules)
  allocation  50 claims split over the four types in proportion to their failure counts (largest remainder),
              then within each type over languages the same way, with at least one claim for every language that
              has failures of that type when the type gets at least as many claims as it has languages
  draw        random.Random(SEED).sample within each (type, language) cell, cells in a fixed order
  spot check  random.Random(SEED + 1).sample(10 of the 50)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

P = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
LABELS = DOCS / "fact_check_labels.json"
SEED = 20261214
N = 50
N_SPOT = 10
TYPES = ("annex_entry", "percentage", "conclusion", "regulation")
LANGS = ("en", "fr", "hi", "te")
CERTS = (("v2", "full_v2_certification.jsonl", "full_v2.jsonl", "seed_train_v1_meta.jsonl"),
         ("v3x", "full_v3x_certification.jsonl", "full_v3_extra.jsonl", "seed_train_v3_extra_meta.jsonl"))
LABEL_SET = ("real_error", "checker_mistake", "unclear")


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def largest_remainder(weights: dict, total: int) -> dict:
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def population() -> list[dict]:
    pop = []
    for run, cert, _, _ in CERTS:
        for line_no, r in enumerate(jl(P / cert), 1):
            for k, c in enumerate(r["failed_claims"]):
                if c["type"] in TYPES:
                    pop.append({"run": run, "cert_line": line_no, "claim_index": k, "row_id": r["row_id"],
                                "lang": r["lang"], "task": r["task"], "decision": r["decision"], **c})
    return pop


def allocation(pop: list[dict]) -> dict:
    by_type = largest_remainder(Counter(c["type"] for c in pop), N)
    alloc = {}
    for t in TYPES:
        langs = Counter(c["lang"] for c in pop if c["type"] == t)
        cell = largest_remainder(langs, by_type[t])
        if by_type[t] >= len(langs):
            for l in langs:
                while cell[l] == 0:
                    donor = max(cell, key=lambda k: (cell[k], k))
                    cell[donor] -= 1
                    cell[l] += 1
        alloc[t] = {l: cell[l] for l in LANGS if l in cell}
    return alloc


def draw() -> tuple[list[dict], dict]:
    pop = population()
    alloc = allocation(pop)
    rng = random.Random(SEED)
    sample = []
    for t in TYPES:
        for l in LANGS:
            k = alloc[t].get(l, 0)
            cell = [c for c in pop if c["type"] == t and c["lang"] == l]
            sample += rng.sample(cell, k)
    for i, c in enumerate(sample, 1):
        c["sample_id"] = f"S{i:02d}"
    return sample, {"population": Counter(c["type"] for c in pop), "allocation": alloc,
                    "population_by_lang": {t: Counter(c["lang"] for c in pop if c["type"] == t) for t in TYPES}}


def context_lines(sample: list[dict]) -> dict:
    """sample_id -> (full explanation line or sentence holding the claim, product meta)."""
    from pramaan import certify_adapted as ca
    raw_by, meta_by = {}, {}
    for run, cert, raw, meta in CERTS:
        rows = jl(P / raw)
        certs = jl(P / cert)
        metas = {m["row_id"]: m for m in jl(P / meta)}
        seed_name = "seed_train_v1.jsonl" if run == "v2" else "seed_train_v3_extra.jsonl"
        by_prompt = {s["prompt"]: s["row_id"] for s in jl(P / seed_name)}
        matched = [r for r in rows if (r.get("row_id") if r.get("row_id") in metas else by_prompt.get(r.get("prompt")))]
        for line_no, (r, c) in enumerate(zip(matched, certs), 1):
            raw_by[(run, line_no)] = r
            meta_by[(run, line_no)] = metas[c["row_id"]]
    out = {}
    for s in sample:
        r = raw_by[(s["run"], s["cert_line"])]
        text = ca.explanation_text(r.get("enhanced_completion"))
        ctx = s.get("context") or ""
        full = next((ln.strip() for ln in text.splitlines() if ctx and ctx[:120] in ln.strip()), None)
        if full is None and s["type"] == "regulation":
            m = text.find(s["claim"])
            full = text[max(0, m - 200): m + 200].replace("\n", " ") if m >= 0 else ""
        out[s["sample_id"]] = (full or ctx, meta_by[(s["run"], s["cert_line"])], text)
    return out


def rule_rows(ids: list[str]) -> list[dict]:
    from pramaan.verifier import load_data
    rules = load_data()[0]
    out = []
    for rid in ids:
        r = rules.get(rid)
        if r is None:
            out.append({"rule_id": rid, "missing": True})
            continue
        out.append({"rule_id": rid, "substance": r.get("substance_name"), "inci": r.get("inci_names"),
                    "scope": (r.get("product_scope_raw") or "")[:300], "max": (r.get("max_conc_raw") or "")[:300],
                    "other": (r.get("other_raw") or "")[:200],
                    "branches": [{k: b[k] for k in ("scope", "max_pct", "min_pct", "alt_pct", "limit_type") if b.get(k)}
                                 for b in r.get("branches") or []]})
    return out


def ingredient_rules(meta: dict, name: str | None) -> list[str]:
    from pramaan.verifier import parse_inci, resolve_ingredients
    if not name:
        return []
    for n, rids, _ in resolve_ingredients(parse_inci(meta["inci_text"])):
        if n == name:
            return list(rids)
    return []


def cmd_draw() -> int:
    sample, info = draw()
    ctx = context_lines(sample)
    print(json.dumps({"seed": SEED, **{k: v for k, v in info.items()}}, default=dict, indent=1))
    for s in sample:
        line, meta, _ = ctx[s["sample_id"]]
        rids = ingredient_rules(meta, s.get("ingredient"))
        print(f"\n=== {s['sample_id']} {s['type']} {s['lang']} {s['run']} {s['row_id']} {s['task']} ({s['decision']})")
        print(f"claim: {s['claim']} | ingredient: {s.get('ingredient')} | checker truth: {s['truth']}")
        print(f"product: {meta['product_type']} | context: {meta.get('product_context')} | conc: {meta.get('concentrations')}")
        print(f"line: {line}")
        for g in meta.get("gold", {}).get("flags", []):
            if g["inci"] == s.get("ingredient"):
                print(f"gold flag: {g}")
        print("ingredient rules:", json.dumps(rule_rows(rids), ensure_ascii=False))
        if s.get("claimed_rule_id"):
            print("claimed rule:", json.dumps(rule_rows([s["claimed_rule_id"]]), ensure_ascii=False))
    return 0


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


SECTION_START = "<!-- hand-check:start -->"
SECTION_END = "<!-- hand-check:end -->"


def cmd_report() -> int:
    sample, info = draw()
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    if sorted(labels) != sorted(s["sample_id"] for s in sample):
        raise SystemExit("labels do not cover exactly the 50 sampled claims")
    for sid, lab in labels.items():
        if lab["label"] not in LABEL_SET or not lab.get("reason") or "rule_id" not in lab:
            raise SystemExit(f"{sid}: label, reason and rule_id are required")
    ctx = context_lines(sample)
    rows = []
    for s in sample:
        line, meta, _ = ctx[s["sample_id"]]
        lab = labels[s["sample_id"]]
        rows.append({"sample_id": s["sample_id"], "claim_type": s["type"], "lang": s["lang"], "run": s["run"],
                     "row_id": s["row_id"], "task": s["task"], "ingredient": s.get("ingredient") or "",
                     "claim": s["claim"], "checker_truth": s["truth"], "source_text": line,
                     "label": lab["label"], "rule_id": lab["rule_id"], "reason": lab["reason"]})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (DOCS / "fact_check_sample.csv").write_text(buf.getvalue(), encoding="utf-8")

    n = len(rows)
    cnt = Counter(r["label"] for r in rows)
    k = cnt["real_error"]
    lo, hi = wilson(k, n)
    by_type = {t: Counter(r["label"] for r in rows if r["claim_type"] == t) for t in TYPES}
    by_lang = {l: Counter(r["label"] for r in rows if r["lang"] == l) for l in LANGS}
    spot = sorted(random.Random(SEED + 1).sample([r["sample_id"] for r in rows], N_SPOT))

    def tbl(header, body):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                         + ["| " + " | ".join(str(x) for x in b) + " |" for b in body])

    sec = [SECTION_START, "## 5. Hand check of 50 failed claims", "",
           "**This review was done by Claude Code (an AI coding assistant), not by a human.** Each sampled claim was "
           "read against its source explanation and the rule table and labelled real_error, checker_mistake or "
           f"unclear. Ten of the 50 are listed in [fact_check_spotcheck.md](fact_check_spotcheck.md) for a human to "
           "check. That spot check was prepared but not labelled, and neither was the second sheet of 40 rows, "
           "[spot_check_40.csv](spot_check_40.csv). No human has checked these labels.", "",
           f"Sample: {n} failed claims, seed {SEED}, drawn by [scripts/fact_check_sample.py](../scripts/fact_check_sample.py) "
           "from every failed annex, percentage, conclusion and regulation claim, stratified by claim type in "
           "proportion to the failure counts and by language within each type. Every row is in "
           "[fact_check_sample.csv](fact_check_sample.csv).", "",
           tbl(["Label", "Claims", "Share"], [[l, cnt[l], f"{100 * cnt[l] / n:.0f}%"] for l in LABEL_SET]), "",
           f"**Real-error share: {k}/{n} = {100 * k / n:.0f}%, Wilson 95% interval {100 * lo:.0f}% to {100 * hi:.0f}%.**", "",
           "By claim type:", "",
           tbl(["Claim type", "Sampled", "real_error", "checker_mistake", "unclear"],
               [[t, sum(by_type[t].values()), by_type[t]["real_error"], by_type[t]["checker_mistake"],
                 by_type[t]["unclear"]] for t in TYPES]), "",
           "By language:", "",
           tbl(["Language", "Sampled", "real_error", "checker_mistake", "unclear"],
               [[l, sum(by_lang[l].values()), by_lang[l]["real_error"], by_lang[l]["checker_mistake"],
                 by_lang[l]["unclear"]] for l in LANGS]), "",
           "The sample is stratified, so the overall share weights each claim type by its share of failures. The "
           "interval treats the 50 as a simple random sample, which is close because the strata are proportional.",
           "", SECTION_END]
    doc = DOCS / "ADAPTION_FACT_CHECK.md"
    text = doc.read_text(encoding="utf-8")
    if SECTION_START in text:
        text = text[:text.index(SECTION_START)] + "\n".join(sec) + text[text.index(SECTION_END) + len(SECTION_END):]
    else:
        text = text.replace("## Limits of this check", "\n".join(sec) + "\n\n## Limits of this check", 1)
    doc.write_text(text, encoding="utf-8")

    spot_md = ["# Spot check: 10 of the 50 hand-checked claims", "",
               f"Chosen with random.Random({SEED + 1}).sample from the 50 by "
               "[scripts/fact_check_sample.py](../scripts/fact_check_sample.py). Claude Code labelled them. This "
               "spot check was prepared for a person but not labelled, so the \"Your label\" lines are empty.", ""]
    for sid in spot:
        r = next(x for x in rows if x["sample_id"] == sid)
        s = next(x for x in sample if x["sample_id"] == sid)
        _, meta, _ = ctx[sid]
        ids = [x for x in re.findall(r"EU-[IV]+-\d+[a-z]?", r["rule_id"] + " " + r["checker_truth"]
                                     + " " + (s.get("claimed_rule_id") or ""))]
        rr = rule_rows(list(dict.fromkeys(ids)))
        rule_txt = "<br>".join(
            (f"**{x['rule_id']}**: not in the rule table" if x.get("missing") else
             f"**{x['rule_id']}** {x['substance']} ({', '.join(x['inci'] or [])}); scope: {x['scope'] or '-'}; "
             f"max: {x['max'] or '-'}").replace("|", "/").replace("\r", " ").replace("\n", " ") for x in rr) or "no rule row"
        spot_md += [f"## {sid} · {r['claim_type']} · {r['lang']} · {r['run']} row {r['row_id']} ({r['task']})", "",
                    f"Product: {meta['product_type']}; context: {meta.get('product_context') or '-'}; "
                    f"concentrations in the prompt: {json.dumps(meta.get('concentrations')) if meta.get('concentrations') else 'none'}", "",
                    "| Claim | Source text | Rule row |", "|---|---|---|",
                    "| " + " | ".join(x.replace("|", "/").replace("\n", " ") for x in
                                      (f"{r['ingredient'] or '-'}: {r['claim']}", r["source_text"])) + f" | {rule_txt} |", "",
                    f"Claude Code's label: **{r['label']}** ({r['rule_id']}). {r['reason']}", "",
                    "Your label: real_error / checker_mistake / unclear", ""]
    (DOCS / "fact_check_spotcheck.md").write_text("\n".join(spot_md), encoding="utf-8")
    print(f"labels {dict(cnt)}; real-error share {k}/{n} = {k / n:.3f}, Wilson 95% [{lo:.3f}, {hi:.3f}]; spot check {spot}")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draw", "report"])
    return cmd_draw() if ap.parse_args().cmd == "draw" else cmd_report()


if __name__ == "__main__":
    raise SystemExit(main())
