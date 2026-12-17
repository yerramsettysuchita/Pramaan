"""Fact check of the Adaption-enhanced completions against the EU rule table. No API calls.

Usage: python scripts/adaption_fact_check.py            writes docs/ADAPTION_FACT_CHECK.md
       python scripts/adaption_fact_check.py --check    exits 1 if the document is not what the script writes now

Inputs (data/processed/), read only:
  full_v2_certification.jsonl, full_v3x_certification.jsonl   the recorded result of every row (failed claims)
  full_v2.jsonl, full_v3_extra.jsonl                          the raw Adaption output those were computed from
  seed_train_v1*.jsonl, seed_train_v3_extra*.jsonl            the seed rows and their gold meta
  e2_train.jsonl                                              the E2 training set (raw English Adaption rows)
and data/interim/rules_eu_v1.parquet through the verifier.

The certification files record only the claims that FAILED. To count every claim that was checked, the script
replays the certification (pramaan.certify_adapted.certify_row, unchanged) on the raw rows and requires that the
replayed failed claims equal the recorded ones for every row. It then finds every claim the checker looked at
with the checker's own patterns (the detection half of explanation_check and conclusion_check) and requires that
every failed claim is one of them. A checked claim that did not fail passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from certify_pilot import load_meta_with_current_gold  # noqa: E402
from pramaan import certify_adapted as ca  # noqa: E402

P = ROOT / "data" / "processed"
DOC = ROOT / "docs" / "ADAPTION_FACT_CHECK.md"
RUNS = (  # (name, certification file, raw Adaption output, seed prompts, seed meta)
    ("v2", "full_v2_certification.jsonl", "full_v2.jsonl", "seed_train_v1.jsonl", "seed_train_v1_meta.jsonl"),
    ("v3x", "full_v3x_certification.jsonl", "full_v3_extra.jsonl", "seed_train_v3_extra.jsonl",
     "seed_train_v3_extra_meta.jsonl"),
)
LANGS = ("en", "fr", "hi", "te")
TYPE_ORDER = ("annex_entry", "percentage", "conclusion", "regulation", "medical", "missing", "length")
TYPE_NAME = {"annex_entry": "annex or entry number", "percentage": "percentage", "conclusion": "conclusion",
             "regulation": "regulation number", "medical": "medical wording", "missing": "no explanation at all",
             "length": "explanation longer than 600 characters"}
EXAMPLES = (  # (type, row_id, claim): chosen by reading the failures; the script re-finds each and reads the truth
    ("annex_entry", "seedx-01129", "Annex VI/28"),
    ("percentage", "seed-00525", "1 %"),
    ("conclusion", "seed-00404", "positive"),
)
# Failed claims that are checker errors, found while choosing the examples (not a measured rate); the script
# requires each to be among the recorded failures. (row_id, type, ingredient, claim, why it is not a real error)
KNOWN_FALSE_FAILURES = (
    ("seed-00312", "percentage", "CYCLOPENTASILOXANE", "0.1 %",
     "the 0.1% wash-off restriction for D5 is set under REACH (Annex XVII, entry 70), outside the Cosmetics "
     "Regulation annexes the rule table covers, so the table has no value to compare with"),
    ("seed-00782", "percentage", "EUGENIA CARYOPHYLLUS (CLOVE) LEAF OIL", "90 %",
     "the sentence describes how much eugenol the oil contains, not a limit"),
    ("seed-00167", "percentage", "ETHYLHEXYL METHOXYCINNAMATE", "5 %",
     "the 5% is the limit Adaption gives for butyl methoxydibenzoylmethane, which matches EU-VI-8 (max 5%); the "
     "product list misspells that name as BUTYL METHOXYDIBENZOLYLMETHANE, so the checker does not recognise it and "
     "gives the 5% to the nearest name it does recognise"),
)


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(c: dict) -> tuple:
    return (c["type"], c.get("ingredient"), c["claim"].lower(), c.get("context"))


def checked_claims(meta: dict, completion, lang: str) -> list[dict]:
    """Every claim certify_row looks at for this completion, deduplicated like the checker does."""
    text = ca.explanation_text(completion)
    if not text:
        return [{"type": "missing", "claim": "no explanation text"}]
    facts = ca._RowFacts(meta)
    out = [{"type": "length", "claim": f"{len(text)} characters"}]
    for line in text.splitlines():
        ctx = line.strip()[:200]
        found = [(m.start(), m.group(1).upper(), m.group(2).lower()) for m in ca._ANNEX_ENTRY.finditer(line)]
        found += [(m.start(), m.group(2).upper(), m.group(1).lower()) for m in ca._ENTRY_OF_ANNEX.finditer(line)]
        for pos, annex, entry in found:
            out.append({"type": "annex_entry", "ingredient": facts.ingredient_near(line, pos),
                        "claim": f"Annex {annex}/{entry}", "context": ctx})
        for m in ca._PCT.finditer(line):
            name = facts.ingredient_near(line, m.start())
            if name:                                  # unattributable percentages are not checked
                out.append({"type": "percentage", "ingredient": name,
                            "claim": f"{ca._fmt(ca._num(m.group(1)))} %", "context": ctx})
    out += [{"type": "regulation", "claim": m.group(0).strip()} for m in ca._REGULATION.finditer(text)]
    if lang == "en":                                  # medical words and conclusions: English rows only
        out += [{"type": "medical", "claim": m.group(0)} for m in ca._MEDICAL.finditer(text)]
        for sentence in ca._SENTENCE.split(text):
            for pos, kind, scope in ca._conclusions(sentence):
                name = facts.ingredient_near(sentence, pos)
                if name:
                    claim = f"only in {scope}" if kind == "only" else kind
                    out.append({"type": "conclusion", "ingredient": name, "claim": claim[:80],
                                "context": sentence.strip()[:200]})
    unique = {}
    for c in out:
        unique.setdefault(key(c), c)
    return list(unique.values())


def replay() -> tuple[list[dict], dict]:
    """[{run, row_id, lang, task, decision, failed, checked, completion}] for every certified row."""
    rows, inputs = [], {}
    for run, cert_name, raw_name, seed_name, meta_name in RUNS:
        cert = jl(P / cert_name)
        raw = jl(P / raw_name)
        seed_by_prompt = {r["prompt"]: r["row_id"] for r in jl(P / seed_name)}
        prompt_by_id = {i: p for p, i in seed_by_prompt.items()}
        meta, _ = load_meta_with_current_gold(P / meta_name)
        for name in (cert_name, raw_name, seed_name, meta_name):
            inputs[name] = sha(P / name)
        matched = [r for r in raw if (r.get("row_id") if r.get("row_id") in meta else seed_by_prompt.get(r.get("prompt")))]
        if len(matched) != len(cert):
            raise SystemExit(f"{run}: {len(matched)} raw rows match a seed row, certification has {len(cert)}")
        for r, c in zip(matched, cert):
            rid = r.get("row_id") if r.get("row_id") in meta else seed_by_prompt[r.get("prompt")]
            if rid != c["row_id"]:
                raise SystemExit(f"{run}: row order differs at {rid} / {c['row_id']}")
            original = {"row_id": rid, "prompt": prompt_by_id[rid], "completion": r.get("completion")}
            again = ca.certify_row(original, meta[rid], r.get("enhanced_prompt"), r.get("enhanced_completion"), c["lang"])
            if again["failed_claims"] != c["failed_claims"] or again["decision"] != c["decision"]:
                raise SystemExit(f"{run} {rid} {c['lang']}: replay differs from the recorded certification")
            checked = checked_claims(meta[rid], r.get("enhanced_completion"), c["lang"])
            missing = {key(f) for f in c["failed_claims"]} - {key(x) for x in checked}
            if missing:
                raise SystemExit(f"{run} {rid} {c['lang']}: failed claims not found by the counter: {missing}")
            rows.append({"run": run, "row_id": rid, "lang": c["lang"], "task": c["task"], "decision": c["decision"],
                         "failed": c["failed_claims"], "checked": checked, "meta": meta[rid],
                         "prompt": r.get("enhanced_prompt"), "completion": r.get("enhanced_completion")})
    return rows, inputs


def rules_table():
    from pramaan.verifier import load_data
    return load_data()[0]


def describe_rule(rules: dict, rid: str) -> str:
    r = rules.get(rid)
    if r is None:
        return f"{rid} is not in the rule table"
    name = ", ".join(r.get("inci_names") or []) or r.get("glossary_name") or r.get("substance_name")
    return f"{rid} is {name}"


def pick_examples(rows: list[dict]) -> list[tuple[dict, dict]]:
    picked = []
    for typ, rid, claim in EXAMPLES:
        cands = [(r, f) for r in rows if r["lang"] == "en" for f in r["failed"] if f["type"] == typ
                 and r["row_id"] == rid and f["claim"] == claim]
        if not cands:
            raise SystemExit(f"example not found: {typ} {rid} {claim}")
        picked.append(cands[0])
    return picked


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "n/a"


def table(header: list[str], body: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in body]
    return "\n".join(out)


def render(rows: list[dict], inputs: dict) -> str:
    rules = rules_table()
    n = len(rows)
    langs = [l for l in LANGS if any(r["lang"] == l for r in rows)]
    types_of = [{f["type"] for f in r["failed"]} for r in rows]
    only_length = sum(1 for t in types_of if t == {"length"})
    factual_rows = [r for r, t in zip(rows, types_of) if t - {"length"}]
    no_failure = sum(1 for t in types_of if not t)
    nonfactual_types = [t for t in TYPE_ORDER if t != "length"]

    # 3: claims checked and failed, by type
    chk = Counter(c["type"] for r in rows for c in r["checked"])
    bad = Counter(f["type"] for r in rows for f in r["failed"])
    fact_chk = sum(chk[t] for t in nonfactual_types if t != "missing")
    fact_bad = sum(bad[t] for t in nonfactual_types if t != "missing")

    # E2 training set: raw English Adaption rows
    e2 = jl(P / "e2_train.jsonl")
    inputs["e2_train.jsonl"] = sha(P / "e2_train.jsonl")
    by_id = {(r["row_id"], r["lang"]): r for r in rows}
    e2_rows = [by_id[(x["row_id"], "en")] for x in e2 if (x["row_id"], "en") in by_id]
    e2_fact = [r for r in e2_rows if {f["type"] for f in r["failed"]} - {"length"}]
    if len(e2_rows) != len(e2):
        raise SystemExit(f"E2: {len(e2) - len(e2_rows)} training rows have no certified English row")
    e2_verbatim = sum(1 for x, r in zip(e2, e2_rows) if x["prompt"] == r["prompt"] and x["completion"] == r["completion"])
    false_found = []
    for rid, typ, ing, claim, why in KNOWN_FALSE_FAILURES:
        hit = [(r, f) for r in rows if r["row_id"] == rid and r["lang"] == "en" for f in r["failed"]
               if f["type"] == typ and f.get("ingredient") == ing and f["claim"] == claim]
        if not hit:
            raise SystemExit(f"known false failure not found: {rid} {typ} {ing} {claim}")
        false_found.append((hit[0][0], hit[0][1], why))

    L = []
    L.append("# Fact check of the Adaption-enhanced completions\n")
    L.append("This document is generated by [scripts/adaption_fact_check.py](../scripts/adaption_fact_check.py). "
             "Every number in it comes from that script. No API calls are made.\n")
    L.append("## Summary in plain language\n")
    L.append(f"Adaption rewrote {n:,} training examples for us ({sum(r['run'] == 'v2' for r in rows):,} in the v2 run "
             f"across four languages and {sum(r['run'] == 'v3x' for r in rows):,} English examples in the v3x run). "
             "An automatic checker compared the statements in each rewritten explanation with the EU rule table. It "
             "checks annex and entry numbers, percentages, regulation numbers and, in English only, stated "
             "conclusions such as \"compliant\" or \"prohibited\".\n")
    L.append(f"- **{pct(len(factual_rows), n)} of the rewritten examples ({len(factual_rows):,} of {n:,}) fail at "
             "least one factual check.** The commonest failures are a wrong annex or entry number and a percentage "
             "that does not match the rule.")
    L.append(f"- Of the {fact_chk:,} individual factual statements the checker recognised, {fact_bad:,} failed "
             f"({pct(fact_bad, fact_chk)}).")
    L.append(f"- Another {only_length:,} examples ({pct(only_length, n)}) were factually clean by our checks and failed "
             "only because the explanation was longer than 600 characters.")
    L.append(f"- {no_failure:,} examples ({pct(no_failure, n)}) passed every check.")
    L.append("- These failures did not reach the certified training sets. E3 and E4 never use Adaption's explanation "
             "when any check fails. They use the gold verdict and a template explanation built from the rule table "
             "instead ([certify_adapted.py](../src/pramaan/certify_adapted.py), `certify_row`).")
    L.append(f"- The E2 arm trains on Adaption's English output without repair ({e2_verbatim:,} of its {len(e2):,} "
             f"training rows are byte-identical to Adaption's prompt and completion). {len(e2_fact):,} of those "
             f"{len(e2):,} rows ({pct(len(e2_fact), len(e2))}) fail at least one factual check.\n")
    L.append("These are counts of failed checks, not of confirmed errors. The checker misses statements it does not "
             "recognise, and it also fails some statements that are not wrong. Both are described under "
             "[Limits of this check](#limits-of-this-check). How often a failure is a real error was estimated by "
             "hand on a sample of 50 failed claims, reviewed by Claude Code and not by a human (section 5).\n")

    L.append("## 1. Rows whose only failure is explanation length\n")
    L.append(f"**{only_length:,}** of {n:,} rows fail only the length rule (explanation over 600 characters) and "
             "pass every factual check.\n")
    L.append(table(["Language", "Rows", "Only length", "Share"],
                   [[l, sum(r["lang"] == l for r in rows),
                     sum(1 for r, t in zip(rows, types_of) if r["lang"] == l and t == {"length"}),
                     pct(sum(1 for r, t in zip(rows, types_of) if r["lang"] == l and t == {"length"}),
                         sum(r["lang"] == l for r in rows))] for l in langs]) + "\n")

    L.append("## 2. Rows with at least one factual failure\n")
    L.append(f"**{len(factual_rows):,}** of {n:,} rows ({pct(len(factual_rows), n)}) have at least one failed claim "
             "of a type other than length.\n")
    L.append("By claim type (a row with two types is counted under both):\n")
    L.append(table(["Claim type", "Rows with this failure", "Share of all rows"],
                   [[TYPE_NAME[t], sum(1 for x in types_of if t in x), pct(sum(1 for x in types_of if t in x), n)]
                    for t in nonfactual_types]) + "\n")
    L.append("By language:\n")
    hdr = ["Language", "Rows", "With a factual failure", "Share"] + [TYPE_NAME[t] for t in nonfactual_types]
    body = []
    for l in langs:
        sub = [x for r, x in zip(rows, types_of) if r["lang"] == l]
        k = sum(1 for x in sub if x - {"length"})
        body.append([l, len(sub), k, pct(k, len(sub))] + [sum(1 for x in sub if t in x) for t in nonfactual_types])
    L.append(table(hdr, body) + "\n")
    L.append("Conclusion and medical wording checks run on English rows only (see Limits), so the language rows "
             "are not directly comparable.\n")
    L.append("By run:\n")
    L.append(table(["Run", "Rows", "With a factual failure", "Share", "Only length", "No failure"],
                   [[run, sum(r["run"] == run for r in rows),
                     sum(1 for r, x in zip(rows, types_of) if r["run"] == run and x - {"length"}),
                     pct(sum(1 for r, x in zip(rows, types_of) if r["run"] == run and x - {"length"}),
                         sum(r["run"] == run for r in rows)),
                     sum(1 for r, x in zip(rows, types_of) if r["run"] == run and x == {"length"}),
                     sum(1 for r, x in zip(rows, types_of) if r["run"] == run and not x)]
                    for run, *_ in RUNS]) + "\n")

    L.append("## 3. Individual claims checked and failed\n")
    L.append("A claim is one statement the checker recognised in an explanation. Repeats of the same claim on the "
             "same line count once, as in the checker.\n")
    body = [[TYPE_NAME[t], chk[t], bad[t], pct(bad[t], chk[t])] for t in TYPE_ORDER]
    body.append(["**factual claims (all types except length and missing)**", f"**{fact_chk:,}**", f"**{fact_bad:,}**",
                 f"**{pct(fact_bad, fact_chk)}**"])
    L.append(table(["Claim type", "Checked", "Failed", "Failure rate"], body) + "\n")
    L.append("By language (checked / failed):\n")
    hdr = ["Claim type"] + langs
    body = []
    for t in TYPE_ORDER:
        body.append([TYPE_NAME[t]] + [
            f"{sum(1 for r in rows if r['lang'] == l for c in r['checked'] if c['type'] == t):,} / "
            f"{sum(1 for r in rows if r['lang'] == l for f in r['failed'] if f['type'] == t):,}" for l in langs])
    L.append(table(hdr, body) + "\n")

    L.append("## 4. Examples of factual failures\n")
    L.append("Each example is copied from the certification file. The truth column is read from the rule table "
             "([data/interim/rules_eu_v1.parquet](../data/interim/rules_eu_v1.parquet)) by the script.\n")
    for i, (r, f) in enumerate(pick_examples(rows), 1):
        L.append(f"### Example {i}: {TYPE_NAME[f['type']]} ({r['run']}, row {r['row_id']}, {r['lang']}, task {r['task']})\n")
        L.append(f"- Adaption wrote: \"{f.get('context') or f['claim']}\"")
        if f["type"] == "annex_entry":
            true_ids = [x.strip() for x in f["truth"].split("->", 1)[1].split(",")]
            L.append(f"- Claim: {f['ingredient']} is {f['claim']}, which is rule {f['claimed_rule_id']}. "
                     f"In the rule table, {describe_rule(rules, f['claimed_rule_id'])}.")
            L.append(f"- Truth: {f['ingredient']} is " + " and ".join(true_ids) + " ("
                     + "; ".join(describe_rule(rules, x) for x in true_ids) + ").")
        else:
            gold = [g for g in r["meta"]["gold_full"]["flags"] if g["inci"] == f["ingredient"]]
            if f["type"] == "percentage":
                L.append(f"- Claim: the limit for {f['ingredient']} is {f['claim'].replace(' %', '%')}.")
            else:
                L.append(f"- Claim: {f['ingredient']} is {f['claim'].replace('positive', 'allowed (compliant)')} "
                         f"at the concentration in the prompt ({json.dumps(r['meta'].get('concentrations'))}).")
            for g in gold:
                L.append(f"- Truth: {g['rule_id']} ({describe_rule(rules, g['rule_id']).split(' is ', 1)[1]}) sets "
                         f"\"{g.get('limit_text')}\". Gold verdict {g['verdict']}: {g.get('reason')}.")
        L.append("")

    L.append("## Limits of this check\n")
    L.append("- Only statements the checker's patterns recognise are checked "
             "([certify_adapted.py](../src/pramaan/certify_adapted.py) module docstring). An annex mentioned without "
             "an entry number, a percentage not attributable to an ingredient, or a claim phrased in an unexpected "
             "way is not counted as checked or failed.")
    L.append("- Conclusion and medical wording checks are English only. Annex, percentage and regulation checks run "
             "in every language.")
    L.append("- A claim is attributed to the nearest ingredient named before it on the same line (else after it). A "
             "misattribution can produce a false failure or hide a real one.")
    L.append("- Percentages are compared only with the values in the Cosmetics Regulation annexes, the "
             "concentrations in the prompt and the allergen thresholds. A correct number from another source, or "
             "one stated for a substance that is not in the product, fails.")
    L.append("- Gold verdicts are recomputed from the current rule table, as in certification.\n")
    L.append("Failures found to be checker errors while choosing the examples above (these are the ones we "
             "happened to read, not a sample, so they give no rate):\n")
    for r, f, why in false_found:
        L.append(f"- {r['run']} row {r['row_id']}, {f['ingredient']} at {f['claim'].replace(' %', '%')}. Adaption "
                 f"wrote \"{f.get('context')}\". Not a real error because {why}.")
    L.append("")

    L.append("## Reproduce\n")
    L.append("```\npython scripts/adaption_fact_check.py          # rewrites this file\n"
             "python scripts/adaption_fact_check.py --check  # exit 1 if this file is out of date\n```\n")
    L.append("The script first replays the certification on the raw Adaption output and stops unless every row's "
             "failed claims and decision equal the recorded ones. It then stops unless every recorded failed claim "
             "is among the claims it counted as checked.\n")
    L.append("Inputs (SHA-256):\n")
    L.append(table(["File", "SHA-256"], [[f"data/processed/{k}", f"`{v}`"] for k, v in sorted(inputs.items())]) + "\n")
    return "\n".join(L)


HAND_START, HAND_END = "<!-- hand-check:start -->", "<!-- hand-check:end -->"


def keep_hand_check(text: str) -> str:
    """Carry over the hand-check section (written by scripts/fact_check_sample.py report) from the current file."""
    if not DOC.exists():
        return text
    old = DOC.read_text(encoding="utf-8")
    if HAND_START not in old:
        return text
    block = old[old.index(HAND_START):old.index(HAND_END) + len(HAND_END)]
    return text.replace("## Limits of this check", block + "\n\n## Limits of this check", 1)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    rows, inputs = replay()
    text = keep_hand_check(render(rows, inputs))
    if args.check:
        same = DOC.exists() and DOC.read_text(encoding="utf-8") == text
        print("up to date" if same else f"{DOC} differs from what the script writes now")
        return 0 if same else 1
    DOC.write_text(text, encoding="utf-8")
    print(f"replayed {len(rows)} rows; certification reproduced exactly; wrote {DOC.relative_to(ROOT)} "
          f"sha256 {sha(DOC)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
