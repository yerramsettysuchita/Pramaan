"""Certify a full Adaption run (all rows, all languages). No Adaption calls.

Usage: python scripts/certify_full.py [run.jsonl] [tag] [--previous CERT.jsonl] [--seed-jsonl F] [--seed-meta F]
       defaults: data/processed/full_v2.jsonl, tag v2, seed v2 files
Writes (tag defaults to "v2"):
  e2_<tag>.jsonl  raw Adaption output, English rows only (enhanced prompt/completion as is)
  e3_<tag>.jsonl  certified English rows (keep + repair)
  e4_<tag>.jsonl  certified rows in all languages (keep + repair), with a "lang" field
  full_<tag>_certification.jsonl  every row's decision, reasons and failed claims
Gold answers are recomputed from the current rule table (not taken from the stored seed meta).

Row language: Adaption's target_language_code ("original" = the English source rows), else detected from the enhanced prompt
(Devanagari -> hi, Telugu script -> te, French function words -> fr, otherwise en).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from certify_pilot import load_meta_with_current_gold  # noqa: E402
from pramaan.bench import SEED_JSONL, SEED_META, dumps_line  # noqa: E402
from pramaan.certify_adapted import certify_row  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
EXAMPLES = 2
LANG_COLUMNS = ("target_language_code", "language_code", "lang", "language", "target_language", "locale")
SOURCE_MARKERS = {"original", "source", "none", ""}           # Adaption marks the source rows "original"
_FR = re.compile(r"\b(?:le|la|les|des|du|est|une|pour|dans|avec|produit|ingrédients|cette|sont|peut)\b", re.I)


def detect_lang(row: dict) -> str:
    for col in LANG_COLUMNS:
        v = row.get(col)
        if isinstance(v, str):
            v = v.strip().lower()
            return "en" if v in SOURCE_MARKERS else v[:2]
    text = row.get("enhanced_prompt") or ""
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    if re.search(r"[ఀ-౿]", text):
        return "te"
    if len(_FR.findall(text)) >= 5:
        return "fr"
    return "en"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=str(PROCESSED / "full_v2.jsonl"))
    ap.add_argument("tag", nargs="?", default="v2")
    ap.add_argument("--previous", default=None, help="an earlier certification file to compare with")
    ap.add_argument("--seed-jsonl", default=str(SEED_JSONL))
    ap.add_argument("--seed-meta", default=str(SEED_META))
    ap.add_argument("--lang", default=None, help="force one language for every row (an untranslated run)")
    args = ap.parse_args()
    src, tag = Path(args.src), args.tag
    previous = Path(args.previous) if args.previous else None
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    seed_by_prompt = {json.loads(l)["prompt"]: json.loads(l)["row_id"]
                      for l in Path(args.seed_jsonl).read_text(encoding="utf-8").splitlines()}
    prompt_by_id = {i: p for p, i in seed_by_prompt.items()}
    meta, changed = load_meta_with_current_gold(Path(args.seed_meta))
    print(f"{len(rows)} rows from {src.name}; gold recomputed (differs from stored meta for {changed or 'none'})")

    results, e2, unmatched = [], [], 0
    for r in rows:
        rid = r.get("row_id") if r.get("row_id") in meta else seed_by_prompt.get(r.get("prompt"))
        if rid is None:
            unmatched += 1
            continue
        lang = args.lang or detect_lang(r)
        original = {"row_id": rid, "prompt": prompt_by_id[rid], "completion": r.get("completion")}
        res = certify_row(original, meta[rid], r.get("enhanced_prompt"), r.get("enhanced_completion"), lang)
        results.append(res)
        if lang == "en":
            e2.append({"row_id": rid, "prompt": r.get("enhanced_prompt"), "completion": r.get("enhanced_completion")})

    def write(name, items):
        (PROCESSED / name).write_text("".join(dumps_line(x) for x in items), encoding="utf-8")

    final = [{"row_id": x["row_id"], "lang": x["lang"], "task": x["task"], "decision": x["decision"],
              "prompt": x["final_prompt"], "completion": x["final_completion"]}
             for x in results if x["decision"] != "drop"]
    write(f"e2_{tag}.jsonl", e2)
    write(f"e3_{tag}.jsonl", [x for x in final if x["lang"] == "en"])
    write(f"e4_{tag}.jsonl", final)
    write(f"full_{tag}_certification.jsonl", results)

    langs = sorted(Counter(x["lang"] for x in results), key=lambda l: (l != "en", l))
    print(f"unmatched rows (no seed row found): {unmatched}")
    print(f"\nrows per language: {dict(Counter(x['lang'] for x in results))}")
    print("\nkeep / repair / drop per language and task:")
    for lang in langs:
        sub = [x for x in results if x["lang"] == lang]
        print(f"  {lang}: {dict(Counter(x['decision'] for x in sub))}")
        for t in sorted({x["task"] for x in sub}):
            print(f"      {t}: {dict(Counter(x['decision'] for x in sub if x['task'] == t))}")
    print("\ntop drop reasons:")
    drops = Counter(re.sub(r":.*", "", r) for x in results if x["decision"] == "drop" for r in x["prompt_reasons"])
    for reason, n in drops.most_common(10):
        print(f"  {n:>5}  {reason}")
    rows_by_first = Counter((x["lang"], re.sub(r":.*", "", x["prompt_reasons"][0]))
                            for x in results if x["decision"] == "drop")
    print(f"  dropped rows by (language, first reason): {dict(rows_by_first.most_common(12))}")
    print("\nAdaption's own verdict block per language:")
    for lang in langs:
        print(f"  {lang}: {dict(Counter(x['adaption_verdict'] for x in results if x['lang'] == lang))}")
    claims = [(x["lang"], c) for x in results for c in x["failed_claims"]]
    print(f"\nfailed explanation claims by type: {dict(Counter(c['type'] for _, c in claims))}")
    repair_only_length = sum(1 for x in results if x["decision"] == "repair"
                             and {c["type"] for c in x["failed_claims"]} == {"length"})
    print(f"repairs failing only on length: {repair_only_length}")
    factual = Counter((c["type"], c.get("ingredient") or "-", c["claim"], c["truth"])
                      for _, c in claims if c["type"] in ("annex_entry", "percentage", "conclusion", "regulation"))
    print("\ntop 15 claim errors (count, type, ingredient, claim -> rule-table truth):")
    for (typ, ing, claim, truth), n in factual.most_common(15):
        print(f"  {n:>4}  {typ:<11} {ing[:32]:<32} {claim[:28]:<28} -> {truth[:110]}")

    if previous and previous.exists():
        before = {(x["row_id"], x["lang"]): x["decision"]
                  for x in map(json.loads, previous.read_text(encoding="utf-8").splitlines())}
        moved = Counter((x["lang"], before.get((x["row_id"], x["lang"])), x["decision"]) for x in results
                        if before.get((x["row_id"], x["lang"])) != x["decision"])
        print("\nchanged decisions vs the previous certification (language: before -> after: rows):")
        for (lang, b, a), n in sorted(moved.items(), key=str):
            print(f"  {lang}: {b} -> {a}: {n}")
        rec = Counter(x["lang"] for x in results
                      if before.get((x["row_id"], x["lang"])) == "drop" and x["decision"] != "drop")
        print(f"recovered rows (drop -> keep/repair) per language: {dict(rec)}  total {sum(rec.values())}")
    for lang in langs:
        reps = [x for x in results if x["lang"] == lang and x["decision"] == "repair"
                and any(c["type"] != "length" for c in x["failed_claims"])][:EXAMPLES]
        for x in reps:
            failed = "; ".join(f"{c['type']}: {c['claim']}" for c in x["failed_claims"])
            prompt = x["final_prompt"]
            print(f"\n==== repaired {lang} {x['row_id']} ({x['task']}); failed: {failed[:300]}")
            print(f"[prompt] {prompt[:400]}{' ...' if len(prompt) > 400 else ''}")
            print(f"[completion] {x['final_completion']}")
    print(f"\nWrote e2_{tag}.jsonl ({len(e2)}), e3_{tag}.jsonl ({sum(1 for x in final if x['lang'] == 'en')}), "
          f"e4_{tag}.jsonl ({len(final)}), full_{tag}_certification.jsonl ({len(results)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
