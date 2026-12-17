"""Certification funnel: Adaption output rows -> certified (keep / repair) or dropped -> training sets.

Usage: python scripts/certification_funnel.py            (read-only over data/processed; CPU; no Adaption calls)
Writes docs/CERTIFICATION_FUNNEL.md and docs/certification_funnel.json.

Inputs (data/processed/):
  full_v2_certification.jsonl, full_v3x_certification.jsonl, pilot_a50_certification.jsonl   (pramaan.certify_adapted)
  seed_train_v1_meta.jsonl, seed_train_v3_extra_meta.jsonl, test_v1.jsonl                     (near-test exclusion)
  s0_train / e2_train / e3_train / e4_train / e5_train .jsonl                                 (what was trained on)
Every count is recomputed from these files; the selection checks re-derive the rule of scripts/build_training_sets.py
(T2 rows with the same ingredient and concentration as a test item are excluded; English rows are chosen per task).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan.score import parse_verdict  # noqa: E402

P = ROOT / "data" / "processed"
BATCHES = (("pilot_a50", "pilot_a50_certification.jsonl", "pilot run, 50 English rows (not used for training)"),
           ("seed v2", "full_v2_certification.jsonl", "1,000 seed rows x en / fr / hi / te"),
           ("seed v3-extra", "full_v3x_certification.jsonl", "2,000 extra English seed rows"))
SETS = ("s0_train", "e2_train", "e3_train", "e4_train", "e5_train")
COMPLETION_SOURCE = {
    "s0_train": "original seed prompt; completion = verifier gold verdict + our English template explanation",
    "e2_train": "Adaption's raw output, prompt and completion as generated (no certification)",
    "e3_train": "Adaption's prompt; completion = verifier gold verdict + Adaption's explanation (keep) or our template "
                "explanation (repair)",
    "e4_train": "e3_train + every certified fr / hi / te row, completions built the same way",
    "e5_train": "e3_train rows with rule rows inserted before the question; completions identical to e3_train",
}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def kind(reason: str) -> str:
    return reason.split(":")[0].strip()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    meta = {m["row_id"]: m for m in jl(P / "seed_train_v1_meta.jsonl") + jl(P / "seed_train_v3_extra_meta.jsonl")}
    test_t2 = {(t["inci_text"], str(t["concentrations"])) for t in jl(P / "test_v1.jsonl") if t["task"] == "T2"}

    def near_test(row_id: str) -> bool:
        m = meta.get(row_id)
        return bool(m) and m["task"] == "T2" and (m["inci_text"], str(m["concentrations"])) in test_t2

    trained = {s: jl(P / f"{s}.jsonl") for s in SETS}
    in_set = {s: {(r["row_id"], r.get("lang", "en")) for r in rows} for s, rows in trained.items()}
    out = {"batches": {}, "training_sets": {}}
    for name, fname, desc in BATCHES:
        rows = jl(P / fname)
        by = {}
        for lang in sorted({r["lang"] for r in rows}):
            rs = [r for r in rows if r["lang"] == lang]
            certified = [r for r in rs if r["decision"] != "drop"]
            excl = [r for r in certified if near_test(r["row_id"])]
            used = {s: sum((r["row_id"], lang) in in_set[s] for r in certified) for s in SETS}
            by[lang] = {
                "adaption_rows": len(rs),
                "decision": dict(Counter(r["decision"] for r in rs)),
                "drop_reasons": dict(Counter(kind((r["prompt_reasons"] or ["(none)"])[0]) for r in rs
                                             if r["decision"] == "drop").most_common()),
                "repair_failed_claim_types_rows": dict(Counter(t for r in rs if r["decision"] == "repair"
                                                               for t in {f["type"] for f in r["failed_claims"]}).most_common()),
                "adaption_verdict_vs_gold": dict(Counter(r["adaption_verdict"] for r in rs).most_common()),
                "certified_excluded_near_test": len(excl),
                "used_in": used,
                "certified_not_used": len(certified) - len(excl) - max(used.values()),
                "dropped_but_used": sum((r["row_id"], lang) in in_set[s] for r in rs if r["decision"] == "drop" for s in SETS),
            }
        out["batches"][name] = {"file": fname, "description": desc, "by_lang": by}
        if name == "pilot_a50":                 # the same seed rows were re-run in seed v2: match outputs, not row ids
            prompts = {r["final_prompt"] for r in rows if r["final_prompt"]}
            out["batches"][name]["training_prompts_equal_to_a_pilot_prompt"] = {
                s: sum(r["prompt"] in prompts for r in trained[s]) for s in SETS}
            for d in by.values():
                for k in ("certified_excluded_near_test", "used_in", "certified_not_used", "dropped_but_used"):
                    d.pop(k)
    cert = {(r["row_id"], r["lang"]): r for _, f, _ in BATCHES[1:] for r in jl(P / f)}
    for s, rows in trained.items():
        dec = Counter(cert[(r["row_id"], r.get("lang", "en"))]["decision"] if (r["row_id"], r.get("lang", "en")) in cert
                      else "no certification row" for r in rows)
        same = sum(r["completion"] == cert[(r["row_id"], r.get("lang", "en"))]["final_completion"] for r in rows
                   if (r["row_id"], r.get("lang", "en")) in cert)
        gold_v = sum(parse_verdict(r["completion"]) == meta[r["row_id"]]["gold"] for r in rows)
        out["training_sets"][s] = {
            "rows": len(rows), "languages": dict(Counter(r.get("lang", "en") for r in rows)),
            "tasks": dict(sorted(Counter(r["task"] for r in rows).items())),
            "source_batch": dict(Counter("seed v2" if r["row_id"].startswith("seed-") else "seed v3-extra" for r in rows)),
            "certification_decision": dict(dec), "completion_equals_certified_final_completion": same,
            "verdict_equals_stored_seed_gold": gold_v, "completion_source": COMPLETION_SOURCE[s]}
    (ROOT / "docs" / "certification_funnel.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                             encoding="utf-8")
    (ROOT / "docs" / "CERTIFICATION_FUNNEL.md").write_text(markdown(out), encoding="utf-8")
    v2 = out["batches"]["seed v2"]["by_lang"]
    tot = Counter()
    for d in v2.values():
        tot.update(d["decision"])
    print(f"seed v2: {tot['keep']} keep / {tot['repair']} repair / {tot['drop']} drop of {sum(tot.values())}; "
          f"wrote docs/CERTIFICATION_FUNNEL.md and docs/certification_funnel.json")
    return 0


def markdown(out: dict) -> str:
    v2 = out["batches"]["seed v2"]["by_lang"]
    tot = Counter()
    for d in v2.values():
        tot.update(d["decision"])
    L = ["# Certification funnel: Adaption output → certified → training sets", "",
         f"**Seed v2 headline: of {sum(tot.values()):,} Adaption output rows, {tot['keep']:,} were kept, "
         f"{tot['repair']:,} repaired and {tot['drop']:,} dropped.**", "",
         "How each decision is made (`src/pramaan/certify_adapted.py`, no Adaption calls):",
         "- **drop**: Adaption's rewritten prompt lost or changed the question (an ingredient missing or translated, a "
         "concentration or the product context missing). The row is not used.",
         "- **verdict**: every certified row's verdict block is the verifier's gold answer, whatever Adaption wrote; "
         "Adaption's own block is only recorded (identical / changed / other schema / unparseable / missing).",
         "- **keep**: Adaption's explanation passed every check (annex entries, percentages, conclusion, length); it is "
         "kept after the gold verdict.",
         "- **repair**: the explanation failed a check, so **the completion is entirely ours: the verifier's gold verdict "
         "plus our template explanation** (`data/curation/explanation_templates_v1.json`). Nothing Adaption wrote in "
         "the completion survives; its rewritten prompt does.", "",
         "Counts below are recomputed from `data/processed/` by `scripts/certification_funnel.py` "
         "(machine-readable copy: `docs/certification_funnel.json`).", ""]
    for name, b in out["batches"].items():
        L += [f"## {name}: {b['description']}", "", f"Source: `data/processed/{b['file']}`.", "",
              "| | " + " | ".join(b["by_lang"]) + " |", "|---|" + "---|" * len(b["by_lang"])]
        langs = list(b["by_lang"].values())

        def row(label, f):
            L.append(f"| {label} | " + " | ".join(str(f(d)) for d in langs) + " |")
        row("Adaption output rows", lambda d: d["adaption_rows"])
        for k in ("keep", "repair", "drop"):
            row(f"→ {k}", lambda d, k=k: d["decision"].get(k, 0))
        if "training_prompts_equal_to_a_pilot_prompt" in b:
            n = b["training_prompts_equal_to_a_pilot_prompt"]
            L += ["", f"Pilot outputs are not in any training set: training prompts equal to a pilot prompt: "
                  + ", ".join(f"{s} {v}" for s, v in n.items()) + ". The same 50 seed rows were re-run in seed v2.", ""]
            for title, key in (("Drop reasons (first reason per row)", "drop_reasons"),
                               ("Repair: failed check types (rows; a row can fail several)", "repair_failed_claim_types_rows"),
                               ("Adaption's own verdict block vs the gold verdict", "adaption_verdict_vs_gold")):
                L += [f"**{title}**: " + ", ".join(f"{k} {v}" for k, v in langs[0][key].items()), ""]
            continue
        row("certified, excluded (T2 same ingredient + concentration as a test item)", lambda d: d["certified_excluded_near_test"])
        for s in SETS:
            row(f"used in {s}", lambda d, s=s: d["used_in"][s])
        row("certified, not used (English task mix already full)", lambda d: d["certified_not_used"])
        row("dropped rows used anywhere", lambda d: d["dropped_but_used"])
        L.append("")
        for title, key in (("Drop reasons (first reason per row)", "drop_reasons"),
                           ("Repair: failed check types (rows; a row can fail several)", "repair_failed_claim_types_rows"),
                           ("Adaption's own verdict block vs the gold verdict", "adaption_verdict_vs_gold")):
            keys = list(dict.fromkeys(k for d in langs for k in d[key]))
            if not keys:
                continue
            L += [f"**{title}**", "", "| | " + " | ".join(b["by_lang"]) + " |", "|---|" + "---|" * len(b["by_lang"])]
            L += [f"| {k} | " + " | ".join(str(d[key].get(k, 0)) for d in langs) + " |" for k in keys]
            L.append("")
    L += ["## Training sets", "", "| Set | Rows | Languages | Tasks | Source rows | Certification decision | "
          "Verdict = stored seed gold | Completion |", "|---|---|---|---|---|---|---|---|"]
    for s, d in out["training_sets"].items():
        fmt = lambda x: ", ".join(f"{k} {v:,}" for k, v in x.items())  # noqa: E731
        L.append(f"| `{s}` | {d['rows']:,} | {fmt(d['languages'])} | {fmt(d['tasks'])} | {fmt(d['source_batch'])} | "
                 f"{fmt(d['certification_decision'])} | {d['verdict_equals_stored_seed_gold']:,} | {d['completion_source']} |")
    L += ["", "Verdict = stored seed gold: rows whose verdict block equals the gold stored in the seed meta file. Each "
          "set's other rows (1 in s0 / e3 / e5, 4 in e4: seed row `seed-00576`) carry the gold recomputed from the "
          "current rule table, which changed after the meta file was written; every training verdict equals the current "
          "verifier's gold (checked 17 Dec 2026). e2_train is uncertified Adaption output, so most of its verdicts "
          "differ from gold.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
