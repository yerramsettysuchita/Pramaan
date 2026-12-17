"""Certify the Adaption pilot output (E2) into verified rows (E3). No Adaption calls.

Usage: python scripts/certify_pilot.py [data/processed/pilot_a50.jsonl]
Writes data/processed/pilot_a50_e2.jsonl (enhanced prompt/completion as is),
pilot_a50_e3.jsonl (kept + repaired rows) and pilot_a50_certification.jsonl (every row's decision).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.bench import SEED_JSONL, SEED_META, compact, dumps_line  # noqa: E402
from pramaan.certify_adapted import certify_row  # noqa: E402
from pramaan.verifier import analyse  # noqa: E402


def load_meta_with_current_gold(meta_path: Path = SEED_META) -> tuple[dict, list[str]]:
    """Seed meta with gold recomputed from the current rule table; also the row_ids whose gold changed."""
    meta, changed = {}, []
    for m in (json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines()):
        full = analyse(m["inci_text"], m["product_type"], m["product_context"], m["concentrations"])
        if compact(full) != m["gold"]:
            changed.append(m["row_id"])
        meta[m["row_id"]] = {**m, "gold": compact(full), "gold_full": full}
    return meta, changed

PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else PROCESSED / "pilot_a50.jsonl"
    stem = src.stem
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    seed = {json.loads(l)["prompt"]: json.loads(l)["row_id"] for l in SEED_JSONL.read_text(encoding="utf-8").splitlines()}
    meta, changed = load_meta_with_current_gold()
    print(f"gold recomputed from the current rule table; differs from the stored seed meta for: {changed or 'none'}")

    results, e2 = [], []
    for r in rows:
        rid = seed[r["prompt"]]
        res = certify_row({"row_id": rid, "prompt": r["prompt"], "completion": r["completion"]}, meta[rid],
                          r["enhanced_prompt"], r["enhanced_completion"])
        results.append(res)
        e2.append({"row_id": rid, "prompt": r["enhanced_prompt"], "completion": r["enhanced_completion"]})

    (PROCESSED / f"{stem}_e2.jsonl").write_text("".join(dumps_line(x) for x in e2), encoding="utf-8")
    e3 = [{"row_id": x["row_id"], "prompt": x["final_prompt"], "completion": x["final_completion"],
           "decision": x["decision"]} for x in results if x["decision"] != "drop"]
    (PROCESSED / f"{stem}_e3.jsonl").write_text("".join(dumps_line(x) for x in e3), encoding="utf-8")
    (PROCESSED / f"{stem}_certification.jsonl").write_text("".join(dumps_line(x) for x in results),
                                                           encoding="utf-8")

    print(f"{len(results)} rows from {src.name}")
    print(f"decisions: {dict(Counter(x['decision'] for x in results))}")
    print(f"by task: { {t: dict(Counter(x['decision'] for x in results if x['task'] == t)) for t in sorted({x['task'] for x in results})} }")
    print(f"Adaption's own verdict block: {dict(Counter(x['adaption_verdict'] for x in results))}")
    drop_reasons = Counter(reason.split(":")[0] for x in results if x["decision"] == "drop" for reason in x["prompt_reasons"])
    print(f"drop reasons (count of reasons): {dict(drop_reasons)}")
    for x in results:
        if x["decision"] == "drop":
            print(f"  {x['row_id']} ({x['task']}): {'; '.join(x['prompt_reasons'][:4])}"
                  + (" ..." if len(x["prompt_reasons"]) > 4 else ""))

    claims = [(x["row_id"], c) for x in results for c in x["failed_claims"]]
    print(f"\nFAILED EXPLANATION CLAIMS ({len(claims)}; by type {dict(Counter(c['type'] for _, c in claims))})")
    print(f"{'row':<11} {'type':<11} {'ingredient':<34} {'claim':<22} rule-table truth")
    for rid, c in claims:
        print(f"{rid:<11} {c['type']:<11} {str(c.get('ingredient') or '-')[:34]:<34} {c['claim'][:22]:<22} {c['truth']}")

    shown = [x for x in results if x["decision"] == "keep"][:1] + [x for x in results if x["decision"] == "repair"][:2]
    shown = (shown + [x for x in results if x["decision"] != "drop" and x not in shown])[:3]
    by_id = {x["row_id"]: x for x in e2}
    for x in shown:
        print(f"\n==================== E3 {x['row_id']} ({x['task']}, {x['decision']})")
        print(f"[prompt]\n{x['final_prompt']}\n[completion]\n{x['final_completion']}")
        print(f"-------------------- raw E2 {x['row_id']}")
        print(f"[prompt]\n{by_id[x['row_id']]['prompt']}\n[completion]\n{by_id[x['row_id']]['completion']}")
    print(f"\nWrote {stem}_e2.jsonl ({len(e2)}), {stem}_e3.jsonl ({len(e3)}), {stem}_certification.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
