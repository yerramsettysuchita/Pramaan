"""Sample 40 uncertified Adaption rows for manual labelling: docs/spot_check_40.csv.

Status at release (17 Dec 2026): prepared but not labelled. The three label columns are empty and no result uses the sheet.

Usage: python scripts/sample_spot_check.py           (read-only over data/processed; CPU; fixed seed)

"Uncertified" = Adaption's output was not accepted as written: certification decision "repair" (its explanation
failed a check, so the training completion was replaced by ours) or "drop" (its rewritten prompt lost the question).
Pool: seed v2 (en / fr / hi / te) and seed v3-extra (en) certification rows with those decisions. Stratified by task:
10 rows each of T1, T2, T3, T5, drawn with random.Random(2026) from the pool sorted by (row_id, lang).

Columns:
  n, row_id, lang, task, source, decision, reasons
  adaption_verdict          status of Adaption's own verdict block vs the gold verdict (identical / changed /
                            other_schema / unparseable / missing), from the certification file
  product_type, product_context, inci_text, concentrations      the item facts (seed meta)
  gold_verdict              the verifier's compact gold answer (seed meta)
  adaption_prompt, adaption_completion                          Adaption's raw output (full_v2 / full_v3_extra)
  certified_completion      what training used (empty for drop)
  label_adaption_answer, label_certifier_right, label_notes     empty, for you to fill
Written as UTF-8 with a byte-order mark so Excel shows Hindi and Telugu correctly.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "spot_check_40.csv"
SEED = 2026
PER_TASK = 10
TASKS = ("T1", "T2", "T3", "T5")
COLUMNS = ("n", "row_id", "lang", "task", "source", "decision", "reasons", "adaption_verdict", "product_type",
           "product_context", "inci_text", "concentrations", "gold_verdict", "adaption_prompt", "adaption_completion",
           "certified_completion", "label_adaption_answer", "label_certifier_right", "label_notes")


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def raw_lang(r: dict) -> str:
    code = r.get("target_language_code")
    return "en" if code in (None, "", "original") else code


def build() -> list[dict]:
    meta = {m["row_id"]: m for m in jl(P / "seed_train_v1_meta.jsonl") + jl(P / "seed_train_v3_extra_meta.jsonl")}
    raw = {(r["row_id"], raw_lang(r)): r for r in jl(P / "full_v2.jsonl") + jl(P / "full_v3_extra.jsonl")}
    pool = [{**r, "source": src} for src, f in (("seed v2", "full_v2_certification.jsonl"),
                                                 ("seed v3-extra", "full_v3x_certification.jsonl"))
            for r in jl(P / f) if r["decision"] in ("repair", "drop")]
    pool.sort(key=lambda r: (r["row_id"], r["lang"]))
    rng = random.Random(SEED)
    picked = []
    for t in TASKS:
        picked += rng.sample([r for r in pool if r["task"] == t], PER_TASK)
    out = []
    for i, r in enumerate(picked, 1):
        m, a = meta[r["row_id"]], raw[(r["row_id"], r["lang"])]
        out.append({"n": i, "row_id": r["row_id"], "lang": r["lang"], "task": r["task"], "source": r["source"],
                    "decision": r["decision"], "reasons": " | ".join(r["reasons"]),
                    "adaption_verdict": r["adaption_verdict"], "product_type": m["product_type"],
                    "product_context": m["product_context"] or "", "inci_text": m["inci_text"],
                    "concentrations": json.dumps(m["concentrations"], ensure_ascii=False) if m["concentrations"] else "",
                    "gold_verdict": json.dumps(m["gold"], ensure_ascii=False),
                    "adaption_prompt": a.get("enhanced_prompt") or "", "adaption_completion": a.get("enhanced_completion") or "",
                    "certified_completion": r["final_completion"] or "",
                    "label_adaption_answer": "", "label_certifier_right": "", "label_notes": ""})
    return out


def main() -> int:
    rows = build()
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows; tasks {dict(Counter(r['task'] for r in rows))}; "
          f"decisions {dict(Counter(r['decision'] for r in rows))}; langs {dict(Counter(r['lang'] for r in rows))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
