"""Build the E2 / E3 / E4 training sets with exactly matched English source rows.

Usage: python scripts/build_training_sets.py
Inputs (data/processed/): full_v2_certification.jsonl, e2_v2.jsonl, full_v3x_certification.jsonl, e2_v3x.jsonl,
seed meta files of seed v2 and seed v3 extra, and the frozen test set.

- Rows whose T2 question has the same ingredient and concentration as a test item are excluded.
- Choose 2,000 English source rows that are kept or repaired in E3 (seed v2 rows first, then seed v3
  extra), aiming at the seed task mix (T1 800, T2 500, T3 300, T5 400; a shortfall in one task is
  filled from the remaining rows, seed 2026).
- E2 = Adaption's raw output (enhanced prompt + completion) of exactly those 2,000 rows.
- E3 = the certified versions of the same 2,000 rows.
- E4 = E3 + every certified (kept or repaired) fr / hi / te row.
Writes e2_train / e3_train / e4_train as .csv (row_id, prompt, completion) and .jsonl (with lang, task).
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pramaan.bench import (HELDOUT_JSON, POOL_PARQUET, SEED, SEED_JSONL, SEED_META, SEED_V3_JSONL,  # noqa: E402
                           SEED_V3_META, TEST_JSONL, dumps_line)
from pramaan.trainsets import overlap_checks  # noqa: E402

P = ROOT / "data" / "processed"
TARGET = {"T1": 800, "T2": 500, "T3": 300, "T5": 400}
N = sum(TARGET.values())


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write(name: str, rows: list[dict]) -> None:
    (P / f"{name}.jsonl").write_text("".join(dumps_line(r) for r in rows), encoding="utf-8")
    with open(P / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["row_id", "prompt", "completion"])
        for r in rows:
            w.writerow([f"{r['row_id']}-{r['lang']}" if r["lang"] != "en" else r["row_id"], r["prompt"], r["completion"]])


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    cert = jl(P / "full_v2_certification.jsonl") + jl(P / "full_v3x_certification.jsonl")
    raw_en = {r["row_id"]: r for r in jl(P / "e2_v2.jsonl") + jl(P / "e2_v3x.jsonl")}
    meta = {m["row_id"]: m for m in jl(SEED_META) + jl(SEED_V3_META)}

    test_t2 = {(t["inci_text"], str(t["concentrations"])) for t in jl(TEST_JSONL) if t["task"] == "T2"}

    def near_test(row_id: str) -> bool:
        """A T2 row asking about the same ingredient at the same concentration as a test item."""
        m = meta[row_id]
        return m["task"] == "T2" and (m["inci_text"], str(m["concentrations"])) in test_t2

    excluded = sorted({x["row_id"] for x in cert if near_test(x["row_id"])})
    print(f"excluded as near-duplicates of test T2 items (same ingredient and concentration): {excluded}")
    ok_en = [x for x in cert if x["lang"] == "en" and x["decision"] != "drop" and x["row_id"] not in excluded]
    rng = random.Random(SEED + 30)
    chosen = []
    for task, n in TARGET.items():
        v2 = [x for x in ok_en if x["task"] == task and x["row_id"].startswith("seed-")]
        v3 = [x for x in ok_en if x["task"] == task and x["row_id"].startswith("seedx-")]
        rng.shuffle(v3)
        chosen += (v2 + v3)[:n]
    if len(chosen) < N:
        ids = {x["row_id"] for x in chosen}
        rest = [x for x in ok_en if x["row_id"] not in ids]
        rng.shuffle(rest)
        chosen += rest[:N - len(chosen)]
    chosen.sort(key=lambda x: x["row_id"])

    e3 = [{"row_id": x["row_id"], "lang": "en", "task": x["task"], "decision": x["decision"],
           "prompt": x["final_prompt"], "completion": x["final_completion"]} for x in chosen]
    e2 = [{"row_id": x["row_id"], "lang": "en", "task": x["task"], "prompt": raw_en[x["row_id"]]["prompt"],
           "completion": raw_en[x["row_id"]]["completion"]} for x in chosen]
    translated = [{"row_id": x["row_id"], "lang": x["lang"], "task": x["task"], "decision": x["decision"],
                   "prompt": x["final_prompt"], "completion": x["final_completion"]}
                  for x in cert if x["lang"] != "en" and x["decision"] != "drop" and x["row_id"] not in excluded]
    e4 = e3 + translated
    for name, rows in (("e2_train", e2), ("e3_train", e3), ("e4_train", e4)):
        write(name, rows)

    def mix(rows):
        return dict(sorted(Counter(r["task"] for r in rows).items()))

    print(f"E2 train: {len(e2)} rows  task mix {mix(e2)}")
    print(f"E3 train: {len(e3)} rows  task mix {mix(e3)}  decisions {dict(Counter(r['decision'] for r in e3))}")
    print(f"   source: seed v2 {sum(r['row_id'].startswith('seed-') for r in e3)}, "
          f"seed v3 extra {sum(r['row_id'].startswith('seedx-') for r in e3)}")
    print(f"E4 train: {len(e4)} rows  task mix {mix(e4)}  languages {dict(Counter(r['lang'] for r in e4))}")
    assert [r["row_id"] for r in e2] == [r["row_id"] for r in e3], "E2 and E3 must have the same source rows"

    test = jl(TEST_JSONL)
    pool = pd.read_parquet(POOL_PARQUET, columns=["code", "split"])
    test_pool = set(pool.loc[pool["split"] == "test", "code"])
    held = set(json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))["rule_ids"])
    seed_prompts = {r["row_id"]: r["prompt"] for r in jl(SEED_JSONL) + jl(SEED_V3_JSONL)}
    print("\noverlap with the test set (all must be 0):")
    bad = 0
    for name, rows in (("E2", e2), ("E3", e3), ("E4", e4)):
        check = overlap_checks(rows, meta, seed_prompts, test, test_pool, held)
        bad += sum(check.values())
        print(f"  {name}: {json.dumps(check)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
