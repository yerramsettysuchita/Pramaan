"""Build the S0 control arm (no Adaption calls, nothing uploaded).

Usage: python scripts/build_s0.py
Same 2,000 source rows as data/processed/e3_train.jsonl; prompt = the original seed prompt;
completion = gold verdict block (recomputed from the current rule table) + English template explanation.
Writes data/processed/s0_train.jsonl (row_id, lang, task, prompt, completion) and s0_train.csv
(row_id, prompt, completion), runs the overlap checks for S0 / E2 / E3 / E4 and prints S0 vs E3.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from certify_pilot import load_meta_with_current_gold  # noqa: E402
from pramaan.bench import (HELDOUT_JSON, POOL_PARQUET, SEED_JSONL, SEED_META, SEED_V3_JSONL,  # noqa: E402
                           SEED_V3_META, TEST_JSONL, dumps_line)
from pramaan.trainsets import build_s0, first_tokens, overlap_checks  # noqa: E402

P = ROOT / "data" / "processed"
EXPECTED_MIX = {"T1": 800, "T2": 500, "T3": 300, "T5": 400}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    seed_rows = jl(SEED_JSONL) + jl(SEED_V3_JSONL)
    seed_prompts = {r["row_id"]: r["prompt"] for r in seed_rows}
    seed_completions = {r["row_id"]: r["completion"] for r in seed_rows}
    meta, changed = {}, []
    for path in (SEED_META, SEED_V3_META):
        m, c = load_meta_with_current_gold(path)
        meta.update(m)
        changed += c
    print(f"gold recomputed from the current rule table; differs from stored seed meta for: {changed or 'none'}")

    e3 = jl(P / "e3_train.jsonl")
    s0 = build_s0(e3, seed_prompts, meta)
    mix = dict(sorted(Counter(r["task"] for r in s0).items()))
    assert len(s0) == 2000 and mix == EXPECTED_MIX, (len(s0), mix)
    assert [r["row_id"] for r in s0] == [r["row_id"] for r in e3]

    (P / "s0_train.jsonl").write_text("".join(dumps_line(r) for r in s0), encoding="utf-8")
    with open(P / "s0_train.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["row_id", "prompt", "completion"])
        for r in s0:
            w.writerow([r["row_id"], r["prompt"], r["completion"]])
    same_as_seed = sum(r["completion"] == seed_completions[r["row_id"]] for r in s0)
    print(f"wrote s0_train.jsonl / .csv: {len(s0)} rows, task mix {mix}")
    print(f"S0 completion identical to the stored seed completion: {same_as_seed}/{len(s0)} "
          f"(differences: {[r['row_id'] for r in s0 if r['completion'] != seed_completions[r['row_id']]]})")

    test = jl(TEST_JSONL)
    pool = pd.read_parquet(POOL_PARQUET, columns=["code", "split"])
    test_pool = set(pool.loc[pool["split"] == "test", "code"])
    held = set(json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))["rule_ids"])
    print("\noverlap with the test set (all must be 0):")
    bad = 0
    for name in ("s0_train", "e2_train", "e3_train", "e4_train"):
        check = overlap_checks(jl(P / f"{name}.jsonl"), meta, seed_prompts, test, test_pool, held)
        bad += sum(check.values())
        print(f"  {name[:2].upper()}: {json.dumps(check)}")
    print(f"  total overlap: {bad}")

    def stats(rows):
        return {"rows": len(rows),
                "task mix": "/".join(str(Counter(r["task"] for r in rows)[t]) for t in EXPECTED_MIX),
                "median prompt chars": f"{statistics.median(len(r['prompt']) for r in rows):g}",
                "median completion chars": f"{statistics.median(len(r['completion']) for r in rows):g}",
                "distinct first-8-token prompts": len({first_tokens(r["prompt"]) for r in rows}),
                "distinct first-8-token completions": len({first_tokens(r["completion"]) for r in rows})}

    a, b = stats(s0), stats(e3)
    differ = sum(r["prompt"] != seed_prompts[r["row_id"]] for r in e3)
    print("\nS0 vs E3:")
    print(f"  {'metric':<36}{'S0':>18}{'E3':>18}")
    for k in a:
        print(f"  {k:<36}{a[k]:>18}{b[k]:>18}")
    print(f"  {'prompts differing from seed prompt':<36}{'0.0 %':>18}{f'{100 * differ / len(e3):.1f} %':>18}")
    print(f"  {'E3 completions == S0 completions':<36}{'':>18}"
          f"{sum(x['completion'] == y['completion'] for x, y in zip(s0, e3)):>18}")
    print("\nNothing uploaded; no Adaption calls.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
