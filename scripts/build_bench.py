"""Build the product pool, held-out rules, frozen test split and seed training set.

Usage: python scripts/build_bench.py
Writes data/processed/: pool_v1.parquet, heldout_rules_v1.json, test_v1.jsonl, test_v1.sha256,
seed_train_v1.jsonl, seed_train_v1.csv, seed_train_v1_meta.jsonl.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import statistics

from pramaan.bench import TEST_JSONL, build_all, counts, heldout_report, overlap_report, write_all  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    built = build_all()
    out = write_all(built)
    pool, test, train = built["pool"], built["test"], built["train"]

    print(f"Pool: {len(pool)} products (>= 5 ingredients, >= 70 % resolvable, unique lists); "
          f"{int(pool['product_type'].notna().sum())} with a clear product type")
    print(f"  split: {dict(Counter(pool['split']))}   langs (top 5): {dict(Counter(pool['lang']).most_common(5))}")
    rep = heldout_report(pool, built["heldout"])
    print(f"Held-out rules: {rep['n_heldout']} of {rep['n_eligible']} eligible (seed 2026, drawn only from rules in "
          f"<= {rep['p80_count']:g} products = 80th percentile)")
    print(f"  products containing a held-out rule: {rep['product_share']:.1%} of the pool (cap 35 %)")
    print("  15 most frequent rules in the pool:")
    for rid, n, side in rep["top"]:
        print(f"    {rid:<14} {n:>5} products  {side}")

    print(f"\nTEST  {TEST_JSONL.name}: {len(test)} items  {counts(test)}")
    held = sum(1 for it in test if it["heldout_rule_ids"])
    print(f"  items involving a held-out rule: {held} ({held / len(test):.1%})  "
          f"per task: {dict(sorted(Counter(it['task'] for it in test if it['heldout_rule_ids']).items()))}")
    print(f"  SHA-256: {out['sha256']}")

    print(f"\nSEED TRAIN: {len(train)} rows  {counts(train)}")
    print(f"  product types: {dict(Counter(t['product_type'] for t in train))}")
    lens = [len(t["completion"]) for t in train]
    print(f"  completion length (chars): median {statistics.median(lens):g}, max {max(lens)}")

    print("\nOverlap checks:")
    for k, v in overlap_report(built).items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
