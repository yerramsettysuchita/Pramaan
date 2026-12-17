"""Build 2,000 extra English seed rows (seed v3) from train products not used in seed v2.

Usage: python scripts/build_seed_v3.py
Writes data/processed/seed_train_v3_extra.csv / .jsonl / _meta.jsonl and prints the task mix and
overlap checks against the frozen test set and seed v2. Gold answers use the current rule table.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pramaan.bench import (HELDOUT_JSON, POOL_PARQUET, SEED_JSONL, SEED_META, SEED_V3_CSV, SEED_V3_JSONL,  # noqa: E402
                           SEED_V3_META, TEST_JSONL, build_extra_train_items, write_seed_files)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    pool = pd.read_parquet(POOL_PARQUET)
    heldout = json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))["rule_ids"]
    test = [json.loads(l) for l in TEST_JSONL.read_text(encoding="utf-8").splitlines()]
    v2 = [json.loads(l) for l in SEED_JSONL.read_text(encoding="utf-8").splitlines()]
    v2_meta = [json.loads(l) for l in SEED_META.read_text(encoding="utf-8").splitlines()]
    exclude_prompts = {t["prompt"] for t in test} | {r["prompt"] for r in v2}
    exclude_codes = {m["source_product_code"] for m in v2_meta if m["source_product_code"]}

    items = build_extra_train_items(pool, heldout, exclude_prompts, exclude_codes)
    write_seed_files(items, SEED_V3_CSV, SEED_V3_JSONL, SEED_V3_META)

    test_pool = set(pool.loc[pool["split"] == "test", "code"])
    test_codes = {t["source_product_code"] for t in test if t["source_product_code"]}
    codes = {t["source_product_code"] for t in items if t["source_product_code"]}
    held = set(heldout)
    lens = [len(t["completion"]) for t in items]
    print(f"seed v3 extra: {len(items)} rows  task mix {dict(sorted(Counter(t['task'] for t in items).items()))}")
    print(f"  product types {dict(Counter(t['product_type'] for t in items))}; "
          f"completion length median {statistics.median(lens):g}, max {max(lens)}")
    checks = {
        "prompts_shared_with_test": len({t["prompt"] for t in items} & {t["prompt"] for t in test}),
        "prompts_shared_with_seed_v2": len({t["prompt"] for t in items} & {r["prompt"] for r in v2}),
        "products_in_test_items": len(codes & test_codes),
        "products_in_test_pool": len(codes & test_pool),
        "products_shared_with_seed_v2": len(codes & exclude_codes),
        "heldout_rules_used": len({r for t in items for r in t["rule_ids"]} & held),
        "prompts_unique": len({t["prompt"] for t in items}) == len(items),
    }
    print("overlap checks: " + json.dumps(checks))
    print(f"wrote {SEED_V3_CSV.name}, {SEED_V3_JSONL.name}, {SEED_V3_META.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
