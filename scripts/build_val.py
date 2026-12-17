"""Build val_v1: 200 validation items disjoint from test_v1, the test pool, every training set and held-out rules.

Usage: python scripts/build_val.py
Writes data/processed/val_v1.jsonl (test_v1 schema) and val_v1.sha256, runs trainsets.overlap_checks
(against the test set) and trainsets.train_overlap_checks (against seed v2, seed v3, S0, E2, E3, E4), and
confirms test_v1 is still the frozen file. Exits 1 if any overlap is not 0.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pramaan.bench import (HELDOUT_JSON, POOL_PARQUET, SEED_JSONL, SEED_META, SEED_V3_JSONL, SEED_V3_META,  # noqa: E402
                           TEST_JSONL, TEST_SHA, VAL_JSONL, VAL_SHA, build_val_items, serialize_jsonl,
                           sha256_bytes)
from pramaan.trainsets import overlap_checks, train_overlap_checks  # noqa: E402

P = ROOT / "data" / "processed"
TRAIN_SETS = ["s0_train", "e2_train", "e3_train", "e4_train"]


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    frozen = TEST_SHA.read_text(encoding="utf-8").split()[0]
    actual = sha256_bytes(TEST_JSONL.read_bytes())
    assert actual == frozen, f"test_v1 changed: {actual} != {frozen}"
    print(f"test_v1 frozen: sha256 {actual}")

    pool = pd.read_parquet(POOL_PARQUET)
    heldout = json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))["rule_ids"]
    test = jl(TEST_JSONL)
    seed_meta = jl(SEED_META) + jl(SEED_V3_META)
    train_rows = [r for name in TRAIN_SETS for r in jl(P / f"{name}.jsonl")]
    train_prompts = ({r["prompt"] for r in jl(SEED_JSONL) + jl(SEED_V3_JSONL)} | {r["prompt"] for r in train_rows})
    train_codes = {m["source_product_code"] for m in seed_meta if m["source_product_code"]}
    train_t2_pairs = {(k, float(v)) for m in seed_meta if m["task"] == "T2" for k, v in m["concentrations"].items()}
    test_t2_pairs = {(k, float(v)) for t in test if t["task"] == "T2" for k, v in t["concentrations"].items()}
    test_codes = {t["source_product_code"] for t in test if t["source_product_code"]}

    items = build_val_items(pool, heldout, exclude_prompts=train_prompts | {t["prompt"] for t in test},
                            exclude_codes=train_codes | test_codes, exclude_t2=train_t2_pairs | test_t2_pairs)
    data = serialize_jsonl(items)
    VAL_JSONL.write_bytes(data)
    sha = sha256_bytes(data)
    VAL_SHA.write_text(f"{sha}  {VAL_JSONL.name}\n", encoding="utf-8")
    mix = dict(sorted(Counter(i["task"] for i in items).items()))
    print(f"val_v1: {len(items)} items, task mix {mix}, product types "
          f"{dict(Counter(i['product_type'] for i in items))}, sha256 {sha}")
    print(f"  T2 verdicts {dict(Counter(f['verdict'] for i in items if i['task'] == 'T2' for f in i['gold']['flags']))}")
    print(f"  T5 invented names {sum(len(i.get('invented_names', [])) for i in items)}, "
          f"items with no flag {sum(not i['gold']['flags'] for i in items)}")

    rows = [{"row_id": i["id"], "prompt": i["prompt"]} for i in items]
    meta = {i["id"]: i for i in items}
    test_pool = set(pool.loc[pool["split"] == "test", "code"])
    checks = overlap_checks(rows, meta, {i["id"]: i["prompt"] for i in items}, test, test_pool, set(heldout))
    train_t2 = {f"{m['inci_text']}|{m['concentrations']}" for m in seed_meta if m["task"] == "T2"}
    checks |= train_overlap_checks(rows, meta, train_prompts, train_codes, train_t2)
    checks["prompts_unique"] = len(items) - len({i["prompt"] for i in items})
    print("overlap checks (all must be 0): " + json.dumps(checks))
    assert TEST_SHA.read_text(encoding="utf-8").split()[0] == sha256_bytes(TEST_JSONL.read_bytes())
    return 1 if any(checks.values()) or mix != {"T1": 80, "T2": 50, "T3": 30, "T5": 40} else 0


if __name__ == "__main__":
    raise SystemExit(main())
