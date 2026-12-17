"""Seed v3 extra: upload, quote option A (no translate, no expand), launch if <= 25 credits, download.

Usage: python scripts/adaption_seed_v3_run.py            (upload/reuse, quote, launch if cheap enough)
       python scripts/adaption_seed_v3_run.py --resume   (no quote, no launch: wait, download, evaluation)
Downloads to data/processed/full_v3_extra.jsonl; evaluation (read-only) to full_v3_extra_eval.json.
Every call goes through pramaan.adaption_guard and is logged to the ledger.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import BRAND, COLUMN_MAPPING, RECIPES_A  # noqa: E402
from adaption_pilot import wait_status  # noqa: E402
from pramaan.adaption_guard import estimate_run, launch_run, logged  # noqa: E402
from pramaan.bench import SEED_V3_CSV  # noqa: E402

DATASET_NAME = "pramaan-seed-v3-extra"
MAX_CREDITS = 25
JOB = {"max_rows": 2000, "idempotency_key": "pramaan-seed-v3-extra-en"}
EXPANSION = {"language_expansion": None}            # no translate, no expand: clears any saved selection
OUT_JSONL = ROOT / "data" / "processed" / "full_v3_extra.jsonl"
OUT_EVAL = ROOT / "data" / "processed" / "full_v3_extra_eval.json"


def csv_rows(path: Path) -> int:
    with open(path, encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def find_or_upload(client, name: str, path: Path, n_rows: int, **upload_kwargs) -> str:
    for d in logged("datasets.list", lambda **a: list(client.datasets.list(**a)), q=name, limit=100):
        if d.name == name and d.row_count == n_rows:
            print(f"Reusing uploaded dataset {name} ({d.dataset_id})")
            return d.dataset_id
    res = logged("datasets.upload_file", client.datasets.upload_file, path=str(path), name=name, **upload_kwargs)
    ds = getattr(res, "dataset_id", None) or getattr(res, "id", None)
    print(f"Uploaded {path.name} as {name} ({ds})")
    return ds


def wait_ready(client, dataset_id: str, timeout_s: int = 1800) -> object:
    start = time.time()
    while True:
        d = logged("datasets.get", client.datasets.get, dataset_id=dataset_id)
        if d.row_count is not None:
            print(f"Dataset ready: row_count={d.row_count}, status={d.status}")
            return d
        if d.status == "failed" or time.time() - start > timeout_s:
            raise RuntimeError(f"dataset not ready: status={d.status}")
        time.sleep(10)


def finish(client, ds: str) -> int:
    st = wait_status(client, ds, done={"succeeded"}, timeout_s=4 * 3600, every_s=60)
    print(f"Final status: {st.status}")
    resp = logged("datasets.download", client.datasets.download, dataset_id=ds, file_format="jsonl")
    data = resp.read() if hasattr(resp, "read") else resp.content
    OUT_JSONL.write_bytes(data)
    rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    print(f"Downloaded {len(rows)} rows to {OUT_JSONL.relative_to(ROOT)}")
    print(f"Columns: {list(dict.fromkeys(k for r in rows for k in r))}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "adaption_eval.py"), ds, str(OUT_EVAL)], check=True)
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    from adaption import Adaption
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    ds = find_or_upload(client, DATASET_NAME, SEED_V3_CSV, csv_rows(SEED_V3_CSV))
    wait_ready(client, ds)
    if "--resume" in sys.argv:
        return finish(client, ds)

    request = {"column_mapping": COLUMN_MAPPING, "brand_controls": BRAND,
               "recipe_specification": {"recipes": RECIPES_A}, "job_specification": JOB}
    quote = estimate_run(client, ds, **request, **EXPANSION, estimate=True)
    print(f"\nQUOTE option A, {JOB['max_rows']} rows, no translate/expand: {quote.estimated_credits_consumed:g} credits, "
          f"{quote.estimated_minutes:g} min (estimate={quote.estimate})")
    if quote.estimated_credits_consumed > MAX_CREDITS:
        print(f"Quote is above {MAX_CREDITS} credits: NOT launching. Stopping.")
        return 0
    print(f"Quote <= {MAX_CREDITS} credits: launching ({JOB}, {EXPANSION})")
    run = launch_run(client, ds, quote=quote, max_credits=MAX_CREDITS, **request, **EXPANSION)
    print(f"Launched: run_id={run.run_id} dataset_id={run.dataset_id} estimate={run.estimate} "
          f"est. credits={run.estimated_credits_consumed:g} est. minutes={run.estimated_minutes:g}")
    return finish(client, ds)


if __name__ == "__main__":
    raise SystemExit(main())
