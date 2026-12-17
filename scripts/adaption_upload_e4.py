"""Upload data/processed/e4_train.csv as a raw dataset "pramaan-e4-train" (free; no adapt call).

The same route as E3/S0: pramaan.adaption_guard.upload_raw with processing_mode="raw" and
column_mapping {"prompt": "prompt", "completion": "completion"}. Idempotency key "pramaan-e4-train-raw": if the
ledger already holds a successful upload with that key, that dataset is reused and nothing is uploaded.
Waits until the dataset is ready and prints its id, row count and status.

Usage: python scripts/adaption_upload_e4.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_seed_v3_run import csv_rows, wait_ready  # noqa: E402
from pramaan.adaption_guard import upload_raw  # noqa: E402

PATH = ROOT / "data" / "processed" / "e4_train.csv"
NAME = "pramaan-e4-train"
KEY = "pramaan-e4-train-raw"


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
    ds, reused = upload_raw(client, PATH, name=NAME, column_mapping={"prompt": "prompt", "completion": "completion"},
                            idempotency_key=KEY)
    print(f"{'Reused' if reused else 'Uploaded'} {PATH.name} ({csv_rows(PATH)} rows) as {NAME}: dataset {ds}")
    d = wait_ready(client, ds)
    print(f"dataset {ds}: rows {d.row_count}, status {d.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
