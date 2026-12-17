"""First full Adaption run: option A + translate fr/hi/te on all 1,000 rows of pramaan-seed-v2.

Usage: python scripts/adaption_full_run.py            (quote, launch if <= 45 credits, wait, download)
       python scripts/adaption_full_run.py --resume   (no quote, no launch: wait, download, evaluation)

- Quote first (estimate=True). Launch only if the quote is <= MAX_CREDITS, through the guard.
- translate {"languages": ["fr","hi","te"], "sample_rate": 1.0} + expand {"similar_rows": 0}; if the API
  refuses that combination, translate alone (which still turns every other mode off).
- Download as JSONL to data/processed/full_v2.jsonl; evaluation (read-only) to full_v2_eval.json.
Every call is logged to data/processed/adaption_ledger.csv.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import BRAND, COLUMN_MAPPING, RECIPES_A, error_text  # noqa: E402
from adaption_pilot import wait_status  # noqa: E402
from pramaan.adaption_guard import estimate_run, launch_run, logged  # noqa: E402

DATASET_ID = "0109892e-861a-4041-b4ad-11b344bb8295"      # pramaan-seed-v2
MAX_CREDITS = 45
JOB = {"max_rows": 1000, "idempotency_key": "pramaan-seed-v2-full-tr3"}
TRANSLATE = {"languages": ["fr", "hi", "te"], "sample_rate": 1.0}
OUT_JSONL = ROOT / "data" / "processed" / "full_v2.jsonl"
OUT_EVAL = ROOT / "data" / "processed" / "full_v2_eval.json"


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
    if "--resume" in sys.argv:
        return finish(client, DATASET_ID)

    request = {"column_mapping": COLUMN_MAPPING, "brand_controls": BRAND,
               "recipe_specification": {"recipes": RECIPES_A}, "job_specification": JOB}
    expansion = {"translate": TRANSLATE, "expand": {"similar_rows": 0}}
    translate_only = False
    try:
        quote = estimate_run(client, DATASET_ID, **request, **expansion, estimate=True)
    except Exception as e:
        print(f"Quote with translate + expand {{'similar_rows': 0}} refused: {error_text(e)}")
        expansion, translate_only = {"translate": TRANSLATE}, True
        print("Retrying the quote with translate alone (the API then turns every other mode off).")
        quote = estimate_run(client, DATASET_ID, **request, **expansion, estimate=True)
    print(f"\nQUOTE option A + translate fr/hi/te, max_rows 1000: {quote.estimated_credits_consumed:g} credits, "
          f"{quote.estimated_minutes:g} min (estimate={quote.estimate})")
    if quote.estimated_credits_consumed > MAX_CREDITS:
        print(f"Quote is above {MAX_CREDITS} credits: NOT launching. Stopping.")
        return 0
    print(f"Quote <= {MAX_CREDITS} credits: launching ({JOB}, {expansion})")
    run = launch_run(client, DATASET_ID, quote=quote, max_credits=MAX_CREDITS,
                     allow_translate_only=translate_only, **request, **expansion)
    print(f"Launched: run_id={run.run_id} dataset_id={run.dataset_id} estimate={run.estimate} "
          f"est. credits={run.estimated_credits_consumed:g} est. minutes={run.estimated_minutes:g}")
    return finish(client, DATASET_ID)


if __name__ == "__main__":
    raise SystemExit(main())
