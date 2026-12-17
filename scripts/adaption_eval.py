"""Read Adaption's evaluation of an adapted dataset (read-only GET, no credits).

Usage: python scripts/adaption_eval.py [DATASET_ID] [OUT_JSON]
Defaults: the pilot dataset pramaan-seed-v2 and data/processed/pilot_a50_eval.json.
The call is logged to data/processed/adaption_ledger.csv.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.adaption_guard import logged  # noqa: E402

PILOT_DATASET = "0109892e-861a-4041-b4ad-11b344bb8295"      # pramaan-seed-v2 (pilot option A, 50 rows)
OUT_JSON = ROOT / "data" / "processed" / "pilot_a50_eval.json"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ds = sys.argv[1] if len(sys.argv) > 1 else PILOT_DATASET
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_JSON
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    from adaption import Adaption
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    ev = logged("datasets.get_evaluation", client.datasets.get_evaluation, dataset_id=ds)
    quality = ev.quality.model_dump() if ev.quality is not None else None
    record = {
        "dataset_id": ev.dataset_id, "status": ev.status,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "score_before": quality and quality.get("score_before"),
        "score_after": quality and quality.get("score_after"),
        "improvement_percent": quality and quality.get("improvement_percent"),
        "quality": quality,
        "raw_results": ev.raw_results,
    }
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2, default=str))
    print(f"\nSaved to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
