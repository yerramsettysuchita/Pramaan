"""Free training checks: upload E2/E3 train sets as raw datasets and ask for recommended hyperparameters.

Usage: python scripts/adaption_hparams.py
- Uploads data/processed/e2_train.csv and e3_train.csv with processing_mode "raw" (column_mapping
  prompt/completion); reuses a same-named dataset with the same row count. Waits until ready.
- Calls autoscientist.recommend_hyperparams (launches nothing) for each with model Qwen/Qwen3.5-4B.
  The SDK has no training_method parameter on this call, so training_method "instruction" is sent in the
  request body; if the API rejects it the call is retried without it.
- No training is launched: autoscientist.create stays refused by pramaan.adaption_guard.
Every call is logged to data/processed/adaption_ledger.csv; results go to data/processed/hparams_e2_e3.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import error_text  # noqa: E402
from adaption_seed_v3_run import csv_rows, find_or_upload, wait_ready  # noqa: E402
from pramaan.adaption_guard import logged  # noqa: E402

P = ROOT / "data" / "processed"
MODEL = "Qwen/Qwen3.5-4B"
SETS = {"pramaan-e2-train": P / "e2_train.csv", "pramaan-e3-train": P / "e3_train.csv"}
OUT = P / "hparams_e2_e3.json"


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

    results = {}
    for name, path in SETS.items():
        ds = find_or_upload(client, name, path, csv_rows(path), processing_mode="raw",
                            column_mapping={"prompt": "prompt", "completion": "completion"})
        d = wait_ready(client, ds)
        try:
            rec = logged("autoscientist.recommend_hyperparams", client.autoscientist.recommend_hyperparams,
                         dataset_id=ds, model=MODEL, extra_body={"training_method": "instruction"})
            sent_method = True
        except Exception as e:
            print(f"  {name}: recommend_hyperparams with training_method rejected: {error_text(e)}")
            print(f"  {name}: retrying without training_method")
            rec = logged("autoscientist.recommend_hyperparams", client.autoscientist.recommend_hyperparams,
                         dataset_id=ds, model=MODEL)
            sent_method = False
        body = rec.model_dump(exclude_none=False)
        results[name] = {"dataset_id": ds, "row_count": d.row_count, "status": d.status,
                         "training_method_sent": sent_method, "recommendation": body}
        print(f"\n=== {name} ({path.name}): dataset {ds}, rows {d.row_count}, status {d.status}")
        print(f"model: {body.get('model')}  (training_method 'instruction' sent: {sent_method})")
        print(json.dumps(body, indent=2, ensure_ascii=False, default=str))
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nSaved to {OUT.relative_to(ROOT)}. No training was launched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
