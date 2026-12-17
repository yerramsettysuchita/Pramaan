"""Build data/processed/val_multi_v1.jsonl: val_v1 prompts translated into hi, te and fr with Adaption translate.

Usage:
  python scripts/adaption_val_multi.py --estimate              upload (free) + quote only
  python scripts/adaption_val_multi.py --launch --min-balance N quote, then launch only if the quote fits
                                                                (balance - quote >= N), wait, download, build
  python scripts/adaption_val_multi.py --resume                 no quote, no launch: wait, download, build
  python scripts/adaption_val_multi.py --download               no quote, no launch, no build: wait, download, balance
  python scripts/adaption_val_multi.py --audit                  no API: audit the saved download, build nothing
  python scripts/adaption_val_multi.py --build                  no API: audit, then build from the saved download

Audit (pramaan.val_multi.audit_download, written to val_multi_v1_download_audit.json): rows per
target_language_code, rows whose row_id is not a val_v1 id, val ids with a missing or duplicated hi/te/fr row,
"original" rows whose prompt differs from val_v1, rows whose enhanced_prompt differs from prompt. The build is
refused if any row maps to no val_v1 id; a missing or duplicated language is dropped for that item with the reason.

- The source CSV holds only id, prompt and completion (the English gold verdict, unchanged); test_v1 is never read.
- Request: translate {"languages": ["hi", "te", "fr"], "sample_rate": 1.0}, recipes prompt_rephrase,
  deduplication and reasoning_traces all False, no expand, Blueprint FAITHFUL. If the API refuses translate
  with expand {"similar_rows": 0}, translate alone (the SDK then turns every other mode off).
- Each translated prompt must contain every ingredient name of inci_text and every percentage verbatim
  (pramaan.val_multi.check_translation); failures are dropped and listed with reasons.
Every Adaption call goes through pramaan.adaption_guard and is logged to data/processed/adaption_ledger.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pramaan.val_multi import (LANGS, TRANSLATED, VAL_MULTI_V1_SHA256, audit_download,  # noqa: E402
                               build_val_multi)

P = ROOT / "data" / "processed"
VAL = P / "val_v1.jsonl"
VAL_SHA = P / "val_v1.sha256"
SOURCE_CSV = P / "val_multi_v1_source.csv"
DOWNLOAD = P / "val_multi_v1_adapted.jsonl"
OUT = P / "val_multi_v1.jsonl"
OUT_SHA = P / "val_multi_v1.sha256"
DROPPED = P / "val_multi_v1_dropped.json"
AUDIT = P / "val_multi_v1_download_audit.json"
# uploaded 2026-12-14 12:39 UTC; translate run launched on it 13:03 UTC (run dataset-1a7fe9b9-...-1797253385604)
SOURCE_DATASET_ID = "975481c7-29bb-4aca-8c73-cc9822ac4f73"
NAME = "pramaan-val-multi-v1-source"
FAITHFUL = ("Translate the question faithfully. Copy every ingredient name, INCI name, percentage and number "
            "exactly as written, in Latin script. Do not answer the question.")
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}
RECIPES = {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}
TRANSLATE = {"languages": list(TRANSLATED), "sample_rate": 1.0}
JOB = {"max_rows": 200, "idempotency_key": "pramaan-val-multi-v1-tr3"}


def load_val() -> list[dict]:
    digest = hashlib.sha256(VAL.read_bytes()).hexdigest()
    expected = VAL_SHA.read_text(encoding="utf-8").split()[0]
    if digest != expected:
        raise SystemExit(f"val_v1.jsonl SHA-256 {digest} != frozen {expected}")
    return [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_source(rows: list[dict]) -> None:
    with open(SOURCE_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "prompt", "completion"])
        w.writeheader()
        for r in rows:
            verdict = json.dumps(r["gold"], ensure_ascii=False, sort_keys=True)
            w.writerow({"row_id": r["id"], "prompt": r["prompt"], "completion": f"<verdict>{verdict}</verdict>"})


def audit() -> tuple[list[dict], dict, dict, dict]:
    val_rows = load_val()
    rows = [json.loads(line) for line in DOWNLOAD.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    report, translations, blocked = audit_download(rows, val_rows)
    AUDIT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"downloaded rows: {report['n_rows']}")
    print(f"rows per target_language_code: {report['rows_per_language']}")
    print(f"columns: {report['columns']}")
    print(f"rows whose row_id is not a val_v1 id: {len(report['unknown_rows'])} {report['unknown_rows'][:5]}")
    for lang in ("hi", "te", "fr", "original"):
        print(f"  {lang}: val ids with no row {len(report['missing'][lang])} {report['missing'][lang][:10]}; "
              f"with duplicate rows {len(report['duplicates'][lang])} {dict(list(report['duplicates'][lang].items())[:10])}")
    print(f"'original' rows whose prompt differs from val_v1: {len(report['original_prompt_changed'])} "
          f"{[c['row_id'] for c in report['original_prompt_changed']][:10]}")
    print(f"rows whose enhanced_prompt differs from prompt, per language: {report['enhanced_prompt_differs_from_prompt']}")
    print(f"audit written to {AUDIT.relative_to(ROOT)}")
    return val_rows, report, translations, blocked


def build() -> int:
    val_rows, report, translations, blocked = audit()
    if report["unknown_rows"]:
        print(f"BUILD REFUSED: {len(report['unknown_rows'])} downloaded rows map to no val_v1 id")
        return 1
    if OUT.exists():
        print(f"BUILD REFUSED: {OUT.name} is frozen (sha256 {VAL_MULTI_V1_SHA256}); it is never rebuilt or edited")
        return 1
    items, dropped = build_val_multi(val_rows, translations, blocked)
    data = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items).encode("utf-8")
    if hashlib.sha256(data).hexdigest() != VAL_MULTI_V1_SHA256:
        print(f"BUILD REFUSED: the rebuilt file differs from the frozen val_multi_v1 ({VAL_MULTI_V1_SHA256})")
        return 1
    OUT.write_bytes(data)
    OUT_SHA.write_text(f"{hashlib.sha256(data).hexdigest()}  {OUT.name}\n", encoding="utf-8")
    DROPPED.write_text(json.dumps(dropped, indent=1, ensure_ascii=False), encoding="utf-8")
    kept = Counter(i["lang"] for i in items)
    lost = Counter(d["lang"] for d in dropped)
    for lang in LANGS:
        print(f"  {lang}: kept {kept.get(lang, 0)}, dropped {lost.get(lang, 0)}")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(items)} items), {OUT_SHA.name}, {DROPPED.name} ({len(dropped)})")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--estimate", action="store_true")
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--audit", action="store_true")
    ap.add_argument("--min-balance", type=float, default=None, help="spending floor (required with --launch)")
    args = ap.parse_args()
    if args.build:
        return build()
    if args.audit:
        audit()
        return 0
    if args.launch and args.min_balance is None:
        print("--launch needs --min-balance")
        return 1

    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    from adaption import Adaption
    from adaption_estimate import error_text
    from adaption_pilot import wait_status
    from adaption_seed_v3_run import csv_rows, find_or_upload, wait_ready
    from adaption_train import read_balance
    from pramaan.adaption_guard import estimate_run, launch_run, logged
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    val_rows = load_val()
    if args.resume or args.download:
        # the dataset the translate job ran on; never upload again (after the job its row count is no longer 200,
        # so a lookup by name + row count would not find it)
        ds = SOURCE_DATASET_ID
        print(f"source dataset {ds} (translate job run on it)")
    else:
        write_source(val_rows)
        ds = find_or_upload(client, NAME, SOURCE_CSV, csv_rows(SOURCE_CSV))
        wait_ready(client, ds)
        print(f"source dataset {ds} ({len(val_rows)} rows)")

    if not (args.resume or args.download):
        request = {"column_mapping": COLUMN_MAPPING, "brand_controls": {"blueprint": FAITHFUL},
                   "recipe_specification": {"recipes": RECIPES}, "job_specification": JOB}
        expansion, translate_only = {"translate": TRANSLATE, "expand": {"similar_rows": 0}}, False
        try:
            quote = estimate_run(client, ds, **request, **expansion, estimate=True)
        except Exception as e:
            print(f"quote with translate + expand {{'similar_rows': 0}} refused: {error_text(e)}")
            expansion, translate_only = {"translate": TRANSLATE}, True
            quote = estimate_run(client, ds, **request, **expansion, estimate=True)
        credits = quote.estimated_credits_consumed
        balance = read_balance(client)
        print(f"QUOTE translate hi/te/fr, {JOB['max_rows']} rows: {credits:g} credits, {quote.estimated_minutes:g} min "
              f"(estimate={quote.estimate}); balance {balance}")
        if not args.launch:
            return 0
        budget = None if balance is None else balance - args.min_balance
        if budget is None or credits > budget:
            print(f"quote {credits:g} exceeds the remaining budget {budget} (floor {args.min_balance}): NOT launching")
            return 1
        run = launch_run(client, ds, quote=quote, max_credits=budget, allow_translate_only=translate_only,
                         **request, **expansion)
        print(f"launched run {run.run_id} on {run.dataset_id}")

    st = wait_status(client, ds, done={"succeeded"}, timeout_s=4 * 3600, every_s=60)
    print(f"final status: {st.status}")
    if st.status != "succeeded":
        return 1
    resp = logged("datasets.download", client.datasets.download, dataset_id=ds, file_format="jsonl")
    DOWNLOAD.write_bytes(resp.read() if hasattr(resp, "read") else resp.content)
    print(f"balance after: {read_balance(client)}")
    return 0 if args.download else build()


if __name__ == "__main__":
    raise SystemExit(main())
