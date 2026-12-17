"""First real Adaption pilot: option A on 50 rows of pramaan-seed-v2, then verifier certification.

Usage: python scripts/adaption_pilot.py                       (needs ADAPTION_API_KEY in .env)
       python scripts/adaption_pilot.py --resume DATASET_ID    (no quote, no launch: wait, download, certify)

1. Upload data/processed/seed_train_v1.csv as "pramaan-seed-v2" (reused if it already exists with the
   same row count) and wait until it is ready.
2. Quote option A for max_rows 50 (estimate=True) and print it.
3. Only if the quote is <= 2 credits: launch the same request for real through
   pramaan.adaption_guard.launch_run with datasets.adapt (the only paid call), wait for completion,
   download the result as JSONL to data/processed/pilot_a50.jsonl.
4. Certify: parse the <verdict> JSON of each enhanced completion and compare it with the gold answer
   of the matching original prompt.
Every Adaption call is logged to data/processed/adaption_ledger.csv.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaption_estimate import BRAND, COLUMN_MAPPING, RECIPES_A, csv_rows, error_text  # noqa: E402
from pramaan.adaption_guard import LEDGER_CSV, estimate_run, launch_run, logged  # noqa: E402
from pramaan.bench import SEED_JSONL, SEED_META  # noqa: E402
from pramaan.score import parse_verdict, score  # noqa: E402

SEED_CSV = ROOT / "data" / "processed" / "seed_train_v1.csv"
DATASET_NAME = "pramaan-seed-v2"
OUT_JSONL = ROOT / "data" / "processed" / "pilot_a50.jsonl"
MAX_ROWS = 50
MAX_CREDITS = 2
JOB = {"max_rows": MAX_ROWS, "idempotency_key": "pramaan-pilot-a-50"}
EXPANSION_PREFERRED = {"language_expansion": None, "expand": {"similar_rows": 0}}
EXPANSION_FALLBACK = {"language_expansion": None}       # null alone also clears a saved Expand


def find_or_upload(client, n_rows: int) -> str:
    for d in logged("datasets.list", lambda **a: list(client.datasets.list(**a)), q=DATASET_NAME, limit=100):
        if d.name == DATASET_NAME and d.row_count == n_rows:
            print(f"Reusing uploaded dataset {DATASET_NAME} ({d.dataset_id})")
            return d.dataset_id
    res = logged("datasets.upload_file", client.datasets.upload_file, path=str(SEED_CSV), name=DATASET_NAME)
    ds = getattr(res, "dataset_id", None) or getattr(res, "id", None)
    print(f"Uploaded {SEED_CSV.name} as {DATASET_NAME} ({ds})")
    return ds


def wait_status(client, dataset_id: str, done: set[str], timeout_s: int, every_s: int = 30):
    start, last = time.time(), None
    while True:
        st = logged("datasets.get_status", client.datasets.get_status, dataset_id=dataset_id)
        prog = getattr(st, "progress", None)
        line = f"  status={st.status} progress={prog}"
        if line != last:
            print(f"  [{int(time.time() - start):>4}s]{line}")
            last = line
        if st.status in done or st.status == "failed":
            return st
        if time.time() - start > timeout_s:
            raise RuntimeError(f"timed out waiting: status={st.status}")
        time.sleep(every_s)


def wait_ready(client, dataset_id: str) -> int:
    start = time.time()
    while True:
        d = logged("datasets.get", client.datasets.get, dataset_id=dataset_id)
        if d.row_count is not None:
            print(f"Dataset ready: row_count={d.row_count}, status={d.status}")
            return d.row_count
        if d.status == "failed" or time.time() - start > 900:
            raise RuntimeError(f"dataset not ready: status={d.status}")
        time.sleep(10)


def pick(cols: list[str], *needles: str) -> str | None:
    for n in needles:
        for c in cols:
            if c.lower() == n:
                return c
    for n in needles:
        for c in cols:
            if n in c.lower():
                return c
    return None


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

    if len(sys.argv) == 3 and sys.argv[1] == "--resume":
        return finish(client, sys.argv[2])

    ds = find_or_upload(client, csv_rows(SEED_CSV))
    wait_ready(client, ds)

    request = {"column_mapping": COLUMN_MAPPING, "brand_controls": BRAND,
               "recipe_specification": {"recipes": RECIPES_A}, "job_specification": JOB}
    expansion = EXPANSION_PREFERRED
    try:
        quote = estimate_run(client, ds, **request, **expansion, estimate=True)
    except Exception as e:
        print(f"Quote with expand={{'similar_rows': 0}} + language_expansion=None rejected: {error_text(e)}")
        expansion = EXPANSION_FALLBACK
        print(f"Retrying the quote with {expansion} (clears every saved translate/localize/expand selection)")
        quote = estimate_run(client, ds, **request, **expansion, estimate=True)
    print(f"\nQUOTE option A, max_rows {MAX_ROWS}: {quote.estimated_credits_consumed:g} credits, "
          f"{quote.estimated_minutes:g} min (estimate={quote.estimate})")

    if quote.estimated_credits_consumed > MAX_CREDITS:
        print(f"Quote is above {MAX_CREDITS} credits: NOT launching. Stopping.")
        return 0

    print(f"Quote <= {MAX_CREDITS} credits: launching option A for real ({JOB}, {expansion})")
    run = launch_run(client, ds, quote=quote, max_credits=MAX_CREDITS, **request, **expansion)
    print(f"Launched: run_id={run.run_id} dataset_id={run.dataset_id} estimate={run.estimate} "
          f"est. credits={run.estimated_credits_consumed:g} est. minutes={run.estimated_minutes:g}")
    return finish(client, run.dataset_id or ds)


def finish(client, ds: str) -> int:
    """Wait for the run on ds, download it as JSONL, print examples and certify against gold. No paid calls."""
    st = wait_status(client, ds, done={"succeeded"}, timeout_s=3 * 3600)
    print(f"Final status: {st.status}")
    resp = logged("datasets.download", client.datasets.download, dataset_id=ds, file_format="jsonl")
    data = resp.read() if hasattr(resp, "read") else resp.content
    OUT_JSONL.write_bytes(data)
    rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    print(f"\nDownloaded {len(rows)} rows to {OUT_JSONL.relative_to(ROOT)}")
    print(f"Columns: {cols}")

    c_orig = pick(cols, "original_prompt", "prompt")
    c_enh_p = pick(cols, "enhanced_prompt", "adapted_prompt")
    c_enh_c = pick(cols, "enhanced_completion", "adapted_completion")
    print(f"Using: original prompt = {c_orig!r}, enhanced prompt = {c_enh_p!r}, enhanced completion = {c_enh_c!r}")
    for r in rows[:3]:
        print("\n--- example row")
        for label, c in (("original prompt", c_orig), ("enhanced prompt", c_enh_p), ("enhanced completion", c_enh_c)):
            print(f"[{label}] {r.get(c) if c else None}")

    print("\nLedger line(s) for the paid run:")
    with open(LEDGER_CSV, encoding="utf-8", newline="") as f:
        ledger = list(csv.DictReader(f))
    for row in ledger:
        if row["method"] in ("datasets.adapt", "datasets.run") and row["estimate"] == "" and row["ok"] == "True":
            print("  " + json.dumps(row, ensure_ascii=False))

    # ---- certification against gold
    seed = {json.loads(l)["prompt"]: json.loads(l)["row_id"]
            for l in SEED_JSONL.read_text(encoding="utf-8").splitlines()}
    meta = {m["row_id"]: m for m in (json.loads(l) for l in SEED_META.read_text(encoding="utf-8").splitlines())}
    joined, unmatched = [], 0
    for r in rows:
        rid = seed.get((r.get(c_orig) or "") if c_orig else "")
        if rid is None:
            unmatched += 1
            continue
        joined.append((r, meta[rid]))
    parsed = [(r, m, parse_verdict(r.get(c_enh_c))) for r, m in joined]
    ok = [x for x in parsed if x[2] is not None]
    same = [x for x in ok if x[2] == x[1]["gold"]]
    print(f"\nCERTIFICATION ({len(rows)} rows; joined to gold on the original prompt: {len(joined)}, "
          f"unmatched: {unmatched})")
    print(f"  parseable <verdict> JSON kept: {len(ok)} / {len(joined)}")
    print(f"  verdict identical to gold:     {len(same)} / {len(joined)}")
    if joined:
        s = score([r.get(c_enh_c) for r, _ in joined],
                  [{"inci_text": m["inci_text"], "gold": m["gold"]} for _, m in joined])
        print("  scores: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}))
    changed = [x for x in ok if x[2] != x[1]["gold"]]
    for r, m, pred in changed[:5]:
        print(f"\n  changed verdict ({m['row_id']}, {m['task']}):")
        print(f"    gold:  {json.dumps(m['gold'], ensure_ascii=False)}")
        print(f"    model: {json.dumps(pred, ensure_ascii=False)}")
    for r, m, _ in [x for x in parsed if x[2] is None][:3]:
        print(f"\n  unparseable ({m['row_id']}): {(r.get(c_enh_c) or '')[:400]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
