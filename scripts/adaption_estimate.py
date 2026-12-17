"""Free cost quotes from Adaption for the seed training set. Launches nothing.

Usage: python scripts/adaption_estimate.py   (needs ADAPTION_API_KEY in .env)

- Uploads data/processed/seed_train_v1.csv as "pramaan-seed-v1" (or reuses that dataset if it
  already exists with the same row count) and waits until row_count is set.
- Requests estimates only: every datasets.run / datasets.invent call goes through
  pramaan.adaption_guard, which refuses anything without estimate=True.
- Every call is logged to data/processed/adaption_ledger.csv.

Order matters: an estimate saves its translate/expand selection on the dataset, and a later
request that passes none of them reuses it. So A, B, E (no expansion) run before C and D.
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.adaption_guard import estimate_invent, estimate_run, logged  # noqa: E402

SEED_CSV = ROOT / "data" / "processed" / "seed_train_v1.csv"
DATASET_NAME = "pramaan-seed-v1"
LANGS = ["fr", "hi", "te"]
COLUMN_MAPPING = {"prompt": "prompt", "completion": "completion"}
BLUEPRINT = ("Keep the <verdict>...</verdict> JSON block exactly as given. Only improve the wording of the "
             "question and the explanation. Cosmetic regulatory information only, no medical advice.")
BRAND = {"length": "concise", "blueprint": BLUEPRINT}
RECIPES_A = {"prompt_rephrase": True, "deduplication": True, "reasoning_traces": False}
INVENT_PROMPT = ("Consumer questions about whether the ingredients in a cosmetic product's ingredient list "
                 "are allowed, restricted or prohibited under EU cosmetics law (Regulation (EC) No 1223/2009), "
                 "including concentration limits and fragrance allergen labelling. Regulatory information "
                 "only, no medical advice.")
INVENT_SUBDOMAINS = ["fashion_beauty.skincare", "fashion_beauty.makeup", "fashion_beauty.haircare",
                     "fashion_beauty.fragrance", "product_advice.health_personal_care"]


def csv_rows(path: Path) -> int:
    with open(path, encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1


def error_text(e: Exception) -> str:
    body = getattr(e, "body", None)
    return f"{e}" + (f" | body: {body}" if body and str(body) not in str(e) else "")


def drop_rejected_languages(message: str, langs: list[str]) -> list[str] | None:
    """Languages to keep after a rejection, using the supported codes listed in the message."""
    m = re.search(r"support\w*[^:\[]*[:\[](.*)", message, re.I | re.S)
    if m:
        supported = set(re.findall(r"\b[a-z]{2,3}(?:-[A-Za-z]{2,4})?\b", m.group(1)))
        keep = [l for l in langs if l in supported]
        if keep != langs:
            return keep
    named = [l for l in langs if re.search(rf"['\"]{l}['\"]", message)]
    return [l for l in langs if l not in named] if named else None


def with_language_retry(label: str, call, langs: list[str]):
    """call(langs) -> result; on a language rejection print the error and retry without it."""
    try:
        return call(langs), langs
    except Exception as e:
        msg = error_text(e)
        if "lang" not in msg.lower():
            raise
        print(f"  {label}: language rejected -> {msg}")
        keep = drop_rejected_languages(msg, langs)
        if not keep or keep == langs:
            raise
        print(f"  {label}: retrying with languages {keep}")
        return call(keep), keep


def find_or_upload(client, n_rows: int) -> str:
    existing = None
    for d in logged("datasets.list", lambda **a: list(client.datasets.list(**a)), q=DATASET_NAME, limit=100):
        if d.name == DATASET_NAME and d.row_count == n_rows:
            existing = d.dataset_id
            break
    if existing:
        print(f"Reusing uploaded dataset {DATASET_NAME} ({existing})")
        return existing
    res = logged("datasets.upload_file", client.datasets.upload_file, path=str(SEED_CSV), name=DATASET_NAME)
    ds = getattr(res, "dataset_id", None) or getattr(res, "id", None)
    print(f"Uploaded {SEED_CSV.name} as {DATASET_NAME} ({ds})")
    return ds


def wait_ready(client, dataset_id: str, timeout_s: int = 900) -> int:
    start = time.time()
    while True:
        d = logged("datasets.get", client.datasets.get, dataset_id=dataset_id)
        if d.row_count is not None:
            print(f"Dataset ready: row_count={d.row_count}, status={d.status}")
            return d.row_count
        if d.status == "failed" or time.time() - start > timeout_s:
            raise RuntimeError(f"dataset not ready: status={d.status}, error={d.error_data}")
        time.sleep(10)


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

    n_csv = csv_rows(SEED_CSV)
    ds = find_or_upload(client, n_csv)
    n = wait_ready(client, ds)

    base = {"column_mapping": COLUMN_MAPPING, "brand_controls": BRAND, "estimate": True}
    rows = []

    def run(label, expected, recipes=RECIPES_A, **extra):
        try:
            r = estimate_run(client, ds, recipe_specification={"recipes": recipes}, **base, **extra)
            rows.append((label, r.estimated_credits_consumed, r.estimated_minutes, expected))
        except Exception as e:
            print(f"  {label}: ERROR {error_text(e)}")
            rows.append((label, None, None, expected))

    run("A  rephrase + dedup, concise", f"~{n}")
    run("B  A + reasoning traces", f"~{n}", recipes={**RECIPES_A, "reasoning_traces": True})
    run("E  A as preference pairs", f"~{n} pairs", training_type="preference_pairs")

    def run_c(langs):
        return estimate_run(client, ds, recipe_specification={"recipes": RECIPES_A}, **base,
                            translate={"languages": langs, "sample_rate": 1.0})
    try:
        r, used = with_language_retry("C", run_c, LANGS)
        rows.append((f"C  A + translate {'/'.join(used)} (rate 1.0)", r.estimated_credits_consumed,
                     r.estimated_minutes, f"~{n * (1 + len(used))}"))
    except Exception as e:
        print(f"  C: ERROR {error_text(e)}")
        rows.append(("C  A + translate", None, None, f"~{n * (1 + len(LANGS))}"))

    run("D  A + expand 1000 similar rows", f"~{n + 1000}", expand={"similar_rows": 1000})

    def run_invent(langs):
        return estimate_invent(client, name="pramaan-invent-estimate", rows=500, subdomains=INVENT_SUBDOMAINS,
                               dataset_prompt=INVENT_PROMPT, translate={"languages": langs, "sample_rate": 0.5},
                               estimate=True)
    try:
        r, used = with_language_retry("Invent", run_invent, LANGS)
        rows.append((f"Invent 500 rows + translate {'/'.join(used)} (rate 0.5)", r.estimated_credits, None,
                     f"~{int(500 * (1 + 0.5 * len(used)))}"))
        print(f"  (available credits reported by invent: {r.available_credits})")
    except Exception as e:
        print(f"  Invent: ERROR {error_text(e)}")
        rows.append(("Invent 500 rows", None, None, "~1250"))

    print(f"\nEstimates for {DATASET_NAME} ({n} rows). Nothing was launched.\n")
    w = max(len(r[0]) for r in rows)
    print(f"{'option'.ljust(w)}  {'est. credits':>12}  {'est. minutes':>12}  expected output rows")
    print(f"{'-' * w}  {'-' * 12}  {'-' * 12}  {'-' * 20}")
    for label, credits, minutes, expected in rows:
        c = "error" if credits is None else f"{credits:g}"
        m = "n/a" if minutes is None else f"{minutes:g}"
        print(f"{label.ljust(w)}  {c:>12}  {m:>12}  {expected}")
    print("\nNote: the last estimate (D) leaves 'expand: 1000 similar rows' saved on the dataset; a future real "
          "run should pass translate/expand explicitly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
