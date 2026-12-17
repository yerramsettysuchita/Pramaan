"""Read the Adaption credit balance (free) and compare it with the last balance the ledger recorded.

The SDK has no balance endpoint; the balance is the `available_credits` field of a datasets.invent quote with
estimate=True (nothing is created or charged; the same request adaption_train.py uses). The reading goes
through pramaan.adaption_guard and is recorded in the ledger as an `account.balance` row, so the next
comparison has a reference point.

Usage: python scripts/adaption_balance.py [--label TEXT]
The API key is never printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pramaan.adaption_guard import LEDGER_CSV, log_call  # noqa: E402

# ledger rows that record an absolute balance, and the argument fields holding it (latest field wins)
_BALANCE_FIELDS = {"account.balance": ("available_credits",),
                   "autoscientist.credits_delta": ("credits_before", "credits_after"),
                   "credits.balance": ("credits_before", "credits_after", "available_credits")}


def last_ledger_balance(ledger: Path = LEDGER_CSV) -> tuple[float | None, str | None, int | None]:
    """(balance, timestamp, ledger line) of the most recent ledger row that records an absolute balance."""
    if not ledger.exists():
        return None, None, None
    with open(ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        fields = _BALANCE_FIELDS.get(r["method"])
        if not fields:
            continue
        try:
            args = json.loads(r["arguments"] or "{}")
        except json.JSONDecodeError:
            continue
        for k in reversed(fields):
            if args.get(k) is not None:
                return float(args[k]), r["timestamp_utc"], i + 2          # +2: header line, 1-based
    return None, None, None


def paid_rows_since(line: int | None, ledger: Path = LEDGER_CSV) -> list[dict]:
    """Ledger rows after `line` that could have spent credits (real jobs, AutoScientist creates)."""
    with open(ledger, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    start = (line or 1) - 1
    out = []
    for r in rows[start:]:
        m = r["method"]
        if m in ("datasets.adapt", "datasets.run") and r["estimate"] != "True" and r["ok"] == "True":
            out.append(r)
        elif m == "autoscientist.create" and r["ok"] == "True":
            out.append(r)
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="balance check")
    args = ap.parse_args()
    ref, ref_ts, ref_line = last_ledger_balance()
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    from adaption import Adaption
    from adaption_train import read_balance
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])
    bal = read_balance(client)
    paid = paid_rows_since(ref_line)
    diff = None if bal is None or ref is None else bal - ref
    log_call("account.balance", {"api_call": False, "label": args.label, "available_credits": bal,
                                 "ledger_reference": ref, "ledger_reference_utc": ref_ts,
                                 "difference": diff})
    print(f"available credits now: {bal}")
    print(f"last balance in the ledger: {ref} (line {ref_line}, {ref_ts})")
    print(f"difference (now - ledger): {diff}")
    print(f"ledger rows since then that could spend credits: {len(paid)}")
    for r in paid:
        print(f"  {r['timestamp_utc']} {r['method']} quoted {r['estimated_credits'] or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
