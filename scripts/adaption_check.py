"""Read-only check of the Adaption account: models, domains, datasets.

Makes GET requests only. It never starts a job, uploads data or spends credits.
Usage: python scripts/adaption_check.py   (needs ADAPTION_API_KEY in .env)
"""
from __future__ import annotations

import os
import re
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pramaan.adaption_guard import logged  # noqa: E402  (every call goes to the ledger)

ROOT = Path(__file__).resolve().parents[1]
KEYWORDS = ("cosmetic", "beauty", "skin", "chemical", "regulat", "consumer", "health")


def size_key(size) -> float:
    """'7B' -> 7e9, '500M' -> 5e8; unknown sizes sort last."""
    m = re.match(r"\s*([\d.]+)\s*([KMBT]?)", str(size or ""), re.I)
    if not m:
        return float("inf")
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2).upper()]


def print_table(rows: list[dict], cols: list[str]) -> None:
    cells = [[str(r.get(c, "")) for c in cols] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def model_rows(models) -> list[dict]:
    rows = []
    for m in models:
        rows.append({
            "id": m.id,
            "display_name": m.display_name,
            "model_size": m.api_model_size,
            "context_length": int(m.context_length) if m.context_length else None,
            "methods": ",".join(m.methods),
            "training_types": ",".join(m.training_types),
            "train_with_reasoning": m.train_with_reasoning,
        })
    return sorted(rows, key=lambda r: (size_key(r["model_size"]), r["id"]))


def check(title: str, fn) -> None:
    print(f"\n=== {title} ===")
    try:
        fn()
    except Exception as e:  # one failing call must not stop the others
        print(f"ERROR in {title}: {type(e).__name__}: {e}")
        status = getattr(e, "status_code", None)
        if status is not None:
            print(f"  HTTP status: {status}")
        if os.environ.get("ADAPTION_CHECK_DEBUG"):
            traceback.print_exc()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ADAPTION_API_KEY"):
        print("ERROR: ADAPTION_API_KEY is not set in .env")
        return 1
    print("ADAPTION_API_KEY loaded from .env (value not shown)")

    from adaption import Adaption
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

    autoscientist_ids: dict = {}

    def list_models():
        rows = model_rows(logged("autoscientist.list_models", client.autoscientist.list_models).models)
        autoscientist_ids["ids"] = {r["id"] for r in rows}
        print(f"{len(rows)} models, sorted by size")
        print_table(rows, ["id", "display_name", "model_size", "context_length", "methods",
                           "training_types", "train_with_reasoning"])

    def training_models():
        resp = logged("training_models.list", client.training_models.list)
        rows = model_rows(resp.models)
        print(f"{type(resp).__name__}: {len(rows)} models (deprecated alias of autoscientist.list_models)")
        print_table(rows, ["id", "display_name", "model_size", "context_length", "methods",
                           "training_types", "train_with_reasoning"])
        other = autoscientist_ids.get("ids")
        if other is not None:
            same = {r["id"] for r in rows} == other
            print(f"Same model ids as autoscientist.list_models(): {same}")

    def invent_domains():
        domains = logged("datasets.invent_domains", client.datasets.invent_domains).domains
        n_sub = sum(len(d.subdomains) for d in domains)
        print(f"{len(domains)} domains, {n_sub} subdomains ('>>' marks a keyword hit: {', '.join(KEYWORDS)})")
        hits = []
        for d in domains:
            text = f"{d.code} {d.title}".lower()
            mark = ">>" if any(k in text for k in KEYWORDS) else "  "
            if mark == ">>":
                hits.append(f"{d.code} ({d.title})")
            print(f"{mark} {d.code}  ({d.title})")
            for s in d.subdomains:
                # subdomain codes repeat the parent ("fashion_beauty.makeup"): match only the own part
                stext = f"{s.code.split('.')[-1]} {s.title}".lower()
                smark = ">>" if any(k in stext for k in KEYWORDS) else "  "
                if smark == ">>":
                    hits.append(f"{d.code} / {s.code} ({s.title})")
                print(f"   {smark} {s.code}  ({s.title})")
        print(f"\nKeyword hits ({len(hits)}):")
        for h in hits or ["(none)"]:
            print(f"  {h}")

    def list_datasets():
        n = len(logged("datasets.list", lambda **a: list(client.datasets.list(**a)), limit=100))  # GET only
        print(f"Datasets in account: {n}")

    check("1. autoscientist.list_models()", list_models)
    check("2. training_models.list()", training_models)
    check("3. datasets.invent_domains()", invent_domains)
    check("4. datasets.list()", list_datasets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
