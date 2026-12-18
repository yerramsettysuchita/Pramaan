"""Score the expert check: how often does the expert agree with our verifier on the 40 products?

Usage: python scripts/score_spot_check.py [--labels docs/spot_check_40_labels.csv] [--out docs/spot_check_40_result.md]

Post-hoc, added in v1.2 (18 Dec 2026). It reads the CSV that docs/spot_check_40_labelsheet.html exports. Agreement is
Agree / (Agree + Disagree) with a 95% Wilson interval. Unsure rows are counted apart. Every disagreement is listed.
Products without a mark are reported and never counted as agreement. The script writes no label.

The 40 rows come from training rows in which Adaption's output was not accepted as written, 10 per task. The agreement is
therefore about the verifier on those rows, and not an estimate for the test set.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
LABELS = ("agree", "disagree", "unsure")


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for k of n."""
    if not 0 <= k <= n or n == 0:
        raise ValueError(f"no interval for {k} of {n}")
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def read(path: Path, sheet: str, row_ids: dict[int, str]) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"sheet", "n", "row_id", "label", "notes"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"{path} does not have the columns {sorted(need)}")
    bad = []
    if {r["sheet"] for r in rows} != {sheet}:
        bad.append("the file was made with another version of the label sheet")
    if sorted(int(r["n"]) for r in rows) != sorted(row_ids) or any(row_ids.get(int(r["n"])) != r["row_id"] for r in rows):
        bad.append("the products are not exactly those of the label sheet")
    for r in rows:
        r["label"] = r["label"].strip().lower()
        if r["label"] not in (*LABELS, ""):
            bad.append(f"product {r['n']} has the unknown mark {r['label']!r}")
    if bad:
        raise SystemExit(f"{path}: " + "; ".join(bad))
    return rows


def report(rows: list[dict], about: dict[int, dict]) -> str:
    c = {k: sum(r["label"] == k for r in rows) for k in (*LABELS, "")}
    n = c["agree"] + c["disagree"]
    L = ["# Expert check of 40 products", "", "Post-hoc, added in v1.2 (18 Dec 2026).", "",
         f"- Agree {c['agree']}, Disagree {c['disagree']}, Unsure {c['unsure']}, no mark {c['']}."]
    if n:
        lo, hi = wilson(c["agree"], n)
        L.append(f"- Agreement is {c['agree']} of {n}, {100 * c['agree'] / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] (95% Wilson interval, without the unsure and unmarked products).")
    else:
        L.append("- No product is marked Agree or Disagree, so there is no agreement to report.")
    who = {r.get("labeller_background", "").strip() for r in rows} - {""}
    L += [f"- Background of the labeller as entered: {'; '.join(sorted(who)) or 'not given'}.",
          "- The rows come from training data in which Adaption's output was not accepted as written, 10 per task. This is not an estimate for the test set.", "",
          "## Disagreements", ""]
    for r in rows:
        if r["label"] == "disagree":
            L.append(f"- **Product {r['n']}** (`{r['row_id']}`, {about[int(r['n'])]['task'].lower()}). {r['notes'].strip() or 'No note.'}")
    if not c["disagree"]:
        L.append("None.")
    unsure = [r for r in rows if r["label"] == "unsure"]
    if unsure:
        L += ["", "## Unsure", ""] + [f"- **Product {r['n']}** (`{r['row_id']}`). {r['notes'].strip() or 'No note.'}" for r in unsure]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    import build_spot_check_sheet as B
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default=str(ROOT / "docs/spot_check_40_labels.csv"))
    ap.add_argument("--out", help="also write the report to this Markdown file")
    a = ap.parse_args(argv)
    path = Path(a.labels)
    if not path.is_file():
        print(f"{path} does not exist yet. Open docs/spot_check_40_labelsheet.html, mark the products, press Export CSV and move the file there.")
        return 2
    data = B.rows()
    text = report(read(path, B.sheet_id(data), {r["n"]: r["row_id"] for r in data}), {r["n"]: r for r in data})
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
