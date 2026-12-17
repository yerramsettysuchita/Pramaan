"""Run the EU verifier on 3 real Open Beauty Facts products and print readable results.

Usage: python scripts/demo_verifier.py
Also prints the cannot_verify coverage on 200 random products (seed 42).
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pramaan.obf import coverage, load_products  # noqa: E402
from pramaan.verifier import analyse, parse_inci  # noqa: E402

# (category tag to look for, product_type, product_context)
DEMO_PRODUCTS = [
    ("en:shampoos", "rinse_off", "shampoo, hair"),
    ("en:toothpastes", "rinse_off", "toothpaste, oral"),
    ("en:sunscreen", "leave_on", "sunscreen, body, face"),
]


def pick(products, tag):
    has_tag = products["categories_tags"].map(lambda t: t is not None and tag in list(t))
    candidates = products[has_tag & products["inci_text"].map(lambda s: len(parse_inci(s)) >= 8)]
    return candidates.iloc[0] if len(candidates) else None


def wrap(s, indent="      "):
    return textwrap.fill(s, width=110, initial_indent=indent, subsequent_indent=indent)


def show(row, product_type, context):
    print("=" * 110)
    print(f"{row['name'] or '(no name)'}   [code {row['code']}]   type={product_type}   context={context!r}")
    names = parse_inci(row["inci_text"])
    print(f"  {len(names)} ingredients parsed")
    r = analyse(row["inci_text"], product_type, context)
    print(f"\n  FLAGS ({len(r['flags'])})")
    for f in r["flags"]:
        print(f"    - {f['inci']}  ->  {f['rule_id']} (Annex {f['annex']}, {f['status']})  verdict: {f['verdict'].upper()}")
        print(wrap(f["reason"][:400]))
    print(f"\n  LABEL WARNINGS ({len(r['label_warnings'])})")
    for w in r["label_warnings"]:
        print(f"    - {w['inci']} ({w['rule_id']}): {w['reason']}")
    print(f"\n  NO EU RESTRICTION ({len(r['no_restriction'])}): " + ", ".join(r["no_restriction"]))
    print(f"  CANNOT VERIFY ({len(r['cannot_verify'])}): " + (", ".join(r["cannot_verify"]) or "-"))
    print()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    products = load_products()
    for tag, ptype, context in DEMO_PRODUCTS:
        row = pick(products, tag)
        if row is None:
            print(f"(no product with category {tag})")
            continue
        show(row, ptype, context)

    report = coverage(products.sample(200, random_state=42)["inci_text"])
    print("=" * 110)
    print(f"Coverage on {report['n_products']} random products (seed 42, leave_on): "
          f"average cannot_verify share {report['avg_cannot_verify_share']:.1%}")
    print("Top 20 cannot_verify names:")
    for name, n in report["top_unmatched"]:
        print(f"  {n:3d}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
