"""Open Beauty Facts helpers (data/raw/openbeautyfacts/beauty.parquet, ODbL)."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from pramaan.rules import ROOT

OBF_PARQUET = ROOT / "data" / "raw" / "openbeautyfacts" / "beauty.parquet"


def main_text(entries) -> str | None:
    """[{lang, text}, ...] -> the "main" text, else the first non-empty one."""
    if entries is None or len(entries) == 0:
        return None
    for e in entries:
        if e["lang"] == "main" and isinstance(e["text"], str) and e["text"].strip():
            return e["text"]
    for e in entries:
        if isinstance(e["text"], str) and e["text"].strip():
            return e["text"]
    return None


def load_products(columns=("code", "product_name", "ingredients_text", "categories_tags")) -> pd.DataFrame:
    """Products with an ingredient text; adds 'inci_text' and 'name'."""
    df = pd.read_parquet(OBF_PARQUET, columns=list(columns))
    df["inci_text"] = df["ingredients_text"].map(main_text)
    if "product_name" in df:
        df["name"] = df["product_name"].map(main_text)
    return df[df["inci_text"].notna()].reset_index(drop=True)


def coverage(texts, product_type: str = "leave_on") -> dict:
    """Run analyse() on texts; average cannot_verify share and most common unmatched names."""
    from pramaan.verifier import analyse, parse_inci
    shares, unmatched = [], Counter()
    for t in texts:
        result = analyse(t, product_type)
        n = len(parse_inci(t))
        shares.append(len(result["cannot_verify"]) / n if n else 0.0)
        unmatched.update(result["cannot_verify"])
    return {"n_products": len(shares), "avg_cannot_verify_share": sum(shares) / len(shares) if shares else 0.0,
            "top_unmatched": unmatched.most_common(20)}
