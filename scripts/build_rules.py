"""Build the EU rule table and name index from the CosIng annex exports.

Usage: python scripts/build_rules.py
Writes data/interim/rules_eu_v1.parquet, rules_eu_v1.csv and name_index_eu_v1.json.
"""
from __future__ import annotations

import json
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pramaan.rules import (  # noqa: E402
    COLUMN_MAP, INTERIM_DIR, build_name_index, build_rule_table, glossary_crosscheck,
    load_glossary_names, parse_branches, read_annex, to_csv_frame,
)


def annex_iv_raw_only_without_shift_fix() -> int:
    """How many Annex IV rows would be raw_only if the column shift were not corrected."""
    header, data, _ = read_annex("IV")
    idx = {COLUMN_MAP[h]: i for i, h in enumerate(header) if h in COLUMN_MAP}
    return sum(1 for r in data
               if parse_branches(r[idx["max_conc_raw"]], r[idx["product_scope_raw"]])[1] == "raw_only")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df = build_rule_table()

    parquet_path = INTERIM_DIR / "rules_eu_v1.parquet"
    csv_path = INTERIM_DIR / "rules_eu_v1.csv"
    index_path = INTERIM_DIR / "name_index_eu_v1.json"
    df.to_parquet(parquet_path, index=False)
    to_csv_frame(df).to_csv(csv_path, index=False, encoding="utf-8")
    index = build_name_index(df)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)

    check = glossary_crosscheck(df, load_glossary_names())

    print(f"wrote {parquet_path.relative_to(INTERIM_DIR.parents[1])} ({len(df)} rows)")
    print(f"wrote {csv_path.relative_to(INTERIM_DIR.parents[1])}")
    print(f"wrote {index_path.relative_to(INTERIM_DIR.parents[1])} ({len(index)} keys)")
    print("\nRows per annex:")
    print(df["annex"].value_counts().reindex(["II", "III", "IV", "V", "VI"]).to_string())
    print("\nRows per status:")
    print(df["status"].value_counts().to_string())
    print("\nRows per parse_status:")
    print(df["parse_status"].value_counts().to_string())
    iv = df[df["annex"] == "IV"]
    print(f"\nAnnex IV column shift corrected: {int(iv['column_shift_fixed'].sum())} of {len(iv)} rows")
    print(f"Annex IV raw_only: before fix {annex_iv_raw_only_without_shift_fix()}, "
          f"after fix {int((iv['parse_status'] == 'raw_only').sum())}")
    gained = df[df["n_branches_from_other"] > 0]
    print(f"Annex III rows that gained after_mixing branches from 'Other': {len(gained)} "
          f"({int(gained['n_branches_from_other'].sum())} branches)")
    print(f"Curated overrides applied: {int((df['parse_status'] == 'curated').sum())}")
    users = Counter(b["user"] for bs in df["branches"] for b in bs if b["source"] == "parsed" and b["user"])
    print(f"Parsed branches with user set from 'General use'/'Professional use' text: {sum(users.values())} {dict(users)}")
    print(f"\nFragrance allergens (0,001 % leave-on / 0,01 % rinse-off): {int(df['is_fragrance_allergen'].sum())}")
    print(f"\nGlossary cross-check ({check['glossary_size']} official names):")
    print(f"  unique inci_names {check['unique_inci_names']}, found {check['found']}, "
          f"not found {check['not_found']}, match rate {check['match_rate']:.1%}")
    print("  not found (first 30):")
    for n in check["not_found_sample"]:
        print(f"    {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
