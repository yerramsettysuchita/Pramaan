"""A simple rule-row retriever that is NOT the gold resolver (docs/RETRIEVAL_NONORACLE.md).

It reads only the public rule table (data/interim/rules_eu_v1.csv) and matches each name of an ingredient list exactly,
after upper-casing and collapsing spaces, against three columns of it: inci_names, glossary_name, substance_name.
It deliberately has none of the gold resolver's extras (pramaan.verifier.resolve_ingredients): no EU ingredient
glossary, no name index, no synonyms, no bracket / slash variants, no combination or nano filters, and its own plain
comma splitter. It imports nothing from pramaan. The names themselves are still shared: the gold resolver's
name index is built from the same inci_names column.
Deleted entries of the regulation are left out.
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

RULES_CSV = Path(__file__).resolve().parents[2] / "data" / "interim" / "rules_eu_v1.csv"
_SPLIT = re.compile(r",(?!\d)|,(?<!\d,)")        # a comma, except between two digits (1,2-HEXANEDIOL)


def normalise(name: str) -> str:
    return " ".join(name.replace("\xad", "").split()).strip(" .*").upper()


def split_list(text: str) -> list[str]:
    return list(dict.fromkeys(n for n in (normalise(x) for x in _SPLIT.split(text or "")) if n))


@lru_cache(maxsize=2)
def name_table(path: Path = RULES_CSV) -> dict[str, tuple[str, ...]]:
    table: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "deleted":
                continue
            for n in [*json.loads(r["inci_names"] or "[]"), r["glossary_name"], r["substance_name"]]:
                key = normalise(n or "")
                if key and r["rule_id"] not in table.setdefault(key, []):
                    table[key].append(r["rule_id"])
    return {k: tuple(v) for k, v in table.items()}


def retrieve(inci_text: str) -> list[tuple[str, tuple[str, ...]]]:
    """[(name, rule IDs)] for every name of the list, in order; () when nothing matches exactly."""
    table = name_table()
    return [(n, table.get(n, ())) for n in split_list(inci_text)]
