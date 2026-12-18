"""A simple rule-row retriever that is NOT the gold resolver (docs/RETRIEVAL_NONORACLE.md).

It reads only the public rule table (data/interim/rules_eu_v1.csv) and matches each name of an ingredient list exactly,
after upper-casing and collapsing spaces, against three columns of it: inci_names, glossary_name, substance_name.
It deliberately has none of the gold resolver's extras (pramaan.verifier.resolve_ingredients): no EU ingredient
glossary, no name index, no synonyms, no bracket / slash variants, no combination or nano filters, and its own plain
comma splitter. It imports nothing from pramaan. The names themselves are still shared: the gold resolver's
name index is built from the same inci_names column.
Deleted entries of the regulation are left out.

Synonym layer (post-hoc, added in v1.2 on 18 Dec 2026): a name that the rule table does not print is looked up in the
curated list data/curation/synonyms_public_v1.json ("EAU" -> "AQUA") and then matched under its INCI name. Accents are
ignored in that list only. The layer can add rows and never removes one. synonyms=False gives the v1.1 retriever, which
docs/RETRIEVAL_NONORACLE.md measures first. The gold resolver and the verifier do not use the list.
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

RULES_CSV = Path(__file__).resolve().parents[2] / "data" / "interim" / "rules_eu_v1.csv"
SYNONYMS_JSON = Path(__file__).resolve().parents[2] / "data" / "curation" / "synonyms_public_v1.json"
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


def fold(name: str) -> str:
    """The form in which the synonym list is compared: normalised, without accents, with a straight apostrophe."""
    text = unicodedata.normalize("NFKD", normalise(name).replace("\u2019", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=2)
def synonym_table(path: Path = SYNONYMS_JSON) -> dict[str, str]:
    """Folded label name -> INCI name."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["entries"]
    return {fold(e["name"]): normalise(e["inci"]) for e in entries}


def to_inci(name: str) -> str:
    """The INCI name of a label name on the curated list, else the name itself."""
    return synonym_table().get(fold(name), normalise(name))


def retrieve(inci_text: str, synonyms: bool = True) -> list[tuple[str, tuple[str, ...]]]:
    """[(name as printed, rule IDs)] for every name of the list, in order; () when nothing matches."""
    table = name_table()
    return [(n, table.get(n) or (table.get(to_inci(n), ()) if synonyms else ())) for n in split_list(inci_text)]
