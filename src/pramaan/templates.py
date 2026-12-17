"""Multilingual template explanations (data/curation/explanation_templates_v1.json).

render(gold_full, product_type, lang) gives at most two sentences built from rule-table facts, at most
MAX_EXPLANATION_CHARS characters: when the full text is longer, the second sentence lists fewer names
(3, then 2, then 1, each followed by "and N more"), then keeps only the extra-flags count, then is dropped.
Texts within the limit are unchanged. The English output equals pramaan.bench.explanation. INCI names, annex and entry numbers and percentages
are inserted unchanged in every language; the free-text branch scope is used in English only.
"""
from __future__ import annotations

import json
from functools import lru_cache

from pramaan.rules import ROOT
from pramaan.verifier import load_data

TEMPLATES_JSON = ROOT / "data" / "curation" / "explanation_templates_v1.json"
MAX_EXPLANATION_CHARS = 600
VERDICT_PRIORITY = ["not_allowed", "over_limit", "not_allowed_for_product_type", "within_limit",
                    "check_limit", "check_scope"]


@lru_cache(maxsize=1)
def load_templates() -> dict:
    with open(TEMPLATES_JSON, encoding="utf-8") as f:
        return json.load(f)["languages"]


def languages() -> list[str]:
    return sorted(load_templates())


def _lower_first(text: str) -> str:
    return text if len(text) > 1 and text[1].isupper() else text[:1].lower() + text[1:]


def _names(t: dict, names: list[str], k: int = 3) -> str:
    shown = ", ".join(names[:k])
    return shown + (t["and_more"].format(n=len(names) - k) if len(names) > k else "")


def render(gold_full: dict, product_type: str, lang: str = "en") -> str:
    t = load_templates()[lang]
    rules = load_data()[0]
    flags = gold_full["flags"]
    ptype = t["product_type"][product_type]
    if flags:
        f = min(flags, key=lambda x: VERDICT_PRIORITY.index(x["verdict"]))
        rule = rules[f["rule_id"]]
        b = f.get("branch")
        limit_part = ""
        if b and b["max_pct"] is not None and b["limit_type"] == "product":
            limit = f"{b['max_pct']:g}"
            if b["scope"] and "limit_part_scoped" in t:
                limit_part = t["limit_part_scoped"].format(limit=limit, scope=_lower_first(b["scope"]))
            else:
                limit_part = t["limit_part"].format(limit=limit)
        first = t["sentence_flag"].format(
            inci=f["inci"], status=t["status"].get(rule["status"], rule["status"]), annex=rule["annex"],
            entry=rule["ref_no"], limit_part=limit_part,
            verdict=t["verdict"][f["verdict"]].format(product_type=ptype))
    else:
        first = t["no_flags"]
    more = [t["more_flags"].format(n=len(flags) - 1)] if len(flags) > 1 else []
    allergens = list(dict.fromkeys(w["inci"] for w in gold_full["label_warnings"]))
    cannot = list(gold_full["cannot_verify"])

    def join(rest: list[str]) -> str:
        if not rest:
            return first
        second = t["joiner"].join(rest)
        return f"{first} {second[0].upper()}{second[1:]}{t['end']}"

    for k in (3, 2, 1):
        rest = list(more)
        if allergens:
            rest.append(t["allergens"].format(names=_names(t, allergens, k)))
        if cannot:
            rest.append(t["cannot_verify"].format(names=_names(t, cannot, k)))
        text = join(rest)
        if len(text) <= MAX_EXPLANATION_CHARS:
            return text
    text = join(more)
    return text if len(text) <= MAX_EXPLANATION_CHARS else first
