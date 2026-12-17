"""val_multi_v1: the 200 val_v1 items in English plus faithful hi/te/fr translations of the prompt field only.

Gold answers are copied unchanged from the English item: the verdict JSON (flags, label warnings, names that
cannot be verified) is keyed by INCI names and rule ids, which the translation must not touch.

A translation is kept only if every ingredient name from inci_text appears in it verbatim (same characters, Latin
script) and every percentage from the English prompt is present: verbatim for hi and te; for fr, numerically
equal after reading French style (comma decimal, optional space / no-break space before %), so "0,325 %" counts
as "0.325%". Numbers are compared as decimals, not strings. Anything else is dropped with the reasons.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from pramaan.verifier import _split_top_level

# FROZEN 2026-12-14 (rebuild with the fr numeric percentage rule): never edit or regenerate val_multi_v1.jsonl
VAL_MULTI_V1_SHA256 = "dad564baf50b249a31ee7aa9de24be4731091b199d3b0f71a7af74a97f956a3f"
LANGS = ("en", "hi", "te", "fr")
TRANSLATED = ("hi", "te", "fr")
_PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s*%")
_TRAIL = " \t\r\n.;:"
# a percentage in any style: "0.325%", "0,325 %", "0,325\u00a0%", "0,325\u202f%" (\s covers the no-break spaces)
_ANY_PERCENT = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*%")
NUMERIC_PERCENT_LANGS = ("fr",)


def ingredient_tokens(inci_text: str | None) -> list[str]:
    """The ingredient names exactly as written in inci_text (top-level split, outer whitespace and a trailing
    sentence '.', ';' or ':' removed; order kept, duplicates dropped)."""
    if not isinstance(inci_text, str):
        return []
    out: list[str] = []
    for tok in _split_top_level(inci_text):
        t = tok.strip(_TRAIL)
        if t and t not in out:
            out.append(t)
    return out


def percentages(prompt: str) -> list[str]:
    """Every percentage in the English prompt, as written (e.g. '0.325%')."""
    out: list[str] = []
    for m in _PERCENT.finditer(prompt or ""):
        if m.group(0) not in out:
            out.append(m.group(0))
    return out


def percent_value(text: str) -> Decimal | None:
    """'0.325%', '0,325 %', '0,325\u00a0%' -> Decimal('0.325'); None if not a percentage."""
    m = _ANY_PERCENT.fullmatch(text.strip())
    if not m:
        return None
    try:
        return Decimal(m.group(1).replace(",", "."))
    except InvalidOperation:
        return None


def percent_values(text: str) -> list[Decimal]:
    """Every percentage in a text, read in either style, as decimals."""
    return [Decimal(m.group(1).replace(",", ".")) for m in _ANY_PERCENT.finditer(text or "")]


def check_translation(item: dict, translated_prompt: str | None, lang: str | None = None) -> list[str]:
    """Reasons the translated prompt fails the check; empty when it passes. Ingredient names: verbatim for every
    language. Percentages: verbatim, except for NUMERIC_PERCENT_LANGS (fr), where an equal number in French style
    also passes."""
    if not isinstance(translated_prompt, str) or not translated_prompt.strip():
        return ["empty translation"]
    reasons = [f"ingredient missing: {n}" for n in ingredient_tokens(item.get("inci_text"))
               if n not in translated_prompt]
    if lang in NUMERIC_PERCENT_LANGS:
        found = percent_values(translated_prompt)
        reasons += [f"percentage missing: {p}" for p in percentages(item.get("prompt", ""))
                    if percent_value(p) not in found]
    else:
        reasons += [f"percentage missing: {p}" for p in percentages(item.get("prompt", ""))
                    if p not in translated_prompt]
    if translated_prompt.strip() == (item.get("prompt") or "").strip():
        reasons.append("identical to the English prompt (not translated)")
    return reasons


def multi_id(source_id: str, lang: str) -> str:
    """val-T1-0000 + hi -> val-T1-0000-hi."""
    return f"{source_id}-{lang}"


def build_val_multi(val_rows: list[dict], translations: dict[tuple[str, str], str | None],
                    blocked: dict[tuple[str, str], str] | None = None) -> tuple[list[dict], list[dict]]:
    """English originals plus every translation that passes check_translation.

    translations maps (source_id, lang) -> translated prompt; a missing key counts as a dropped item.
    blocked maps (source_id, lang) -> reason for pairs dropped before the check (e.g. duplicate rows).
    Returns (items, dropped); items are ordered by source item, then LANGS order."""
    items, dropped = [], []
    blocked = blocked or {}
    for r in val_rows:
        sid = r["id"]
        en = {**r, "id": multi_id(sid, "en"), "source_id": sid, "lang": "en"}
        items.append(en)
        for lang in TRANSLATED:
            if (sid, lang) in blocked:
                dropped.append({"id": multi_id(sid, lang), "source_id": sid, "lang": lang,
                                "reasons": [blocked[(sid, lang)]]})
                continue
            if (sid, lang) not in translations:
                dropped.append({"id": multi_id(sid, lang), "source_id": sid, "lang": lang,
                                "reasons": ["no translated row returned"]})
                continue
            tp = translations[(sid, lang)]
            reasons = check_translation(r, tp, lang)
            if reasons:
                dropped.append({"id": multi_id(sid, lang), "source_id": sid, "lang": lang, "reasons": reasons})
                continue
            items.append({**r, "id": multi_id(sid, lang), "source_id": sid, "lang": lang, "prompt": tp,
                          "prompt_en": r["prompt"]})
    return items, dropped


def audit_download(rows: list[dict], val_rows: list[dict]) -> tuple[dict, dict, dict]:
    """Check Adaption's translate output against val_v1 before anything is built.

    rows: the downloaded JSONL rows (fields row_id, target_language_code, prompt, enhanced_prompt, ...).
    Returns (report, translations, blocked):
      report: n_rows; rows per target_language_code; rows whose row_id is not a val_v1 id (unknown_rows);
        per language the val ids with no row (missing) and with more than one row (duplicates); the rephrase
        check (rows whose code is "original" and whose prompt differs from val_v1's; rows whose enhanced_prompt
        differs from prompt, per language).
      translations: (source_id, lang) -> prompt, only for pairs with exactly one row.
      blocked: (source_id, lang) -> reason, for pairs with more than one row.
    A pair with no row is neither in translations nor blocked; build_val_multi drops it as not returned."""
    from collections import Counter, defaultdict
    by_id = {r["id"]: r for r in val_rows}
    codes = Counter(r.get("target_language_code") if r.get("target_language_code") is not None else "(none)"
                    for r in rows)
    unknown = [{"row": i, "row_id": r.get("row_id"), "lang": r.get("target_language_code")}
               for i, r in enumerate(rows) if r.get("row_id") not in by_id]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("row_id") in by_id:
            groups[(r["row_id"], r.get("target_language_code"))].append(r)
    missing, duplicates = {}, {}
    for lang in TRANSLATED + ("original",):
        missing[lang] = [sid for sid in by_id if not groups.get((sid, lang))]
        duplicates[lang] = {sid: len(groups[(sid, lang)]) for sid in by_id if len(groups.get((sid, lang), [])) > 1}
    original_changed = [{"row_id": r["row_id"], "prompt": r.get("prompt"), "val_prompt": by_id[r["row_id"]]["prompt"]}
                        for r in rows if r.get("target_language_code") == "original" and r.get("row_id") in by_id
                        and (r.get("prompt") or "").strip() != by_id[r["row_id"]]["prompt"].strip()]
    enhanced_differs = Counter(r.get("target_language_code") for r in rows
                               if r.get("enhanced_prompt") is not None
                               and (r.get("enhanced_prompt") or "").strip() != (r.get("prompt") or "").strip())
    translations, blocked = {}, {}
    for lang in TRANSLATED:
        for sid in by_id:
            g = groups.get((sid, lang), [])
            if len(g) == 1:
                translations[(sid, lang)] = g[0].get("prompt")
            elif len(g) > 1:
                blocked[(sid, lang)] = f"duplicate rows for this language ({len(g)})"
    report = {"n_rows": len(rows), "rows_per_language": dict(sorted(codes.items(), key=lambda kv: str(kv[0]))),
              "unknown_rows": unknown, "missing": missing, "duplicates": duplicates,
              "original_prompt_changed": original_changed,
              "enhanced_prompt_differs_from_prompt": dict(sorted(enhanced_differs.items(), key=lambda kv: str(kv[0]))),
              "columns": sorted({k for r in rows for k in r})}
    return report, translations, blocked
