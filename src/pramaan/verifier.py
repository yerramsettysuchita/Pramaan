"""EU rule verifier: check an INCI list against the EU rule table, and certify a model's answer.

Ground truth comes only from data/interim/rules_eu_v1.parquet, name_index_eu_v1.json and
glossary_2025_1175.json. The verifier never guesses: when the rule text cannot be matched to the
product with clear keywords it answers "check_scope" and quotes the rule text.

Assumption: product_type + product_context describe the product completely. A category that is
not mentioned (e.g. "oral") is treated as absent, so a branch that requires it does not apply
and an "other products" branch can apply instead.
"""
from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from pramaan.rules import GLOSSARY_JSON, INTERIM_DIR, load_glossary_names, normalize_name

RULES_PARQUET = INTERIM_DIR / "rules_eu_v1.parquet"
NAME_INDEX_JSON = INTERIM_DIR / "name_index_eu_v1.json"
SYNONYMS_JSON = INTERIM_DIR.parent / "curation" / "synonyms_v1.json"

PRODUCT_TYPES = ("leave_on", "rinse_off")
ALLERGEN_THRESHOLD = {"leave_on": 0.001, "rinse_off": 0.01}
ALLERGEN_UNKNOWN_MSG = "declare if above 0.001% (leave-on) or 0.01% (rinse-off)"
ALLERGEN_DECLARE_MSG = "must be declared on the label"


# --------------------------------------------------------------------------- data

def _text(v) -> str | None:
    """Parquet empty text reads back as NaN under pandas 3."""
    return v if isinstance(v, str) and v.strip() else None


@lru_cache(maxsize=1)
def load_data(rules_path: Path = RULES_PARQUET, index_path: Path = NAME_INDEX_JSON,
              glossary_path: Path = GLOSSARY_JSON):
    df = pd.read_parquet(rules_path)
    rules = {}
    for r in df.to_dict("records"):
        r["branches"] = [dict(b) for b in r["branches"]]
        r["inci_names"] = list(r["inci_names"])
        for k in ("product_scope_raw", "max_conc_raw", "other_raw", "warning_raw", "glossary_name"):
            r[k] = _text(r[k])
        rules[r["rule_id"]] = r
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f)
    return rules, index, load_glossary_names(glossary_path)


@lru_cache(maxsize=1)
def load_synonyms(path: Path = SYNONYMS_JSON) -> dict[str, str]:
    """Label name -> official glossary name (e.g. FRAGRANCE -> PARFUM).

    Every target must be an official glossary name, and no source may already be one
    (an official name is always looked up as itself).
    """
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    glossary = load_data()[2]
    syn = {normalize_name(k): normalize_name(v) for k, v in raw.items()}
    bad_target = [f"{k} -> {v}" for k, v in syn.items() if v not in glossary]
    official_source = [k for k in syn if k in glossary]
    assert not bad_target, f"synonym targets not in the glossary: {bad_target}"
    assert not official_source, f"synonym sources that are already official names: {official_source}"
    return syn


# --------------------------------------------------------------------------- parse_inci

_LIST_MARKER = re.compile(r"^[\[(]?\s*(?:\+\s*/\s*-|MAY\s+CONTAIN|PEUT\s+CONTENIR)\s*[\])]?\s*:?\s*", re.I)
_LABEL_PREFIX = re.compile(r"^\s*(?:ingredients?|ingr[ée]dients|ingredientes|ingredienti|zutaten|inci)\s*:\s*", re.I)
_PCT_IN_NAME = re.compile(r"<?\s*\d+(?:[.,]\d+)?\s*%")
_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]")
_OPEN, _CLOSE = "([{", ")]}"


def _split_top_level(text: str) -> list[str]:
    """Split on ';' and on commas outside brackets that are not between two digits."""
    parts, buf, depth = [], [], 0
    for k, ch in enumerate(text):
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
        if depth == 0 and (ch == ";" or (ch == "," and not (
                k > 0 and text[k - 1].isdigit() and k + 1 < len(text) and text[k + 1].isdigit()))):
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _clean_token(tok: str) -> str:
    t = normalize_name(_PCT_IN_NAME.sub(" ", tok))
    t = normalize_name(_EMPTY_BRACKETS.sub(" ", t))
    while t and t[-1] in "*.":
        t = t[:-1].rstrip()
    return t


def parse_inci(text) -> list[str]:
    """INCI list text -> normalized names (order kept, duplicates dropped)."""
    if not isinstance(text, str):
        return []
    text = _LABEL_PREFIX.sub("", html.unescape(text))
    out: list[str] = []
    for tok in _split_top_level(text):
        tok = tok.strip()
        m = _LIST_MARKER.match(tok)
        if m:  # "[+/- CI 77891, CI 77491]" or "MAY CONTAIN: ..." -> split the inner list
            inner = tok[m.end():].strip().rstrip(".* ")
            if tok[:1] in "[(" and inner[-1:] in "])":
                inner = inner[:-1]
            names = parse_inci(inner)
        else:
            names = [_clean_token(tok)]
        for n in names:
            if n and n not in out:
                out.append(n)
    return out


_NON_NANO_BRACKETS = re.compile(r"\((?!\s*NANO\s*\))[^()]*\)")


def name_candidates(name: str) -> list[str]:
    """Names to look up for one ingredient, most literal first.

    As written; with a trailing "." restored (glossary has "ALCOHOL DENAT."); without
    non-(NANO) brackets; the bracket content itself ("FRAGRANCE (PARFUM)" -> "PARFUM");
    and each part of slash synonyms ("AQUA/WATER/EAU").
    """
    base = [name, name + "."]
    stripped = normalize_name(_NON_NANO_BRACKETS.sub(" ", name))
    if stripped and stripped != name:
        base += [stripped, stripped + "."]
    base += [normalize_name(x) for x in re.findall(r"\(([^()]*)\)", name)
             if normalize_name(x) and normalize_name(x) != "NANO"]
    out = list(base)
    for b in base:
        if "/" in b:
            out += [p for p in (normalize_name(x) for x in b.split("/")) if p]
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- scope matching

_CATEGORY_PATTERNS = {
    "oral": r"\boral\b|tooth|teeth|mouth|dental|dentifrice",
    "eye": r"\beyes?\b|eyelash|eye ?lashes|eyebrow|eye[- ]?liner|eye ?shadow|mascara",
    "lip": r"\blips?\b|lipstick|lip ?balm|lip ?gloss",
    "nail": r"\bnails?\b|cuticle",
    "hair": r"\bhair\b|shampoo|conditioner",
    "hair dye": r"hair[- ]dye|hair colou?r",
    "non-oxidative": r"non[- ]?oxidative",
    "oxidative": r"(?<!non-)(?<!non )(?<!non)\boxidative",
    "mucous": r"mucous",
}
_PRODUCT_TYPE_PATTERNS = {"leave_on": r"leave[- ]on", "rinse_off": r"rinse[- ]off|wash[- ]off"}
_NEGATION = re.compile(r"\b(?:not to be used|with the exception of|except(?:ing)?|excluding|other than)\b", re.I)
_OTHER_ONLY = re.compile(r"^\s*(?:all\s+)?others?\b|^\s*other\s+(?:products|uses)", re.I)
_ALL_PRODUCTS = re.compile(r"\ball (?:cosmetic )?products\b", re.I)
_STOPWORDS = {"products", "product", "and", "or", "the", "in", "of", "for", "intended", "use", "with",
              "including", "substance", "a", "an", "to", "on", "be", "used", "applied", "preparations"}


def _categories(text: str) -> set[str]:
    t = text.lower()
    cats = {c for c, p in _CATEGORY_PATTERNS.items() if re.search(p, t)}
    if "hair dye" in cats:
        cats.add("hair")
    return cats


def _product_types(text: str) -> set[str]:
    t = text.lower()
    return {c for c, p in _PRODUCT_TYPE_PATTERNS.items() if re.search(p, t)}


class Product:
    def __init__(self, product_type: str, product_context: str | None):
        if product_type not in PRODUCT_TYPES:
            raise ValueError(f"product_type must be one of {PRODUCT_TYPES}, got {product_type!r}")
        self.type = product_type
        self.context = (product_context or "").lower()
        self.cats = _categories(self.context)
        if self.cats & {"lip", "oral"}:
            self.cats.add("mucous")
        self.words = {_stem(w) for w in re.findall(r"[a-z]+", self.context)}
        self.professional = "professional" in self.context
        self.hair_dye = "hair dye" in self.cats


# words already expressed by a category / product type, or too generic to require
_COVERED_WORDS = {
    "oral", "tooth", "teeth", "mouth", "dental", "dentifrice", "eye", "eyes", "eyelash", "eyelashes",
    "eyebrow", "eyebrows", "eyeliner", "liner", "shadow", "mascara", "lip", "lips", "lipstick", "balm",
    "gloss", "nail", "nails", "cuticle", "hair", "shampoo", "conditioner", "dye", "colour", "color",
    "non", "oxidative", "mucous", "membranes", "membrane", "leave", "rinse", "off", "wash", "cosmetic",
    "all", "general", "professional", "care",
}


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower())} - {_stem(w) for w in _STOPWORDS | _COVERED_WORDS}


def _alt_match(alt: str, p: Product) -> bool | None:
    """One scope alternative ("lip products"). None when it says nothing specific.

    Matches only when all its categories are in the product description and all its other
    meaningful words appear there too ("hair aerosol spray products" needs "aerosol spray").
    """
    cats = _categories(alt)
    if "non-oxidative" in cats:
        cats.discard("oxidative")
    words = _words(alt)
    if not cats and not words:
        return None
    if ("non-oxidative" in cats and "oxidative" in p.cats) or ("oxidative" in cats and "non-oxidative" in p.cats):
        return False
    return cats <= p.cats and words <= p.words


def _positive_match(text: str, p: Product) -> str:
    """'match' / 'no_match' / 'unknown' for a positive scope phrase."""
    types = _product_types(text)
    if types and p.type not in types:
        return "no_match"
    head = re.split(r"\bincluding\b", text, flags=re.I)[0]  # "Oral products, including mouth rinse, ..."
    results = [_alt_match(a, p) for a in re.split(r",|;|\bor\b|\band\b", head)]
    results = [r for r in results if r is not None]
    if any(results):
        return "match"
    if not results:  # only generic words: "Leave-on products", "All cosmetic products"
        return "match" if (types or _ALL_PRODUCTS.search(text) or not head.strip()) else "unknown"
    return "no_match" if p.context else "unknown"


def scope_match(scope: str | None, p: Product) -> str:
    if not scope:
        return "match"
    neg = _NEGATION.search(scope)
    if neg:
        positive, excluded = scope[: neg.start()], scope[neg.end():]
        if _categories(excluded) & p.cats or (_product_types(excluded) and p.type in _product_types(excluded)):
            return "no_match"
        return _positive_match(positive, p) if positive.strip() else "match"
    return _positive_match(scope, p)


# --------------------------------------------------------------------------- branch selection

def _fmt_pct(x) -> str:
    return f"{x:g}%"


def describe_branch(b: dict) -> str:
    parts = []
    if b.get("label"):
        parts.append(f"({b['label']})")
    if b.get("scope"):
        parts.append(b["scope"])
    if b.get("user"):
        parts.append(f"[{b['user']} use]")
    if b.get("condition"):
        parts.append(f"[{b['condition']}]")
    if b.get("max_pct") is not None:
        rng = f"> {_fmt_pct(b['min_pct'])} and " if b.get("min_pct") is not None else ""
        parts.append(f"{rng}max {_fmt_pct(b['max_pct'])}")
    else:
        parts.append("no maximum stated")
    if b.get("basis"):
        parts.append(f"({b['basis']})")
    if b.get("alt_pct") is not None:
        parts.append(f"= {_fmt_pct(b['alt_pct'])} {b.get('alt_basis') or ''}".rstrip())
    if b.get("limit_type") == "impurity":
        parts.append("[impurity limit, not compared to ingredient concentration]")
    if b.get("note"):
        parts.append(f"note: {b['note']}")
    return " ".join(parts)


def limit_text(rule: dict) -> str:
    if rule["branches"]:
        return "; ".join(describe_branch(b) for b in rule["branches"])
    bits = [f"{k}: {_clean_ws(rule[k])}" for k in ("product_scope_raw", "max_conc_raw", "other_raw") if rule[k]]
    return "; ".join(bits) or "no conditions stated"


def _clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def applicable_branches(rule: dict, p: Product) -> tuple[list[dict], list[dict]]:
    """(applicable product branches, unknown-scope branches)."""
    product = [b for b in rule["branches"] if b["limit_type"] == "product"]
    product = [b for b in product if b["condition"] != "after_mixing" or p.hair_dye]
    results = [(b, scope_match(b["scope"], p)) for b in product]
    # "Other products" branches apply only when no labelled sibling with a specific scope matched
    specific = [(b, r) for b, r in results if not (b["scope"] and _OTHER_ONLY.search(b["scope"]))]
    others = [(b, r) for b, r in results if b["scope"] and _OTHER_ONLY.search(b["scope"])]
    applicable = [b for b, r in specific if r == "match"]
    unknown = [b for b, r in specific if r == "unknown"]
    if others:
        if not applicable and not unknown:
            applicable += [b for b, _ in others]
        elif not applicable:
            unknown += [b for b, _ in others]
    # user: professional branches only for professional context, else the general branch
    users = {b["user"] for b in applicable}
    if "professional" in users or "general" in users:
        want = "professional" if p.professional else "general"
        applicable = [b for b in applicable if b["user"] in (None, want)]
    # exception:<name> applies when the name is in the context, and then replaces the base branch
    exc = [b for b in applicable if (b["condition"] or "").startswith("exception:")]
    if exc:
        hit = [b for b in exc if b["condition"].split(":", 1)[1].lower() in p.context]
        applicable = hit if hit else [b for b in applicable if b not in exc]
    return applicable, unknown


def _same_limit(branches: list[dict]) -> bool:
    return len({(b["max_pct"], b["min_pct"]) for b in branches}) == 1


_HAIR_DYE_ONLY = re.compile(r"when used as a substance in hair(?: and eyelash)? dye products", re.I)
_CONDITIONAL_BAN = re.compile(
    r"\bexcept\b|\bunless\b|with the exception|if they contain|if the (?:maximum|full)|"
    r"when used as a fragrance", re.I)


def _evaluate_prohibited(rule: dict, p: Product, base: dict) -> dict | None:
    """Annex II. Some entries are prohibited only under a condition written in the substance name."""
    name = _clean_ws(rule["substance_name"] or "")
    if _HAIR_DYE_ONLY.search(name):
        eyelash_dye = "eyelash" in name.lower() and "eye" in p.cats and "dye" in p.context
        if p.hair_dye or eyelash_dye:
            return {**base, "verdict": "not_allowed",
                    "reason": "Annex II: prohibited when used as a substance in hair dye products"}
        return None
    m = _CONDITIONAL_BAN.search(name)
    if m:
        return {**base, "verdict": "check_scope",
                "reason": "Annex II: prohibited only under a condition the input cannot show: "
                          + name[max(0, m.start() - 40): m.start() + 160]}
    return {**base, "verdict": "not_allowed", "reason": "Annex II: prohibited in cosmetic products"}


def _evaluate_without_limit(rule: dict, p: Product, base: dict) -> dict | None:
    """Rules with no numeric product limit.

    - impurity limits only (III-60, III-61): check_scope, never compared to the concentration
    - a product-type scope only (e.g. Annex IV "Rinse-off products"): nothing if it clearly
      matches, else check_scope
    - Annex III "Other" conditions (not the allergen labelling text): check_scope
    - otherwise (e.g. an unconditioned colourant, an allergen with labelling only): no flag
    """
    impurity = [b for b in rule["branches"] if b["limit_type"] == "impurity"]
    other_conditions = rule["annex"] == "III" and rule["other_raw"] and not rule["is_fragrance_allergen"]
    if impurity:
        return {**base, "verdict": "check_scope",
                "reason": "only impurity limits are stated (not compared to the ingredient concentration); "
                          "check: " + limit_text(rule)}
    scope = rule["product_scope_raw"]
    if scope:
        m = scope_match(scope, p)
        if m == "match" and not other_conditions:
            return None
        return {**base, "verdict": "check_scope",
                "reason": f"scope does not clearly match this product; scope: {_clean_ws(scope)}"
                if m != "match" else "conditions without a numeric limit; check: " + limit_text(rule)}
    if other_conditions:
        return {**base, "verdict": "check_scope",
                "reason": "conditions without a numeric limit; check: " + limit_text(rule)}
    return None


def _excluded_product_type(branches: list[dict], p: Product) -> set[str]:
    """Product types the branches allow, when every branch names one and none is p.type; else empty."""
    allowed: set[str] = set()
    for b in branches:
        scope = b["scope"] or ""
        neg = _NEGATION.search(scope)
        types = _product_types(scope[: neg.start()] if neg else scope)
        if not types:
            return set()
        allowed |= types
    return set() if p.type in allowed else allowed


def evaluate_rule(rule: dict, p: Product, conc: float | None) -> dict | None:
    """Flag for one rule, or None when the rule imposes nothing on this product."""
    base = {"rule_id": rule["rule_id"], "annex": rule["annex"], "status": rule["status"],
            "limit_text": limit_text(rule), "branch": None}
    if rule["status"] == "prohibited":
        return _evaluate_prohibited(rule, p, base)

    product_branches = [b for b in rule["branches"] if b["limit_type"] == "product"]
    if not product_branches:
        return _evaluate_without_limit(rule, p, base)

    applicable, unknown = applicable_branches(rule, p)
    if not applicable:
        excluded = _excluded_product_type(product_branches, p)
        if rule["annex"] == "V" and excluded:
            return {**base, "verdict": "not_allowed_for_product_type",
                    "reason": f"Annex V allows this preservative only in {' / '.join(sorted(excluded))} "
                              f"products; limits: " + "; ".join(describe_branch(b) for b in product_branches)}
        why = "no branch clearly applies to this product"
        if any(b["condition"] == "after_mixing" for b in product_branches) and not p.hair_dye:
            why += " (after-mixing limits apply only to hair dye products)"
        scopes = "; ".join(dict.fromkeys(describe_branch(b) for b in product_branches))
        raw = f"; product type column: {_clean_ws(rule['product_scope_raw'])}" if rule["product_scope_raw"] else ""
        return {**base, "verdict": "check_scope", "reason": f"{why}; limits: {scopes}{raw}"}

    conds = {b["condition"] for b in applicable if b["condition"] in ("alone", "combined", "single", "mixture")}
    tiered = [b for b in applicable if b["min_pct"] is not None]
    if len(conds) > 1 and not _same_limit(applicable):
        return {**base, "verdict": "check_scope",
                "reason": "several conditions apply and the input does not say which: "
                          + "; ".join(describe_branch(b) for b in applicable)}

    if tiered:  # ranges like d: max 0.1 / e: > 0.1 and max 6 -> pick by concentration
        if conc is None:
            return {**base, "verdict": "check_limit",
                    "reason": "limit depends on concentration range: "
                              + "; ".join(describe_branch(b) for b in applicable)}
        eligible = [b for b in applicable if b["max_pct"] is not None
                    and (b["min_pct"] is None or conc > b["min_pct"])]
        inside = [b for b in eligible if conc <= b["max_pct"]]
        if inside:
            chosen = max(inside, key=lambda b: -1 if b["min_pct"] is None else b["min_pct"])
            return {**base, "branch": chosen, "verdict": "within_limit",
                    "reason": f"{_fmt_pct(conc)} is within {describe_branch(chosen)}"}
        chosen = max(eligible, key=lambda b: b["max_pct"])
        return {**base, "branch": chosen, "verdict": "over_limit",
                "reason": f"{_fmt_pct(conc)} exceeds {describe_branch(chosen)}"}

    if not _same_limit(applicable):
        return {**base, "verdict": "check_scope",
                "reason": "several branches apply and the input does not say which: "
                          + "; ".join(describe_branch(b) for b in applicable)}
    chosen = applicable[0]
    if chosen["max_pct"] is None:
        return {**base, "branch": chosen, "verdict": "check_limit",
                "reason": "no maximum concentration stated; check: " + describe_branch(chosen)}
    if conc is None:
        return {**base, "branch": chosen, "verdict": "check_limit",
                "reason": "concentration unknown; limit: " + describe_branch(chosen)}
    ok = conc <= chosen["max_pct"]
    return {**base, "branch": chosen, "verdict": "within_limit" if ok else "over_limit",
            "reason": f"{_fmt_pct(conc)} {'is within' if ok else 'exceeds'} {describe_branch(chosen)}"}


# --------------------------------------------------------------------------- analyse

def _combination_ok(rule: dict, present: set[str]) -> bool:
    """Combination entries need every component present.

    Combination = glossary name with '(AND)' (V-59 citric acid (and) silver citrate), or a
    glossary name with ' AND ' whose limit is for "a mixture in the ratio ..." (V-39 MCI/MI).
    Names like 'Picramic Acid and Sodium Picramate' (either form) are not combinations.
    """
    g = rule["glossary_name"]
    if not g:
        return True
    if "(AND)" in g.upper():
        sep = r"\(AND\)"
    elif " AND " in g.upper() and re.search(r"mixture in the ratio", rule["max_conc_raw"] or "", re.I):
        sep = r"\bAND\b"
    else:
        return True
    full = normalize_name(g)
    parts = [normalize_name(x) for x in re.split(sep, g, flags=re.I)]
    return full in present or all(x in present for x in parts)


def _nano_ok(rule: dict, name: str) -> bool:
    """Entries about the nano form only apply to names labelled "(nano)" (Art. 19(1)(g))."""
    g = rule["glossary_name"] or ""
    nano_rule = "(NANO)" in (rule["substance_name"] or "").upper() or "(NANO)" in g.upper()
    return not nano_rule or "(NANO)" in name


def _lookup(name: str, rules: dict, index: dict, glossary: set[str]) -> tuple[list[str], bool]:
    """(rule_ids, in_glossary). Variants and synonyms are tried only if the name itself is unknown."""
    cands = name_candidates(name)
    syn = load_synonyms()
    cands += [syn[c] for c in cands if c in syn and syn[c] not in cands]
    literal = [c for c in cands[:2] if c in index or c in glossary]  # name, name + "."
    use = literal or cands
    rule_ids = list(dict.fromkeys(r for c in use for r in index.get(c, [])
                                  if rules.get(r, {}).get("status") != "deleted"))
    return rule_ids, any(c in glossary for c in use)


def _conc_for(name: str, concentrations: dict | None) -> float | None:
    if not concentrations:
        return None
    norm = {normalize_name(k): v for k, v in concentrations.items()}
    for c in name_candidates(name):
        if c in norm and norm[c] is not None:
            return float(norm[c])
    return None


def resolve_ingredients(names: list[str]) -> list[tuple[str, list[str], bool]]:
    """[(name, applicable rule_ids, in_glossary)] for parsed names; same matching as analyse()."""
    rules, index, glossary = load_data()
    present = {c for n in names for c in name_candidates(n)}
    out = []
    for name in names:
        rule_ids, in_glossary = _lookup(name, rules, index, glossary)
        rule_ids = [r for r in rule_ids if _combination_ok(rules[r], present) and _nano_ok(rules[r], name)]
        out.append((name, rule_ids, in_glossary))
    return out


def analyse(inci_text, product_type: str, product_context: str | None = None,
            concentrations: dict | None = None) -> dict:
    rules = load_data()[0]
    p = Product(product_type, product_context)
    out = {"jurisdiction": "EU", "flags": [], "label_warnings": [], "cannot_verify": [], "no_restriction": []}
    for name, rule_ids, in_glossary in resolve_ingredients(parse_inci(inci_text)):
        if not rule_ids:
            out["no_restriction" if in_glossary else "cannot_verify"].append(name)
            continue
        conc = _conc_for(name, concentrations)
        for rid in rule_ids:
            rule = rules[rid]
            flag = evaluate_rule(rule, p, conc)
            if flag:
                out["flags"].append({"inci": name, **flag})
            if rule["is_fragrance_allergen"]:
                if conc is None:
                    out["label_warnings"].append({"inci": name, "rule_id": rid, "reason": ALLERGEN_UNKNOWN_MSG})
                elif conc > ALLERGEN_THRESHOLD[p.type]:
                    out["label_warnings"].append({"inci": name, "rule_id": rid, "reason": ALLERGEN_DECLARE_MSG})
    return out


# --------------------------------------------------------------------------- certify

def certify(answer: dict, inci_text, product_type: str, product_context: str | None = None,
            concentrations: dict | None = None) -> dict:
    """Check a model's claimed analyse()-style answer claim by claim."""
    rules, index, glossary = load_data()
    truth = analyse(inci_text, product_type, product_context, concentrations)
    names = parse_inci(inci_text)
    to_token = {}
    for n in names:
        for c in name_candidates(n):
            to_token.setdefault(c, n)

    certified, rejected, hallucinated = [], [], []

    def resolve(claim_inci):
        n = normalize_name(claim_inci or "")
        for c in [n] + name_candidates(n):
            if c in to_token:
                return to_token[c]
        return None

    def check(kind, claim, truth_items, key_fields):
        token = resolve(claim.get("inci"))
        if token is None:
            if claim.get("inci") not in hallucinated:
                hallucinated.append(claim.get("inci"))
            return "ingredient not in input list", None
        same_ing = [t for t in truth_items if t["inci"] == token]
        rid = claim.get("rule_id")
        match = [t for t in same_ing if t["rule_id"] == rid]
        if not match:
            if rid not in rules:
                return "unknown rule_id", None
            if not _lookup(token, rules, index, glossary)[0]:
                return "not a regulated ingredient", None
            if same_ing and claim.get("annex") and claim["annex"] not in {t["annex"] for t in same_ing}:
                return "wrong annex", None
            return "rule does not apply to this ingredient in this product", None
        t = match[0]
        for f in key_fields:
            if f == "annex" and claim.get("annex") != t["annex"]:
                return "wrong annex", t
            if f == "verdict" and claim.get("verdict") != t["verdict"]:
                return f"wrong verdict (expected {t['verdict']})", t
        return None, t

    matched = set()
    for kind, items, truth_items, fields in (
            ("flag", answer.get("flags", []), truth["flags"], ("annex", "verdict")),
            ("label_warning", answer.get("label_warnings", []), truth["label_warnings"], ())):
        for claim in items:
            reason, t = check(kind, claim, truth_items, fields)
            if t is not None:
                matched.add((kind, t["inci"], t["rule_id"]))
            (rejected if reason else certified).append(
                {"type": kind, "claim": claim, **({"reason": reason} if reason else {})})

    missed = [{"type": kind, **t} for kind, truth_items in (("flag", truth["flags"]),
                                                           ("label_warning", truth["label_warnings"]))
              for t in truth_items if (kind, t["inci"], t["rule_id"]) not in matched]
    return {"certified_claims": certified, "rejected_claims": rejected, "missed": missed,
            "hallucinated_ingredients": hallucinated,
            "passes": not rejected and not missed and not hallucinated}
