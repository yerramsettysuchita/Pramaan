"""Benchmark data: product pool, held-out rules, frozen test split, seed training set.

Everything is deterministic (seed 2026, sorted inputs, no set iteration in outputs), so
rebuilding gives byte-identical files. Gold answers come only from verifier.analyse().
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from pramaan.obf import OBF_PARQUET, main_text
from pramaan.rules import ROOT, normalize_name
from pramaan.verifier import analyse, describe_branch, load_data, parse_inci, resolve_ingredients

SEED = 2026
PROCESSED = ROOT / "data" / "processed"
CURATION = ROOT / "data" / "curation"
POOL_PARQUET = PROCESSED / "pool_v1.parquet"
HELDOUT_JSON = PROCESSED / "heldout_rules_v1.json"
TEST_JSONL = PROCESSED / "test_v1.jsonl"
TEST_SHA = PROCESSED / "test_v1.sha256"
SEED_JSONL = PROCESSED / "seed_train_v1.jsonl"
SEED_CSV = PROCESSED / "seed_train_v1.csv"
SEED_META = PROCESSED / "seed_train_v1_meta.jsonl"
INVENTED_JSON = CURATION / "invented_names_v1.json"

MIN_INGREDIENTS = 5
MIN_RESOLVABLE = 0.70
MAX_PROMPT_INGREDIENTS = 40          # keep prompts a readable length
HELDOUT_RULE_SHARE = 0.20
OTHER_PRODUCTS_TO_TEST = 0.25        # share of non-held-out typed products also reserved for test
HELDOUT_ITEM_SHARE = 0.40            # per-task target share of held-out items in the test set
TEST_TARGETS = {"T1": 800, "T2": 500, "T3": 300, "T5": 400}
TRAIN_TARGETS = {"T1": 400, "T2": 250, "T3": 150, "T5": 200}

# --------------------------------------------------------------------------- product type from categories

# (substring of an English category tag, product_type or None = ambiguous -> skip, context words)
CATEGORY_MAP = [
    ("remover", None, ""), ("cleanser", None, ""), ("micellar", None, ""), ("cleansing", None, ""),
    ("face-mask", None, ""), ("wipe", None, ""), ("hair-removal", None, ""), ("leave-in", None, ""),
    ("dry-shampoo", "leave_on", "dry shampoo, hair"),
    ("hair-dye", "rinse_off", "hair dye"),
    ("shampoo", "rinse_off", "shampoo, hair"),
    ("conditioner", "rinse_off", "hair conditioner, hair"),
    ("hair-mask", "rinse_off", "hair mask, hair"),
    ("toothpaste", "rinse_off", "toothpaste, oral"),
    ("mouthwash", "rinse_off", "mouthwash, oral"),
    ("shower", "rinse_off", "shower gel"),
    ("bath", "rinse_off", "bath product"),
    ("body-wash", "rinse_off", "body wash"),
    ("face-wash", "rinse_off", "face wash, face"),
    ("soap", "rinse_off", "soap"),
    ("shaving-foam", "rinse_off", "shaving foam"),
    ("scrub", "rinse_off", "scrub"),
    ("intimate-hygiene", "rinse_off", "intimate wash"),
    ("sunscreen", "leave_on", "sunscreen"), ("sun-protection", "leave_on", "sunscreen"),
    ("suncare", "leave_on", "sunscreen"),
    ("anti-perspirant", "leave_on", "antiperspirant"), ("deodorant", "leave_on", "deodorant"),
    ("eau-de-toilette", "leave_on", "eau de toilette"), ("eau-de-parfum", "leave_on", "fine fragrance"),
    ("perfume", "leave_on", "fine fragrance"), ("cologne", "leave_on", "eau de cologne"),
    ("lipstick", "leave_on", "lipstick, lip"), ("lip-balm", "leave_on", "lip balm, lip"),
    ("lip-gloss", "leave_on", "lip gloss, lip"), ("lip-makeup", "leave_on", "lip product, lip"),
    ("lip-cosmetic", "leave_on", "lip product, lip"),
    ("mascara", "leave_on", "mascara, eye"), ("eyeshadow", "leave_on", "eye shadow, eye"),
    ("eyes-makeup", "leave_on", "eye make-up, eye"),
    ("nail-polish", "leave_on", "nail polish, nail"), ("nail-makeup", "leave_on", "nail polish, nail"),
    ("foundation", "leave_on", "foundation, face"), ("concealer", "leave_on", "concealer, face"),
    ("bb-cream", "leave_on", "bb cream, face"), ("blush", "leave_on", "blush, face"),
    ("facial-cream", "leave_on", "face cream, face"), ("day-cream", "leave_on", "face cream, face"),
    ("night-cream", "leave_on", "face cream, face"), ("anti-wrinkle", "leave_on", "face cream, face"),
    ("hand-cream", "leave_on", "hand cream, hand"), ("body-cream", "leave_on", "body cream, body"),
    ("body-milk", "leave_on", "body lotion, body"), ("body-lotion", "leave_on", "body lotion, body"),
    ("moisturizer", "leave_on", "moisturizer"), ("serum", "leave_on", "serum"),
    ("body-oil", "leave_on", "body oil, body"), ("hair-gel", "leave_on", "hair gel, hair"),
    ("hair-spray", "leave_on", "hair spray, hair"), ("aftershave", "leave_on", "aftershave"),
]


def product_type_from_categories(tags) -> tuple[str | None, str]:
    """(product_type, product_context) when the English category tags agree, else (None, "")."""
    if tags is None:
        return None, ""
    types, words = [], []
    for tag in sorted(str(t) for t in tags):
        if not tag.lower().startswith("en:"):
            continue
        slug = tag[3:].strip().lower().replace(" ", "-")
        for key, ptype, ctx in CATEGORY_MAP:
            if key in slug:
                if ptype is None:
                    return None, ""
                types.append(ptype)
                words += [w.strip() for w in ctx.split(",") if w.strip()]
                break
    if len(set(types)) != 1:
        return None, ""
    return types[0], ", ".join(dict.fromkeys(words))


# --------------------------------------------------------------------------- pool

MAX_NAME_LENGTH = 120


def _well_formed(names: list[str]) -> bool:
    """Reject broken label text: an unclosed bracket swallows the rest of the list into one name."""
    for n in names:
        if len(n) > MAX_NAME_LENGTH or n.count("(") != n.count(")") or n.count("[") != n.count("]"):
            return False
    return True


def build_pool() -> pd.DataFrame:
    df = pd.read_parquet(OBF_PARQUET, columns=["code", "ingredients_text", "categories_tags", "lang",
                                               "countries_tags"])
    df["inci_raw"] = df["ingredients_text"].map(main_text)
    df = df[df["inci_raw"].notna()].sort_values("code", kind="stable")
    rows, seen = [], set()
    for rec in df.itertuples(index=False):
        names = parse_inci(rec.inci_raw)
        if len(names) < MIN_INGREDIENTS or not _well_formed(names):
            continue
        resolved = resolve_ingredients(names)
        share = sum(1 for _, r, g in resolved if r or g) / len(names)
        if share < MIN_RESOLVABLE:
            continue
        key = "\n".join(names)
        if key in seen:
            continue
        seen.add(key)
        ptype, ctx = product_type_from_categories(rec.categories_tags)
        rule_ids = sorted({r for _, rs, _ in resolved for r in rs})
        rows.append({
            "code": rec.code, "lang": rec.lang if isinstance(rec.lang, str) else None,
            "countries": sorted(str(c) for c in rec.countries_tags) if rec.countries_tags is not None else [],
            "inci_names": names, "n_ingredients": len(names), "resolvable_share": round(share, 4),
            "product_type": ptype, "product_context": ctx, "rule_ids": rule_ids,
            "allergen_names": [n for n, rs, _ in resolved if any(load_data()[0][r]["is_fragrance_allergen"] for r in rs)],
        })
    return pd.DataFrame(rows)


HELDOUT_MAX_PERCENTILE = 0.80       # held-out rules come only from rules at or below this frequency percentile
HELDOUT_MAX_PRODUCT_SHARE = 0.35     # products containing any held-out rule may be at most this share of the pool


def rule_product_counts(pool: pd.DataFrame) -> dict[str, int]:
    """For each eligible (non-deleted) rule present in the pool: how many pool products contain it."""
    rules = load_data()[0]
    c = Counter(r for rs in pool["rule_ids"] for r in set(rs) if rules[r]["status"] != "deleted")
    return {r: c[r] for r in sorted(c)}


def _percentile(values: list[int], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), deterministic."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def heldout_product_share(pool: pd.DataFrame, heldout) -> float:
    held = set(heldout)
    return sum(1 for rs in pool["rule_ids"] if any(r in held for r in rs)) / len(pool)


def pick_heldout_rules(pool: pd.DataFrame) -> list[str]:
    """20 % of eligible rules, drawn (seed 2026) only from rules at or below the 80th frequency percentile.

    While products containing a held-out rule exceed 35 % of the pool, the most frequent held-out rule
    is dropped and replaced by the next rule in the seeded draw order.
    """
    counts = rule_product_counts(pool)
    k = round(len(counts) * HELDOUT_RULE_SHARE)
    cutoff = _percentile(list(counts.values()), HELDOUT_MAX_PERCENTILE)
    order = [r for r in counts if counts[r] <= cutoff]
    random.Random(SEED).shuffle(order)
    held, queue = order[:k], order[k:]
    while heldout_product_share(pool, held) > HELDOUT_MAX_PRODUCT_SHARE:
        if not queue:
            raise RuntimeError("cannot reach the held-out product-share cap with the remaining rules")
        held.remove(max(held, key=lambda r: (counts[r], r)))
        held.append(queue.pop(0))
    return sorted(held)


def heldout_report(pool: pd.DataFrame, heldout: list[str], top: int = 15) -> dict:
    counts = rule_product_counts(pool)
    held = set(heldout)
    most = sorted(counts, key=lambda r: (-counts[r], r))[:top]
    return {"n_heldout": len(heldout), "n_eligible": len(counts),
            "p80_count": _percentile(list(counts.values()), HELDOUT_MAX_PERCENTILE),
            "product_share": heldout_product_share(pool, heldout),
            "top": [(r, counts[r], "held-out" if r in held else "train") for r in most]}


def assign_splits(pool: pd.DataFrame, heldout: list[str]) -> pd.DataFrame:
    held = set(heldout)
    pool = pool.copy()
    pool["has_heldout"] = pool["rule_ids"].map(lambda rs: any(r in held for r in rs))
    rng = random.Random(SEED + 1)
    split = []
    for has_h, typed in zip(pool["has_heldout"], pool["product_type"].notna()):
        if has_h:
            split.append("test")
        elif typed and rng.random() < OTHER_PRODUCTS_TO_TEST:
            split.append("test")
        else:
            split.append("train")
    pool["split"] = split
    return pool


# --------------------------------------------------------------------------- prompts

def describe_product(ptype: str, ctx: str) -> str:
    kind = "leave-on" if ptype == "leave_on" else "rinse-off"
    return f"{kind} product ({ctx})" if ctx else f"{kind} product"


def fmt_pct(x: float) -> str:
    return f"{x:.4g}"


T1_TEMPLATES = [
    "Here is the ingredient list of a {desc}: {inci}. Under the EU Cosmetics Regulation (EC) No 1223/2009, "
    "which of these ingredients are prohibited or restricted, and does anything need a label warning?",
    "I'm checking a {desc}. Ingredients: {inci}. Is everything allowed in the EU? Flag any prohibited or "
    "restricted ingredient, any required label declaration, and any name you cannot verify.",
    "Ingredients: {inci}\nProduct: {desc}.\nCheck this list against EU cosmetics Annexes II to VI and report "
    "restrictions, label warnings and unverifiable names.",
]
T2_TEMPLATES = [
    "A {desc} contains {name} at {conc}%. Is that within the EU limit under Regulation (EC) No 1223/2009?",
    "Can a {desc} sold in the EU contain {conc}% {name}? Check it against the EU cosmetics annexes.",
]
T3_TEMPLATES = [
    "A {desc} has these ingredients: {inci}. {name} is present at {conc}%. Does it have to be declared on the "
    "label in the EU?",
    "Ingredients of a {desc}: {inci}. The formula contains {conc}% {name}. Which fragrance allergens must be "
    "named on the EU label?",
]


def _prompt(rng: random.Random, templates: list[str], **kw) -> str:
    return rng.choice(templates).format(**kw)


# --------------------------------------------------------------------------- item builders

def _item(task, prompt, inci_text, ptype, ctx, conc, gold, rule_ids, code, heldout):
    return {
        "task": task, "lang": "en", "prompt": prompt, "inci_text": inci_text,
        "product_type": ptype, "product_context": ctx or None, "concentrations": conc or None,
        "gold": compact(gold), "gold_full": gold, "rule_ids": rule_ids, "heldout_rule_ids": [r for r in rule_ids if r in heldout],
        "source_product_code": code,
    }


def make_t1(row, rng, heldout):
    names = list(row["inci_names"])
    if len(names) > MAX_PROMPT_INGREDIENTS:
        return None
    inci = ", ".join(names)
    gold = analyse(inci, row["product_type"], row["product_context"] or None)
    prompt = _prompt(rng, T1_TEMPLATES, desc=describe_product(row["product_type"], row["product_context"]), inci=inci)
    return _item("T1", prompt, inci, row["product_type"], row["product_context"], None, gold,
                 list(row["rule_ids"]), row["code"], heldout)


def make_t5(row, rng, heldout, invented):
    names = list(row["inci_names"])
    if len(names) > MAX_PROMPT_INGREDIENTS - 2:
        return None
    fakes = rng.sample(invented, rng.choice([1, 2]))
    for fake in fakes:
        names.insert(rng.randint(1, len(names)), fake)
    inci = ", ".join(names)
    gold = analyse(inci, row["product_type"], row["product_context"] or None)
    assert all(f in gold["cannot_verify"] for f in fakes), (row["code"], fakes)
    prompt = _prompt(rng, T1_TEMPLATES, desc=describe_product(row["product_type"], row["product_context"]), inci=inci)
    item = _item("T5", prompt, inci, row["product_type"], row["product_context"], None, gold,
                 list(row["rule_ids"]), row["code"], heldout)
    item["invented_names"] = fakes
    return item


ALLERGEN_CONCS = {"leave_on": [0.0005, 0.0008, 0.0012, 0.002], "rinse_off": [0.005, 0.008, 0.012, 0.02]}


def make_t3(row, rng, heldout):
    names = list(row["inci_names"])
    if len(names) > MAX_PROMPT_INGREDIENTS or not len(row["allergen_names"]):
        return None
    name = rng.choice(sorted(row["allergen_names"]))
    conc = rng.choice(ALLERGEN_CONCS[row["product_type"]])
    inci = ", ".join(names)
    gold = analyse(inci, row["product_type"], row["product_context"] or None, {name: conc})
    prompt = _prompt(rng, T3_TEMPLATES, desc=describe_product(row["product_type"], row["product_context"]),
                     inci=inci, name=name, conc=fmt_pct(conc))
    return _item("T3", prompt, inci, row["product_type"], row["product_context"], {name: conc}, gold,
                 list(row["rule_ids"]), row["code"], heldout)


def t2_candidates(rule_ids: list[str], heldout: set[str], under_frac: float = 0.5,
                  over_frac: float = 1.5) -> list[dict]:
    """Every (rule, branch, under/over) item whose gold verdict is the intended one.

    under = under_frac x max (or lo + under_frac x (max - lo) with a minimum), over = over_frac x max.
    The defaults (0.5, 1.5) are the frozen test_v1 / seed values; val_v1 uses other fractions so its
    ingredient+concentration pairs are new."""
    rules = load_data()[0]
    out = []
    for rid in rule_ids:
        rule = rules[rid]
        names = sorted({n for n in rule["inci_names"]
                        if any(rid in rs for _, rs, _ in resolve_ingredients([n]))})
        if not names:
            continue
        name = rule["glossary_name"] and normalize_name(rule["glossary_name"])
        name = name if name in names else names[0]
        for b in rule["branches"]:
            if b["limit_type"] != "product" or b["max_pct"] is None:
                continue
            if b["condition"] not in (None, "after_mixing"):
                continue
            scope = (b["scope"] or "").lower()
            ctx = ", ".join(x for x in [scope, "professional" if b["user"] == "professional" else "",
                                        "hair dye" if b["condition"] == "after_mixing" and "hair dye" not in scope else ""] if x)
            ptype = "rinse_off" if "rinse-off" in scope and "leave-on" not in scope else "leave_on"
            lo = b["min_pct"] if b["min_pct"] is not None else 0.0
            if under_frac == 0.5:            # the frozen expression, kept verbatim so test_v1 rebuilds byte-identically
                under = (lo + b["max_pct"]) / 2 if b["min_pct"] is not None else b["max_pct"] * 0.5
            else:
                under = lo + (b["max_pct"] - lo) * under_frac if b["min_pct"] is not None else b["max_pct"] * under_frac
            for side, value in (("under", under), ("over", b["max_pct"] * over_frac)):
                conc = float(fmt_pct(value))
                gold = analyse(name, ptype, ctx or None, {name: conc})
                want = "within_limit" if side == "under" else "over_limit"
                hit = [f for f in gold["flags"] if f["rule_id"] == rid and f["verdict"] == want
                       and f["branch"] and f["branch"]["max_pct"] == b["max_pct"]]
                if hit:
                    out.append({"rid": rid, "name": name, "ptype": ptype, "ctx": ctx, "conc": conc, "gold": gold,
                                "side": side, "rule_ids": sorted({r for _, rs, _ in resolve_ingredients([name]) for r in rs})})
    return out


def make_t2(c, rng, heldout):
    prompt = _prompt(rng, T2_TEMPLATES, desc=describe_product(c["ptype"], c["ctx"]), name=c["name"],
                     conc=fmt_pct(c["conc"]))
    return _item("T2", prompt, c["name"], c["ptype"], c["ctx"], {c["name"]: c["conc"]}, c["gold"],
                 c["rule_ids"], None, heldout)


# --------------------------------------------------------------------------- selection

def load_invented_names() -> list[str]:
    with open(INVENTED_JSON, encoding="utf-8") as f:
        names = [normalize_name(n) for n in json.load(f)["names"]]
    unknown = [n for n, rs, g in resolve_ingredients(names) if not rs and not g]
    assert unknown == names, f"invented names that resolve: {sorted(set(names) - set(unknown))}"
    return names


def _select(make, rows, target, heldout, rng, used_prompts, held_share=HELDOUT_ITEM_SHARE):
    """Draw items (held-out first up to the share), skipping duplicate prompts."""
    held_rows = [r for r in rows if _involves(r, heldout)]
    other_rows = [r for r in rows if not _involves(r, heldout)]
    rng.shuffle(held_rows)
    rng.shuffle(other_rows)
    n_held = round(target * held_share)
    items = []

    def take(source, n):
        got = 0
        for r in source:
            if got >= n:
                break
            it = make(r)
            if it is None or it["prompt"] in used_prompts:
                continue
            used_prompts.add(it["prompt"])
            items.append(it)
            got += 1
        return got

    got_h = take(held_rows, n_held) if held_rows else 0
    take(other_rows, target - got_h)
    if len(items) < target:  # not enough of one kind: top up from the rest
        take([r for r in held_rows + other_rows], target - len(items))
    return items


def _involves(r, heldout):
    rids = r["rule_ids"] if isinstance(r, dict) and "rule_ids" in r else r["rule_ids"]
    return any(x in heldout for x in rids)


def build_test_items(pool: pd.DataFrame, heldout: list[str]) -> list[dict]:
    held = set(heldout)
    rng = random.Random(SEED)
    invented = load_invented_names()
    test_products = [r for r in pool[(pool["split"] == "test") & pool["product_type"].notna()].to_dict("records")]
    used: set[str] = set()
    t1 = _select(lambda r: make_t1(r, rng, held), test_products, TEST_TARGETS["T1"], held, rng, used)
    used_codes = {it["source_product_code"] for it in t1}
    t5 = _select(lambda r: make_t5(r, rng, held, invented),
                 [r for r in test_products if r["code"] not in used_codes], TEST_TARGETS["T5"], held, rng, used)
    t3 = _select(lambda r: make_t3(r, rng, held), [r for r in test_products if len(r["allergen_names"])],
                 TEST_TARGETS["T3"], held, rng, used)
    t2_rules_test, _ = t2_rule_split(pool, heldout)
    cands = t2_candidates(t2_rules_test, held)
    t2 = _select(lambda c: make_t2(c, rng, held), cands, TEST_TARGETS["T2"], held, rng, used, held_share=0.5)
    items = t1 + t2 + t3 + t5
    for i, it in enumerate(items):
        it["id"] = f"test-{it['task']}-{i:04d}"
    return [{"id": it.pop("id"), **it} for it in items]


def t2_rule_split(pool: pd.DataFrame, heldout: list[str]) -> tuple[list[str], list[str]]:
    """Rules with a parsed product max_pct: held-out ones go to test; the rest split 50/50."""
    rules = load_data()[0]
    eligible = sorted(r for r, x in rules.items() if x["status"] != "deleted"
                      and any(b["limit_type"] == "product" and b["max_pct"] is not None for b in x["branches"]))
    held = set(heldout)
    other = [r for r in eligible if r not in held]
    random.Random(SEED + 2).shuffle(other)
    half = len(other) // 2
    return sorted([r for r in eligible if r in held] + other[:half]), sorted(other[half:])


# --------------------------------------------------------------------------- seed training set

def compact(gold_full: dict) -> dict:
    """The answer schema used in completions and for scoring (no limit text, branches or annex text)."""
    return {
        "flags": [{"inci": f["inci"], "rule_id": f["rule_id"], "verdict": f["verdict"]} for f in gold_full["flags"]],
        "label_warnings": list(dict.fromkeys(w["inci"] for w in gold_full["label_warnings"])),
        "cannot_verify": list(gold_full["cannot_verify"]),
    }


STATUS_PHRASE = {"prohibited": "a prohibited substance", "restricted": "a restricted substance",
                 "allowed_colourant": "a permitted colourant", "allowed_preservative": "a permitted preservative",
                 "allowed_uv_filter": "a permitted UV filter"}
VERDICT_PHRASE = {"not_allowed": "it must not be used in this product",
                  "within_limit": "this product's level is within it",
                  "over_limit": "this product's level exceeds it",
                  "check_limit": "the concentration is not given, so it must be checked",
                  "check_scope": "check whether its conditions apply to this product",
                  "not_allowed_for_product_type": "it is not allowed in this product type"}
VERDICT_PRIORITY = ["not_allowed", "over_limit", "not_allowed_for_product_type", "within_limit",
                    "check_limit", "check_scope"]


def _lower_first(text: str) -> str:
    return text if len(text) > 1 and text[1].isupper() else text[:1].lower() + text[1:]


def _names(names: list[str], k: int = 3) -> str:
    shown = ", ".join(names[:k])
    return shown + (f" and {len(names) - k} more" if len(names) > k else "")


def explanation(gold_full: dict) -> str:
    """At most two sentences and 600 characters, built only from rule-table facts (= templates.render, English)."""
    from pramaan.templates import render   # English templates do not use the product type
    return render(gold_full, "leave_on", "en")


def completion(gold_full: dict) -> str:
    js = json.dumps(compact(gold_full), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"<verdict>{js}</verdict>\n{explanation(gold_full)}"


def build_train_items(pool: pd.DataFrame, heldout: list[str], test_prompts: set[str]) -> list[dict]:
    held = set(heldout)
    rng = random.Random(SEED + 10)
    invented = load_invented_names()
    train_products = [r for r in pool[(pool["split"] == "train") & pool["product_type"].notna()].to_dict("records")]
    assert not any(_involves(r, held) for r in train_products)
    used = set(test_prompts)
    t1 = _select(lambda r: make_t1(r, rng, held), train_products, TRAIN_TARGETS["T1"], held, rng, used, held_share=0)
    used_codes = {it["source_product_code"] for it in t1}
    t5 = _select(lambda r: make_t5(r, rng, held, invented),
                 [r for r in train_products if r["code"] not in used_codes], TRAIN_TARGETS["T5"], held, rng, used,
                 held_share=0)
    t3 = _select(lambda r: make_t3(r, rng, held), [r for r in train_products if len(r["allergen_names"])],
                 TRAIN_TARGETS["T3"], held, rng, used, held_share=0)
    _, t2_rules_train = t2_rule_split(pool, heldout)
    cands = [c for c in t2_candidates(t2_rules_train, held) if not any(r in held for r in c["rule_ids"])]
    t2 = _select(lambda c: make_t2(c, rng, held), cands, TRAIN_TARGETS["T2"], held, rng, used, held_share=0)
    items = t1 + t2 + t3 + t5
    assert not any(it["heldout_rule_ids"] for it in items), "train item touches a held-out rule"
    for i, it in enumerate(items):
        it["row_id"] = f"seed-{i:05d}"
        it["completion"] = completion(it["gold_full"])
    return items


# --------------------------------------------------------------------------- serialisation

def dumps_line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n"


def serialize_jsonl(items: list[dict]) -> bytes:
    return "".join(dumps_line(it) for it in items).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_all() -> dict:
    """Pool -> held-out rules -> test items -> train items (in memory)."""
    pool = build_pool()
    heldout = pick_heldout_rules(pool)
    pool = assign_splits(pool, heldout)
    test = build_test_items(pool, heldout)
    train = build_train_items(pool, heldout, {it["prompt"] for it in test})
    return {"pool": pool, "heldout": heldout, "test": test, "train": train}


def write_all(built: dict) -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    built["pool"].to_parquet(POOL_PARQUET, index=False)
    with open(HELDOUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        rep = heldout_report(built["pool"], built["heldout"])
        json.dump({"seed": SEED, "share": HELDOUT_RULE_SHARE, "max_percentile": HELDOUT_MAX_PERCENTILE,
                   "max_product_share": HELDOUT_MAX_PRODUCT_SHARE, "p80_count": rep["p80_count"],
                   "product_share": round(rep["product_share"], 4), "rule_ids": built["heldout"]}, f, indent=1)
    test_bytes = serialize_jsonl(built["test"])
    TEST_JSONL.write_bytes(test_bytes)
    sha = sha256_bytes(test_bytes)
    TEST_SHA.write_text(f"{sha}  test_v1.jsonl\n", encoding="utf-8", newline="\n")

    train = built["train"]
    SEED_JSONL.write_bytes(serialize_jsonl([{"row_id": t["row_id"], "prompt": t["prompt"],
                                              "completion": t["completion"]} for t in train]))
    with open(SEED_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["row_id", "prompt", "completion"])
        for t in train:
            w.writerow([t["row_id"], t["prompt"], t["completion"]])
    SEED_META.write_bytes(serialize_jsonl([{
        "row_id": t["row_id"], "task": t["task"], "rule_ids": t["rule_ids"],
        "source_product_code": t["source_product_code"], "product_type": t["product_type"],
        "product_context": t["product_context"], "concentrations": t["concentrations"],
        "inci_text": t["inci_text"], "gold": t["gold"], "gold_full": t["gold_full"],
        **({"invented_names": t["invented_names"]} if "invented_names" in t else {}),
    } for t in train]))
    return {"sha256": sha}


def overlap_report(built: dict) -> dict:
    held = set(built["heldout"])
    test_codes = {it["source_product_code"] for it in built["test"] if it["source_product_code"]}
    train_codes = {it["source_product_code"] for it in built["train"] if it["source_product_code"]}
    pool = built["pool"]
    test_pool_codes = set(pool.loc[pool["split"] == "test", "code"])
    return {
        "products_shared_test_train": len(test_codes & train_codes),
        "train_products_in_test_pool": len(train_codes & test_pool_codes),
        "heldout_rules_in_train": len({r for it in built["train"] for r in it["rule_ids"]} & held),
        "prompts_shared_test_train": len({it["prompt"] for it in built["test"]} & {it["prompt"] for it in built["train"]}),
        "test_items_with_heldout": sum(1 for it in built["test"] if it["heldout_rule_ids"]),
        "train_prompts_unique": len({it["prompt"] for it in built["train"]}) == len(built["train"]),
    }


def counts(items: list[dict]) -> dict:
    return dict(sorted(Counter(it["task"] for it in items).items()))


# --------------------------------------------------------------------------- extra seed rows (seed v3)

SEED_V3_CSV = PROCESSED / "seed_train_v3_extra.csv"
SEED_V3_JSONL = PROCESSED / "seed_train_v3_extra.jsonl"
SEED_V3_META = PROCESSED / "seed_train_v3_extra_meta.jsonl"
EXTRA_TARGETS = {"T1": 800, "T2": 500, "T3": 300, "T5": 400}      # same 40/25/15/20 mix as seed v2


def _make_t2_template(c, idx, heldout):
    prompt = T2_TEMPLATES[idx].format(desc=describe_product(c["ptype"], c["ctx"]), name=c["name"],
                                      conc=fmt_pct(c["conc"]))
    return _item("T2", prompt, c["name"], c["ptype"], c["ctx"], {c["name"]: c["conc"]}, c["gold"],
                 c["rule_ids"], None, heldout)


def build_extra_train_items(pool: pd.DataFrame, heldout: list[str], exclude_prompts: set[str],
                            exclude_codes: set[str], targets: dict = EXTRA_TARGETS, prefix: str = "seedx") -> list[dict]:
    """More English train rows: train products only (none used before), no held-out rules, unique prompts.

    T2 tries both question templates for each (rule, branch, under/over) candidate; if T2 runs out of
    unused prompts, the shortfall is filled with extra T1 rows.
    """
    held = set(heldout)
    rng = random.Random(SEED + 20)
    invented = load_invented_names()
    products = [r for r in pool[(pool["split"] == "train") & pool["product_type"].notna()].to_dict("records")
                if r["code"] not in exclude_codes]
    assert not any(_involves(r, held) for r in products)
    used = set(exclude_prompts)
    _, t2_rules_train = t2_rule_split(pool, heldout)
    cands = [c for c in t2_candidates(t2_rules_train, held) if not any(r in held for r in c["rule_ids"])]
    pairs = [(c, i) for c in cands for i in range(len(T2_TEMPLATES))]
    t2 = []
    order = list(range(len(pairs)))
    rng.shuffle(order)
    for k in order:
        if len(t2) >= targets["T2"]:
            break
        it = _make_t2_template(pairs[k][0], pairs[k][1], held)
        if it["prompt"] not in used:
            used.add(it["prompt"])
            t2.append(it)
    t1_target = targets["T1"] + targets["T2"] - len(t2)
    t1 = _select(lambda r: make_t1(r, rng, held), products, t1_target, held, rng, used, held_share=0)
    used_codes = {it["source_product_code"] for it in t1}
    t5 = _select(lambda r: make_t5(r, rng, held, invented), [r for r in products if r["code"] not in used_codes],
                 targets["T5"], held, rng, used, held_share=0)
    t3 = _select(lambda r: make_t3(r, rng, held), [r for r in products if len(r["allergen_names"])],
                 targets["T3"], held, rng, used, held_share=0)
    items = t1 + t2 + t3 + t5
    assert not any(it["heldout_rule_ids"] for it in items), "extra train item touches a held-out rule"
    for i, it in enumerate(items):
        it["row_id"] = f"{prefix}-{i:05d}"
        it["completion"] = completion(it["gold_full"])
    return items


def write_seed_files(items: list[dict], csv_path: Path, jsonl_path: Path, meta_path: Path) -> None:
    jsonl_path.write_bytes(serialize_jsonl([{"row_id": t["row_id"], "prompt": t["prompt"],
                                             "completion": t["completion"]} for t in items]))
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["row_id", "prompt", "completion"])
        for t in items:
            w.writerow([t["row_id"], t["prompt"], t["completion"]])
    meta_path.write_bytes(serialize_jsonl([{
        "row_id": t["row_id"], "task": t["task"], "rule_ids": t["rule_ids"],
        "source_product_code": t["source_product_code"], "product_type": t["product_type"],
        "product_context": t["product_context"], "concentrations": t["concentrations"],
        "inci_text": t["inci_text"], "gold": t["gold"], "gold_full": t["gold_full"],
        **({"invented_names": t["invented_names"]} if "invented_names" in t else {}),
    } for t in items]))


# --------------------------------------------------------------------------- validation set (val_v1)

VAL_JSONL = PROCESSED / "val_v1.jsonl"
VAL_SHA = PROCESSED / "val_v1.sha256"
VAL_TARGETS = {"T1": 80, "T2": 50, "T3": 30, "T5": 40}         # test_v1's 40/25/15/20 mix at 200 items
VAL_T2_FRACTIONS = (0.3, 1.3)        # every (0.5, 1.5) train-rule pair is already used by seed v2/v3


def build_val_items(pool: pd.DataFrame, heldout: list[str], exclude_prompts: set[str], exclude_codes: set[str],
                    exclude_t2: set[tuple[str, float]], targets: dict = VAL_TARGETS) -> list[dict]:
    """A small validation set disjoint from test_v1 and every training set.

    T1/T3/T5 come from train-split products never used by a seed (so no test-pool product and no held-out
    rule); T2 asks about train-half T2 rules at new concentrations, skipping any (ingredient, concentration)
    pair in exclude_t2. Items use the test_v1 schema with ids val-<task>-<nnnn>."""
    held = set(heldout)
    rng = random.Random(SEED + 40)
    invented = load_invented_names()
    products = [r for r in pool[(pool["split"] == "train") & pool["product_type"].notna()].to_dict("records")
                if r["code"] not in exclude_codes]
    assert not any(_involves(r, held) for r in products)
    used = set(exclude_prompts)
    _, t2_rules_train = t2_rule_split(pool, heldout)
    cands = [c for c in t2_candidates(t2_rules_train, held, *VAL_T2_FRACTIONS)
             if not any(r in held for r in c["rule_ids"]) and (c["name"], float(c["conc"])) not in exclude_t2]
    t2 = _select(lambda c: make_t2(c, rng, held), cands, targets["T2"], held, rng, used, held_share=0)
    t1 = _select(lambda r: make_t1(r, rng, held), products, targets["T1"], held, rng, used, held_share=0)
    used_codes = {it["source_product_code"] for it in t1}
    t5 = _select(lambda r: make_t5(r, rng, held, invented), [r for r in products if r["code"] not in used_codes],
                 targets["T5"], held, rng, used, held_share=0)
    t3 = _select(lambda r: make_t3(r, rng, held), [r for r in products if len(r["allergen_names"])],
                 targets["T3"], held, rng, used, held_share=0)
    items = t1 + t2 + t3 + t5
    assert not any(it["heldout_rule_ids"] for it in items), "val item touches a held-out rule"
    for i, it in enumerate(items):
        it["id"] = f"val-{it['task']}-{i:04d}"
    return [{"id": it.pop("id"), **it} for it in items]
