"""POST-HOC, coverage only: how many ingredient names does the resolver recognise on real labels the benchmark left out?

Usage: python scripts/coverage_hard_labels.py        (CPU, needs data/raw/openbeautyfacts/beauty.parquet; no model)

Population: Open Beauty Facts products that pass every other rule of the benchmark filter (bench.build_pool: at least 5
names, brackets closed, no duplicate list) and fail only its last one, because the resolver reads less than 70% of the
names. Products whose code or ingredient list is in test_v1, val_v1 or a seed set are left out. 300 are drawn with a fixed seed.
Every share is per ingredient name; the 95% intervals resample products (1,000 resamples). The kinds of unresolved names
are sorted by simple written rules (kind()), not by a person.
Writes results/posthoc/coverage_hard_labels.json and .md.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from pramaan import bench  # noqa: E402
from pramaan.obf import OBF_PARQUET, main_text  # noqa: E402
from pramaan.verifier import analyse, parse_inci, resolve_ingredients  # noqa: E402

LINE = "POST-HOC, coverage only: this measures how many names the resolver recognises, not whether any verdict is correct."
SEED, N, N_BOOT = 20261217, 300, 1000
OUT = ROOT / "results/posthoc/coverage_hard_labels"
P = ROOT / "data/processed"
USED = {"test_v1": P / "test_v1.jsonl", "val_v1": P / "val_v1.jsonl", "seed_train_v1": P / "seed_train_v1_meta.jsonl",
        "seed_train_v3_extra": P / "seed_train_v3_extra_meta.jsonl"}        # val_multi_v1 and every training set come from these

# words of ingredient lists in other languages, and words of label text that is not an ingredient
OTHER = re.compile(r"[^\x00-\x7F]|\b(EAU|HUILE|EXTRAIT|ACIDE|PARFUM DE|BEURRE|CIRE|GLYCERINE|ALCOOL|SEL|DE|DU|DES|ET|AVEC|AGUA|ACEITE|EXTRACTO|"
                   r"ACIDO|GLICERINA|GLICERINE|FENOXIETANOL|FRAGANCIA|FRAGRANCIA|PERFUME|ALANTOINA|CARBOMERO|PARFUMS|MANTECA|MANTEIGA|OLEO|CERA|CLORURO|CLORETO|"
                   r"SULFATO|SODIO|SODICO|HIDROXIDO|EXTRATO|GLICOL|PROPILENGLICOL|BENZOATO|SORBATO|TITANIO|DIOXIDO|CITRICO|LAURIL|TOCOFEROL|PANTENOL|METILPARABENO|"
                   r"PROPILPARABENO|TRIETANOLAMINA|GLYZERIN|DUFTSTOFFE?|ALKOHOL|SODE|SODIUM CHLORURE|CHLORURE|CITRIQUE|STEARIQUE|Y|WASSER|UND|MIT|AUS|OEL|WACHS|ACQUA|OLIO|ESTRATTO|DI|CON|VAN|EN|OF|VODA|WODA|EKSTRAKT|SODU)\b")
TEXT = re.compile(r"\b(INGREDIENTS?|CONTAINS?|CONTIENT|ORGANIC|BIOLOGIQUE|BIO|AGRICULTURE|NATURAL|ORIGINE?|FREE|WITHOUT|SANS|USE|AVOID|KEEP|WARNING|"
                  r"PRODUCT|PRODUIT|MADE|WWW|HTTP|TM|CERTIFIED|ISSUS?|ISSUES|FROM|FARMING|ESSENTIAL OILS?|TOTAL|ACTIVE|INACTIVE|MEDICINAL|"
                  r"EXTERIOR|SKIN|MAY|LOT|EXP|FIL|CODE|FORMULA|DISTRIBUTED|THE|YOUR|AND)\b")
# everyday English words for an ingredient, where a label should carry the INCI name
COMMON = re.compile(r"\b(PURIFIED|DEIONI[SZ]ED|DISTILLED|WATER|VITAMIN|ETHANOL|ALCOHOL DENATURED|BEESWAX|HONEY|FRAGRANCES?|PERFUMES?|COLOU?RS?|FLAVOU?R|SUGAR|SALT|"
                    r"MINERAL OIL|PETROLEUM JELLY|BAKING SODA|MILK|CLAY|CHARCOAL|MENTHOL CRYSTALS)\b|"
                    r"^(?:[A-Z]+ ){1,2}(OIL|BUTTER|WAX|EXTRACT|JUICE|STARCH|GEL|POWDER|SEED OIL)$")
KINDS = {"reading error": "a digit inside a word, odd symbols, a stray letter or two names run together",
         "other language": "accented or non-Latin letters, or a common ingredient-list word of another language",
         "label text": "a percentage, a claim, an instruction or a footnote instead of a name",
         "common English name": "an everyday English word for the ingredient instead of its INCI name",
         "unknown name": "none of the other rules applies, so the name is unknown to the resolver"}


def kind(name: str) -> str:
    """The first rule that applies; rough by design."""
    if re.search(r"\d\s*%|%", name) or TEXT.search(name) or len(name.split()) > 8:
        return "label text"
    if OTHER.search(name):
        return "other language"
    if COMMON.search(name) and len(name.split()) <= 4:
        return "common English name"
    if re.search(r"[A-Z]\d[A-Z]|[|_~^=<>{}\\\\*?!;:•·]|\.\s*[A-Z]{3,}|^\W|^\w{1,2}$|[A-Z]{26,}|\d{4,}$", name) and not name.startswith("CI "):
        return "reading error"
    return "unknown name"


def key(names: list[str]) -> str:
    return "\n".join(names)


def used_products() -> tuple[set[str], set[str]]:
    codes, lists = set(), set()
    for path in USED.values():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            codes.add(str(r.get("source_product_code")))
            if r.get("inci_text"):
                lists.add(key(parse_inci(r["inci_text"])))
    return codes - {"None", ""}, lists


def population() -> tuple[list[dict], dict]:
    df = pd.read_parquet(OBF_PARQUET, columns=["code", "ingredients_text", "categories_tags", "lang"])
    df["inci_raw"] = df["ingredients_text"].map(main_text)
    n_all = len(df)
    df = df[df["inci_raw"].notna()].sort_values("code", kind="stable")
    codes, lists = used_products()
    n, out, seen = Counter(products=n_all, with_ingredient_text=len(df)), [], set()
    for rec in df.itertuples(index=False):
        names = parse_inci(rec.inci_raw)
        if len(names) < bench.MIN_INGREDIENTS:
            n["fewer_than_5_names"] += 1
            continue
        if not bench._well_formed(names):
            n["broken_brackets_or_overlong_name"] += 1
            continue
        res = resolve_ingredients(names)
        if sum(1 for _, r, g in res if r or g) / len(names) >= bench.MIN_RESOLVABLE:
            n["read_at_70_percent_or_more"] += 1
            continue
        k = key(names)
        if k in seen:
            n["duplicate_list"] += 1
            continue
        seen.add(k)
        if str(rec.code) in codes or k in lists:
            n["in_a_benchmark_or_training_set"] += 1
            continue
        ptype, ctx = bench.product_type_from_categories(rec.categories_tags)
        out.append({"code": str(rec.code), "lang": rec.lang if isinstance(rec.lang, str) else None, "raw": rec.inci_raw, "names": names,
                    "type": ptype or "leave_on", "context": ctx, "res": res})
    n["population"] = len(out)
    return out, dict(n)


def main() -> int:
    pop, counts = population()
    sample = random.Random(SEED).sample(pop, N)
    rows, unresolved, where = [], Counter(), {}
    for s in sample:
        a = analyse(s["raw"], s["type"], s["context"])
        cv = a["cannot_verify"]
        resolved = [n for n, r, g in s["res"] if r or g]
        assert len(resolved) + len(cv) == len(s["names"])
        rows.append((len(s["names"]), len(resolved), sum(g for _, _, g in s["res"]), sum(bool(r) for _, r, _ in s["res"]), len(cv)))
        for n in set(cv):
            unresolved[n] += 1
            where.setdefault(n, s["code"])
    x = np.array(rows, dtype=float)
    pick = np.random.default_rng(SEED).integers(0, N, size=(N_BOOT, N))

    def share(col: int) -> dict:
        boot = x[pick][:, :, col].sum(1) / x[pick][:, :, 0].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"names": int(x[:, col].sum()), "share": x[:, col].sum() / x[:, 0].sum(), "ci95": [float(lo), float(hi)]}

    kinds = Counter()
    for n, c in unresolved.items():
        kinds[kind(n)] += c
    total = sum(unresolved.values())
    top = sorted(unresolved.items(), key=lambda t: (-t[1], t[0]))[:20]
    out = {"note": LINE, "source": "data/raw/openbeautyfacts/beauty.parquet", "seed": SEED, "n_products": N, "n_boot": N_BOOT,
           "bootstrap_unit": "product", "filter": f"fails only the benchmark's last rule (the resolver reads less than {bench.MIN_RESOLVABLE:.0%} of the names)",
           "selection": counts, "ingredient_names": int(x[:, 0].sum()),
           "shares": {"resolved": share(1), "in_inci_glossary": share(2), "with_eu_rule": share(3), "cannot_verify": share(4)},
           "label_languages": dict(Counter(s["lang"] or "unknown" for s in sample).most_common()),
           "unresolved": {"name_occurrences": total, "distinct_names": len(unresolved), "kinds": {k: {"names": kinds[k], "share": kinds[k] / total, "rule": v} for k, v in KINDS.items()},
                          "top20": [{"name": n, "products": c, "kind": kind(n)} for n, c in top]},
           "sample_codes": [s["code"] for s in sample]}
    OUT.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    pc = lambda s: f"{100 * s['share']:.1f}% [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"
    sh = out["shares"]
    md = ["# Coverage on harder real labels", "", LINE, "",
          f"We drew {N} products from Open Beauty Facts that the benchmark filter had left out because the resolver reads less than 70% of their names. "
          "None is in a benchmark or training set. Because of that rule the shares below are low by construction, and they do not describe an average label.", "",
          f"| Share of the {out['ingredient_names']:,} ingredient names | Value [95% interval] |", "|---|---|",
          f"| Resolved to a known entry (INCI glossary or EU rule) | {pc(sh['resolved'])} |", f"| In the INCI glossary | {pc(sh['in_inci_glossary'])} |",
          f"| With at least one EU rule | {pc(sh['with_eu_rule'])} |", f"| Left as `cannot_verify` | {pc(sh['cannot_verify'])} |", "",
          f"The intervals resample products ({N_BOOT:,} resamples, seed {SEED}).", "", "## Why names stay unresolved", "",
          "Simple written rules sort the names, and no person checked the sorting.", "", "| Kind | Share of unresolved names | Rule |", "|---|---|---|"]
    md += [f"| {k} | {100 * v['share']:.1f}% | {v['rule']} |" for k, v in out["unresolved"]["kinds"].items()]
    md += ["", "## The 20 most common unresolved names", "", "| Name as read from the label | Products | Kind |", "|---|---|---|"]
    md += [f"| {t['name'].replace('|', '/')} | {t['products']} | {t['kind']} |" for t in out["unresolved"]["top20"]]
    md += ["", "## How the sample was drawn", "", "| Step | Products |", "|---|---|"] + [f"| {k.replace('_', ' ')} | {v:,} |" for k, v in counts.items()]
    md += ["", "Written by `scripts/coverage_hard_labels.py`. Product data © Open Beauty Facts contributors, ODbL 1.0."]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    rest = sorted(unresolved.items(), key=lambda t: (-t[1], t[0]))[20:]
    for k in KINDS:
        print("CHECK", k, [n for n, _ in rest if kind(n) == k][::37][:14])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
