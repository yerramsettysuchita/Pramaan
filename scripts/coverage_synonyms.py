"""POST-HOC, added in v1.2 (18 Dec 2026), coverage only: what the curated synonym list adds on harder real labels.

Usage: python scripts/coverage_synonyms.py        (CPU, needs data/raw/openbeautyfacts/beauty.parquet; no model)

Two samples of 300 products, drawn from the same population as scripts/coverage_hard_labels.py:
  same    the 300 products of results/posthoc/coverage_hard_labels.json. The list was written while looking at their
          unresolved names, so the gain here is an upper estimate.
  fresh   300 other products, drawn with a new seed after the list was finished. Nobody looked at them before.
          A later review only removed ambiguous names from the list, by name and not by their effect on a sample.
"Before" is the name resolver as it is. "After" reads a name that the resolver does not know through
pramaan.retrieve_public.to_inci first. The resolver itself, the gold answers and coverage_hard_labels.json do not change.
Writes results/posthoc/coverage_hard_labels_v12.json and .md.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import coverage_hard_labels as C  # noqa: E402
from pramaan import retrieve_public as P  # noqa: E402
from pramaan.verifier import resolve_ingredients  # noqa: E402

LABEL = "Post-hoc, added in v1.2 (18 Dec 2026), coverage only. It counts recognised names. It does not say whether any verdict is correct."
FRESH_SEED, N, N_BOOT = 20261218, C.N, C.N_BOOT
OUT = ROOT / "results/posthoc/coverage_hard_labels_v12"


def measure(sample: list[dict], seed: int) -> dict:
    rows, used = [], Counter()
    for s in sample:
        before = [bool(r or g) for _, r, g in s["res"]]
        rule_before = [bool(r) for _, r, _ in s["res"]]
        after, rule_after = [], []
        for name, b, rb in zip(s["names"], before, rule_before):
            if not b and (inci := P.to_inci(name)) != P.normalise(name):
                (_, r, g), = resolve_ingredients([inci])
                used[name] += 1
                b, rb = bool(r or g), bool(r)
            after.append(b)
            rule_after.append(rb)
        rows.append((len(before), sum(before), sum(after), sum(rule_before), sum(rule_after)))
    x = np.array(rows, dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(x), size=(N_BOOT, len(x)))
    sums = x[pick].sum(1)

    def out(point: float, boot) -> dict:
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"share": float(point), "ci95": [float(lo), float(hi)]}

    t = x.sum(0)
    share = lambda c: {"names": int(t[c]), **out(t[c] / t[0], sums[:, c] / sums[:, 0])}
    pair = lambda b, a: out((t[a] - t[b]) / t[0], (sums[:, a] - sums[:, b]) / sums[:, 0])
    left = lambda c: {"names": int(t[0] - t[c]), **out(1 - t[c] / t[0], 1 - sums[:, c] / sums[:, 0])}
    return {"products": len(x), "ingredient_names": int(t[0]), "before": {"resolved": share(1), "cannot_verify": left(1), "with_eu_rule": share(3)},
            "after": {"resolved": share(2), "cannot_verify": left(2), "with_eu_rule": share(4)},
            "gain": {"resolved": pair(1, 2), "with_eu_rule": pair(3, 4)},
            "products_read_at_70_percent_after": int((x[:, 2] / x[:, 0] >= C.bench.MIN_RESOLVABLE).sum()),
            "synonyms_used": dict(used.most_common(20)), "synonym_hits": sum(used.values()), "sample_codes": [s["code"] for s in sample]}


def main() -> int:
    old = json.loads(C.OUT.with_suffix(".json").read_text(encoding="utf-8"))
    pop, _ = C.population()
    by_code = {s["code"]: s for s in pop}
    same = [by_code[c] for c in old["sample_codes"]]
    seen = set(old["sample_codes"])
    fresh = random.Random(FRESH_SEED).sample([s for s in pop if s["code"] not in seen], N)
    d = {"note": LABEL, "synonyms_version": json.loads(P.SYNONYMS_JSON.read_text(encoding="utf-8"))["version"],
         "fresh_seed": FRESH_SEED, "n_boot": N_BOOT, "bootstrap_unit": "product", "samples": {"same": measure(same, C.SEED), "fresh": measure(fresh, C.SEED)}}
    b = d["samples"]["same"]["before"]
    for k in ("resolved", "cannot_verify", "with_eu_rule"):
        if b[k]["names"] != old["shares"][k]["names"] or not np.allclose(b[k]["ci95"], old["shares"][k]["ci95"], atol=1e-12):
            raise SystemExit(f"the 'before' value of {k} is not the published one")
    OUT.with_suffix(".json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    pc = lambda s, f="{:.1f}%": f"{f.format(100 * s['share'])} [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"
    md = ["# Coverage on harder real labels, with the curated synonym list", "", LABEL, "",
          "The list is `data/curation/synonyms_public_v1.json`. Only `pramaan.retrieve_public` reads it. The name resolver behind the gold answers is unchanged, "
          "so the numbers in `coverage_hard_labels.md` still hold for it. No chemist or translator has reviewed the list.", "",
          "The list was written while looking at the unresolved names of the first sample. The fairer number is the second sample, 300 products that were drawn after the list was finished. A later review took ambiguous names out of the list. Nothing was added, and both samples were measured again.", "",
          "| Sample | Ingredient names | Recognised before | Recognised after | Gain in points | `cannot_verify` before | `cannot_verify` after |", "|---|---|---|---|---|---|---|"]
    for k, name in (("same", "The 300 products of the first measurement"), ("fresh", "300 other products")):
        s = d["samples"][k]
        md.append(f"| {name} | {s['ingredient_names']:,} | {pc(s['before']['resolved'])} | {pc(s['after']['resolved'])} | {pc(s['gain']['resolved'], '{:+.1f}')} | "
                  f"{pc(s['before']['cannot_verify'])} | {pc(s['after']['cannot_verify'])} |")
    f = d["samples"]["fresh"]
    md += ["", f"Names with at least one EU rule go from {pc(f['before']['with_eu_rule'])} to {pc(f['after']['with_eu_rule'])} on the second sample. "
           f"The intervals resample products ({N_BOOT:,} resamples).", "",
           "Written by `scripts/coverage_synonyms.py`. Product data © Open Beauty Facts contributors, ODbL 1.0."]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
