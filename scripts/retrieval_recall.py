"""Recall of a simple non-oracle retriever (pramaan.retrieve_public) against the gold rule rows of val_v1 and test_v1.

Usage: python scripts/retrieval_recall.py      (CPU, seconds; reads the frozen item files, changes nothing in them)
Writes docs/retrieval_nonoracle.json and docs/RETRIEVAL_NONORACLE.md. No model is run: this measures which rule rows
would reach the prompt, not how a model would answer with them.
Each set is measured without and with the curated synonym list of v1.2 ("with_synonyms"). The script stops if the list loses
a rule row, or if the verifier no longer gives the stored gold answers.

Two gold sets per item:
  answer rules   rule IDs of the gold answer (gold_full flags + label warnings): missing one makes the answer wrong
  context rules  every rule row the gold resolver matched (rule_ids), also those that raise no flag
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan import retrieve_public as P, verifier as V  # noqa: E402
from pramaan.readme_facts import retrieval_wording  # noqa: E402

SETS = ("val_v1", "test_v1")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def answer_rules(item: dict) -> set[str]:
    g = item["gold_full"]
    return {x["rule_id"] for x in [*g["flags"], *g["label_warnings"]]}


def why_missed(item: dict, rid: str) -> str:
    """Why the exact match misses a rule: compare with the names the gold resolver attached it to."""
    public = P.name_table()
    for name, rids, _ in V.resolve_ingredients(V.parse_inci(item["inci_text"])):
        if rid in rids:
            if name not in P.split_list(item["inci_text"]):
                return "list split differently"
            if name not in public:
                return "name is not in the rule table as written (bracket, slash, synonym or glossary name)"
            return "name is in the rule table under other rules only"
    return "gold rule not attached to a parsed name"


def measure(items: list[dict], synonyms: bool = False) -> dict:
    def block(gold_of) -> dict:
        hit = total = full = with_gold = got_total = 0
        missed: Counter = Counter()
        for it in items:
            gold = gold_of(it)
            got = {r for _, rids in P.retrieve(it["inci_text"], synonyms) for r in rids}
            hit, total, got_total = hit + len(gold & got), total + len(gold), got_total + len(got)
            if gold:
                with_gold += 1
                full += gold <= got
            for r in sorted(gold - got):
                missed[why_missed(it, r)] += 1
        return {"gold_rows": total, "found": hit, "recall": hit / total if total else None,
                "items_with_gold_rows": with_gold, "items_all_found": full,
                "items_all_found_rate": full / with_gold if with_gold else None, "retrieved_rows": got_total,
                "missed_why": dict(missed.most_common())}
    ans, ctx = block(answer_rules), block(lambda it: set(it["rule_ids"]))
    ans["retrieved_rows_not_in_context_rules"] = ctx["retrieved_rows"] - ctx["found"]
    return {"n_items": len(items), "answer_rules": ans, "context_rules": ctx}


def with_synonyms(items: list[dict]) -> dict:
    """The same measure with the synonym list, plus what the list changes. Gold answers are recomputed and compared."""
    lost = gained_items = gained_rows = gold_changed = 0
    for it in items:
        old, new = ({r for _, rids in P.retrieve(it["inci_text"], s) for r in rids} for s in (False, True))
        lost += len(old - new)
        gained_rows += len(new - old)
        gained_items += bool(new - old)
        gold_changed += V.analyse(it["inci_text"], it["product_type"], it["product_context"], it["concentrations"]) != it["gold_full"]
    if lost or gold_changed:
        raise SystemExit(f"the synonym list loses {lost} rule rows and {gold_changed} gold answers differ")
    return {**measure(items, True), "rows_lost": lost, "rows_gained": gained_rows, "items_with_gained_rows": gained_items,
            "gold_answers_changed": gold_changed, "gold_answers_recomputed": len(items)}


def run() -> dict:
    out = {"what": "exact normalised-name match against the public rule table vs the gold rule rows",
           "post_hoc": True, "model_run": False, "rules_csv_sha256": sha(P.RULES_CSV), "synonyms_sha256": sha(P.SYNONYMS_JSON), "sets": {}}
    for name in SETS:
        p = ROOT / "data" / "processed" / f"{name}.jsonl"
        before = sha(p)
        if before != (ROOT / "data" / "processed" / f"{name}.sha256").read_text(encoding="utf-8").split()[0]:
            raise SystemExit(f"{p} does not match its frozen SHA-256")
        items = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        m = {"items_sha256": before, "all": measure(items),
             "by_task": {t: measure([i for i in items if i["task"] == t]) for t in sorted({i["task"] for i in items})}}
        m["with_synonyms"] = with_synonyms(items)
        if any(i.get("heldout_rule_ids") for i in items):
            m["unseen_rule_items"] = measure([i for i in items if i["heldout_rule_ids"]])
        out["sets"][name] = m
    return out


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def markdown(d: dict) -> str:
    L = ["# How much of the rule context would a simple, non-oracle retriever find?", "",
         "Post-hoc check, added after the validation and test runs. CPU only. **No model was run with these rows**, so it "
         "says which rows would reach the prompt, not how accurate E5 would be with them.", "",
         "E1 and E5 get rule rows in the prompt. " + retrieval_wording(ROOT), "",
         "Here the resolver is replaced by the simplest alternative (`src/pramaan/retrieve_public.py`): split the list "
         "at commas, upper-case, and match each name exactly against the names printed in the public rule table. No "
         "glossary, synonyms, bracket or slash variants, and no combination or nano filters.", "",
         "## Recall", "",
         "| Set | Items | Rows of the gold answer found | Items with every such row | All gold context rows found |",
         "|---|---|---|---|---|"]
    def row(label, m):
        a, c = m["answer_rules"], m["context_rules"]
        return (f"| {label} | {m['n_items']:,} | {pct(a['recall'])} ({a['found']:,}/{a['gold_rows']:,}) | "
                f"{pct(a['items_all_found_rate'])} ({a['items_all_found']:,}/{a['items_with_gold_rows']:,}) | "
                f"{pct(c['recall'])} ({c['found']:,}/{c['gold_rows']:,}) |")
    for name, s in d["sets"].items():
        L.append(row(f"**{name}**", s["all"]))
        L += [row(f"{name}, {t}", m) for t, m in s["by_task"].items()]
        if "unseen_rule_items" in s:
            L.append(row(f"{name}, items with a held-out rule", s["unseen_rule_items"]))
    syn = json.loads(P.SYNONYMS_JSON.read_text(encoding="utf-8"))
    L += ["", "\"Items with every such row\" counts only items whose gold answer has at least one rule row.", "",
          "## Why rows of the gold answer are missed", "", "| Set | Reason | Rows |", "|---|---|---|"]
    for name, s in d["sets"].items():
        L += [f"| {name} | {k} | {v:,} |" for k, v in s["all"]["answer_rules"]["missed_why"].items()] or [f"| {name} | none missed | 0 |"]
    L += ["", "Typical misses: `TITANIUM DIOXIDE (CI 77891)`, `CI 19140 / YELLOW 5`, `MENTHA PIPERITA (PEPPERMINT) OIL` "
          "(two names written as one, or a spelling the table does not print)."]
    L += ["", "Extra rows the simple match brings in that the gold resolver does not (for example combination entries or "
          "nano-only entries):", "", "| Set | Rows retrieved | Not among the gold context rows |", "|---|---|---|"]
    L += [f"| {n} | {s['all']['context_rules']['retrieved_rows']:,} | "
          f"{s['all']['answer_rules']['retrieved_rows_not_in_context_rules']:,} |" for n, s in d["sets"].items()]
    L += ["", "## With the curated synonym list", "",
          f"Post-hoc, added in v1.2 (18 Dec 2026). `data/curation/synonyms_public_v1.json` maps {len(syn['entries'])} everyday, French, Spanish, "
          f"German, Portuguese and Italian label names and spelling variants to {len({e['inci'] for e in syn['entries']})} INCI names. Each entry says why. "
          f"{len(syn['rejected'])} other names were considered and left out, because more than one INCI name fits them or because they are no names of one ingredient. "
          f"{sum(len(b['names']) for b in syn['borderline'])} of the listed names are borderline and marked so in the file, for example because the same material has a second official name. "
          "Only `pramaan.retrieve_public` reads the list. The gold answers, the verifier and every evaluated arm are untouched. No chemist or translator has reviewed it.", "",
          "| Set | Rows of the gold answer found, before | After | Rows lost | Rows added | Gold answers that change |", "|---|---|---|---|---|---|"]
    for n, s in d["sets"].items():
        a, w = s["all"]["answer_rules"], s["with_synonyms"]
        L.append(f"| {n} | {pct(a['recall'])} ({a['found']:,}/{a['gold_rows']:,}) | {pct(w['answer_rules']['recall'])} ({w['answer_rules']['found']:,}/{a['gold_rows']:,}) | "
                 f"{w['rows_lost']} | {w['rows_gained']} | {w['gold_answers_changed']} of {w['gold_answers_recomputed']:,} |")
    L += ["", "The list helps little here, because the benchmark kept only lists that the resolver could already read. What it does on harder labels is in "
          "`results/posthoc/coverage_hard_labels_v12.md`.", "", "## Limits", "",
          "- The gold rows themselves come from our resolver. A name neither method knows is not counted as a miss, so "
          "this is recall against our gold, not against the true set of rules for a real product.",
          "- The two methods are not independent. The gold resolver's name index is built from the same `inci_names` "
          "column of the rule table that this retriever matches against. A high recall here mostly says that the "
          "resolver's extra matching steps matter for few rows, not that either method is right about a name.",
          "- The benchmark's product pool kept only ingredient lists of which our resolver could resolve at least 70 % of "
          "the names (`scripts/build_bench.py`). Harder labels were left out before any of this was measured, so recall "
          "on real-world labels is likely lower and is still not measured. How many names the resolver recognises on such "
          "labels is in `results/posthoc/coverage_hard_labels.md`.", "",
          "Reproduce: `python scripts/retrieval_recall.py`. Numbers: `docs/retrieval_nonoracle.json`.", ""]
    return "\n".join(L)


def main() -> int:
    d = run()
    (ROOT / "docs" / "retrieval_nonoracle.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    (ROOT / "docs" / "RETRIEVAL_NONORACLE.md").write_text(markdown(d), encoding="utf-8")
    for n, s in d["sets"].items():
        print(n, "answer-rule recall", pct(s["all"]["answer_rules"]["recall"]), "| items complete",
              pct(s["all"]["answer_rules"]["items_all_found_rate"]), "| context recall", pct(s["all"]["context_rules"]["recall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
