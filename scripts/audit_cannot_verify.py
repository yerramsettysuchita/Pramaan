"""Classify every cannot_verify error of one arm (read-only; CPU; no model).

Usage:
  python scripts/audit_cannot_verify.py --arm E5 [--mode val] [--pred results/kaggle_outputs/val/predictions/val]
      [--out results]

Scoring is pramaan.score.score_item's: predicted names are mapped to input tokens (_resolve) and compared with the
gold cannot_verify list (the input names pramaan.verifier's resolver cannot match). Every false positive (listed, not
in gold) and false negative (in gold, not listed) is put in exactly one class, checked in this order:

false negatives (gold name the model did not list)
  gold split/OCR artifact     the gold name holds a mid-name period ("A. B"), or a part of it split at ". " / " / " /
                              ", " is a name the resolver knows, or its words split into 2+ known names with the
                              separator missing ("POTASSIUM SORBATE SODIUM BENZOATE"), or it is within difflib ratio
                              >= 0.88 of a known name (a misspelling such as "SUNFICWER ... OILT")
  listed in another form      the model listed a name that contains, or is contained in, the gold name
  truly unknown name missed   anything else: a plausible ingredient name the resolver does not know, not listed
false positives (listed, not in gold)
  resolver knows: no rule     the name is an input token the resolver knows (glossary), with no rule: gold puts it
                              under no_restriction
  resolver knows: has rule    the name is an input token with rules: gold flags it instead
  gold split/OCR artifact     the name contains, or is contained in, a gold cannot_verify name (split differently)
  other: not an input name    the name maps to no input token
  other                       anything else
Writes <out>/cv_audit_<mode>_<arm>.json and .md.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pramaan import eval_infer as ei, verifier as V  # noqa: E402
from pramaan.rules import normalize_name  # noqa: E402
from pramaan.score import _as_list, _input_tokens, _resolve, parse_verdict  # noqa: E402

SPLITS = {"val": "val_v1", "val_multi": "val_multi_v1"}            # test_v1 is not audited here
FN_CLASSES = ("gold split/OCR artifact", "listed in another form", "truly unknown name missed")
FP_CLASSES = ("resolver knows: no rule", "resolver knows: has rule", "gold split/OCR artifact",
              "other: not an input name", "other")


def _known(name: str, index: dict, glossary: set) -> bool:
    return any(c in index or c in glossary for c in V.name_candidates(name))


def _contains(a: str, b: str) -> bool:
    a, b = normalize_name(a), normalize_name(b)
    return bool(a) and bool(b) and (a in b or b in a)


def _merged_known(name: str, index: dict, glossary: set) -> bool:
    """The name's words split into 2 or more consecutive names the resolver knows (a missing separator)."""
    w = name.split()
    ok = [False] * (len(w) + 1)                     # ok[i]: w[:i] splits into known names
    ok[0] = True
    parts = [0] * (len(w) + 1)
    for i in range(1, len(w) + 1):
        for j in range(i):
            if ok[j] and _known(" ".join(w[j:i]), index, glossary):
                ok[i], parts[i] = True, max(parts[i], parts[j] + 1)
    return ok[len(w)] and parts[len(w)] >= 2


def classify_fn(g: str, listed: list[str], index: dict, glossary: set, names: list[str]) -> str:
    parts = [p for p in re.split(r"\. |\s/\s|, ", g) if p.strip()]
    if re.search(r"\.\s+\S", g) or (len(parts) > 1 and any(_known(p, index, glossary) for p in parts)) \
            or _merged_known(g, index, glossary) or difflib.get_close_matches(normalize_name(g), names, n=1, cutoff=0.88):
        return "gold split/OCR artifact"
    if any(_contains(g, p) for p in listed):
        return "listed in another form"
    return "truly unknown name missed"


def classify_fp(p: str, to_token: dict, gold_cv: list[str]) -> str:
    t = _resolve(p, to_token)
    if t is not None:
        (_, rule_ids, in_glossary), = V.resolve_ingredients([t])
        if rule_ids:
            return "resolver knows: has rule"
        if in_glossary:
            return "resolver knows: no rule"
    if any(_contains(p, g) for g in gold_cv):
        return "gold split/OCR artifact"
    return "other: not an input name" if t is None else "other"


def audit(items: list[dict], records: dict[str, dict]) -> dict:
    _, index, glossary = V.load_data()
    names = sorted(set(index) | set(glossary))
    out = {"fn": [], "fp": []}
    for it in items:
        rec = records[it["id"]]
        pred = parse_verdict("" if rec.get("degenerate_repetition") else ei.answer_text(rec)) or {}
        to_token, _ = _input_tokens(it["inci_text"])
        listed = [n for n in _as_list(pred.get("cannot_verify")) if isinstance(n, str)]

        def tok(n):
            return _resolve(n, to_token) or normalize_name(n)
        gold = set(it["gold"]["cannot_verify"])
        pred_tok = {tok(n): n for n in listed}
        for g in sorted(gold - set(pred_tok)):
            out["fn"].append({"id": it["id"], "task": it["task"], "name": g,
                              "class": classify_fn(g, listed, index, glossary, names)})
        for t, n in sorted(pred_tok.items()):
            if t not in gold:
                out["fp"].append({"id": it["id"], "task": it["task"], "name": n,
                                  "class": classify_fp(n, to_token, sorted(gold))})
    return out


def markdown(res: dict, arm: str, mode: str) -> str:
    L = [f"# cannot_verify audit: {arm} on {mode}", "",
         "Classes and rules: `scripts/audit_cannot_verify.py` docstring. Counts are names (one item can have several).", ""]
    for kind, classes, title in (("fn", FN_CLASSES, "False negatives (in gold, not listed)"),
                                 ("fp", FP_CLASSES, "False positives (listed, not in gold)")):
        rows = res[kind]
        tasks = sorted({r["task"] for r in rows} | {"T1", "T3", "T5"})
        c = Counter((r["class"], r["task"]) for r in rows)
        L += [f"## {title}: {len(rows)}", "", "| class | " + " | ".join(tasks) + " | total |", "|---|" + "---|" * (len(tasks) + 1)]
        for k in classes:
            L.append(f"| {k} | " + " | ".join(str(c[(k, t)]) for t in tasks) + f" | {sum(c[(k, t)] for t in tasks)} |")
        L.append("")
        for k in classes:
            ex = [r for r in rows if r["class"] == k][:3]
            if ex:
                L.append(f"- **{k}**: " + "; ".join(f"`{r['id']}` {r['name']}" for r in ex))
        L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--mode", default="val", choices=sorted(SPLITS))
    ap.add_argument("--pred", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    pred = Path(a.pred or ROOT / "results" / "kaggle_outputs" / a.mode / "predictions" / a.mode)
    items = [json.loads(l) for l in (ROOT / "data" / "processed" / f"{SPLITS[a.mode]}.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    records = {r["id"]: r for r in ei.read_predictions(pred / f"{a.arm}.jsonl")}
    res = audit(items, records)
    out = Path(a.out)
    (out / f"cv_audit_{a.mode}_{a.arm}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / f"cv_audit_{a.mode}_{a.arm}.md").write_text(markdown(res, a.arm, a.mode), encoding="utf-8")
    print(f"{a.arm} {a.mode}: {len(res['fn'])} false negatives, {len(res['fp'])} false positives; "
          f"wrote cv_audit_{a.mode}_{a.arm}.json/.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
