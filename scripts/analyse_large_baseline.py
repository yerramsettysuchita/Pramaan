"""Compare the bigger untrained model with E1 and E5 on val_v1. Post-hoc, added in v1.2 (18 Dec 2026), validation only.

Usage: python scripts/analyse_large_baseline.py       (CPU; needs results/baseline_large/ from the Kaggle notebook)

Reads the answers of kaggle/notebooks/pramaan_large_baseline.ipynb and the stored E1 and E5 answers of the validation run.
Scoring and bootstrap are those of scripts/verify_release.py, the same resampled items for every arm. The script stops when
the run used other items, other prompts or other decoding settings than E1, or when its own E1 and E5 numbers are not the
published ones. Writes results/baseline_large/analysis.json and analysis.md. It never reads test_v1.

Three tables. The strict one uses the official scorer as it is, and it is the protocol. The lenient one is a sensitivity
analysis. It rewrites an answer whose verdict is a bare JSON list to {"flags": list, "label_warnings": [], "cannot_verify": []}
for every arm and then calls the same official scorer. It accepts nothing else. The third table also reads a complete
object whose closing tag is missing or stands after the explanation. It was added after the first two had been seen. The parse
audit sorts every unreadable answer.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import verify_release as V  # noqa: E402

FOLDER = ROOT / "results/baseline_large"
VAL = ROOT / "data/processed/val_v1.jsonl"
STORED = ROOT / "results/kaggle_outputs/val/predictions/val"
PUBLISHED = ROOT / "results/fp32_checked/analysis_val.json"
LABEL = "post-hoc, v1.2, validation only"


KEYS = {"flags", "label_warnings", "cannot_verify"}
BARE, TAG, BROKEN, MISSING, TRUNCATED, OTHER = (
    "bare list of flags instead of the object", "complete object, closing tag missing or after the explanation",
    "starts as a bare list, then goes on with the other keys or a second list", "object with missing keys", "cut off at the token limit", "other")


def lenient_text(text: str) -> str:
    """The answer with a bare list in its verdict tags put into the required object. Every other answer comes back unchanged."""
    from pramaan.score import _VERDICT
    m = _VERDICT.search(text)
    try:
        found = json.loads(m.group(1)) if m else None
    except ValueError:
        return text
    if not isinstance(found, list):
        return text
    return text[:m.start(1)] + json.dumps({"flags": found, "label_warnings": [], "cannot_verify": []}, ensure_ascii=False) + text[m.end(1):]


def content_text(text: str, status: str) -> str:
    """Like lenient_text, and a complete object whose closing tag is missing or misplaced is read too. Nothing else changes."""
    from pramaan.score import parse_verdict
    if parse_verdict(text) is not None:
        return text
    kind, found = why_unreadable(text, status)
    return "<verdict>" + json.dumps(found, ensure_ascii=False) + "</verdict>" if kind in (BARE, TAG) else text


def score_rewritten(path: Path, items: list[dict], rewrite) -> tuple[list[dict], int]:
    """(rows of the official scorer on the rewritten answers, number of rewritten answers). rewrite gets the text and the parse status."""
    from pramaan.eval_infer import answer_text, read_predictions
    changed, out = 0, []
    for r in read_predictions(path):
        old = answer_text(r)
        new = rewrite(old, r["parse_status"])
        changed += new != old
        out.append({**r, "text": new})
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / path.name
        copy.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8", newline="\n")
        return V.score_arm(copy, items), changed


def why_unreadable(text: str, status: str) -> tuple[str, dict | None]:
    """(category, the object the answer holds if one can be read) for an answer that the official parser rejects."""
    if status == "truncated":
        return TRUNCATED, None
    if "<verdict>" not in text:
        return OTHER, None
    body = text.split("<verdict>", 1)[1].lstrip()
    try:
        found, end = json.JSONDecoder().raw_decode(body)
    except ValueError:
        return OTHER, None
    rest = body[end:].lstrip()
    if isinstance(found, list):
        if rest.startswith("</verdict>"):
            return BARE, {"flags": found, "label_warnings": [], "cannot_verify": []}
        return (BROKEN, None) if re.match(r",\s*[\"\[]", rest) else (OTHER, None)
    if isinstance(found, dict):
        return (TAG, found) if KEYS <= found.keys() else (MISSING, None)
    return OTHER, None


def audit(path: Path, items: list[dict]) -> dict:
    from pramaan.eval_infer import answer_text, read_predictions
    from pramaan.score import parse_verdict, score_item
    by_id, status, kinds, would, ids = {i["id"]: i for i in items}, Counter(), Counter(), Counter(), {}
    for r in read_predictions(path):
        status[r["parse_status"]] += 1
        text = answer_text(r)
        if (parse_verdict(text) is not None) != r["parse_status"].startswith("ok"):
            raise SystemExit(f"STOP: the stored parse status of {r['id']} is not what the parser says")
        if r["parse_status"].startswith("ok"):
            continue
        kind, found = why_unreadable(text, r["parse_status"])
        kinds[kind] += 1
        ids.setdefault(kind, []).append(r["id"])
        if found:
            s = score_item("<verdict>" + json.dumps(found) + "</verdict>", by_id[r["id"]])
            would[kind] += not any(s[k] for k in ("flag_fp", "flag_fn", "lw_fp", "lw_fn", "cv_fp", "cv_fn"))
    return {"parse_status": dict(status.most_common()), "unreadable": {k: {"answers": n, "content_exact": would[k], "ids": ids[k]} for k, n in kinds.most_common()}}


def compare(rows: dict[str, list[dict]], big: str) -> tuple[dict, dict]:
    from pramaan.eval_report import _ci, bootstrap_indices
    n = len(rows[big])
    point = {(a, m): V.metric(r, m) for a, r in rows.items() for m, _ in V.METRICS}
    boot = {k: [] for k in point}
    for s in bootstrap_indices(n):
        for a, r in rows.items():
            pick = [r[i] for i in s]
            for m, _ in V.METRICS:
                boot[a, m].append(V.metric(pick, m))
    arms = {a: {m: [point[a, m], *_ci(boot[a, m])] for m, _ in V.METRICS} for a in rows}
    pairs = {f"{x}-{y}": {m: [point[x, m] - point[y, m], *_ci([p - q for p, q in zip(boot[x, m], boot[y, m])])] for m, _ in V.METRICS}
             for x, y in ((big, "E1"), ("E5", big))}
    return arms, pairs


def analyse(folder: Path = FOLDER) -> dict:
    def stop(msg):
        raise SystemExit(f"STOP: {msg}")
    if not (folder / "run.json").is_file():
        stop(f"{folder / 'run.json'} does not exist. Unpack baseline_large.zip of the Kaggle run there")
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    name = run["model"].split("/")[1].lower()
    preds = folder / f"{name}_E1.jsonl"
    meta = json.loads((folder / f"{name}_E1.meta.json").read_text(encoding="utf-8"))
    e1 = json.loads((STORED / "E1.meta.json").read_text(encoding="utf-8"))
    if run["fake"] or meta["fake"]:
        stop("this is a dry run without a model")
    if V.sha256(preds) != run["predictions_sha256"] or meta["predictions_sha256"] != run["predictions_sha256"]:
        stop("the answers are not the ones the notebook wrote")
    for k in ("dataset_sha256", "prompt_sha256", "sampling", "engine", "dtype"):
        if meta[k] != e1[k]:
            stop(f"{k} differs from the E1 run")
    if (meta["base_model_repo"], meta["base_model_commit"]) != (run["model"], run["revision"]):
        stop("the model is not the one the notebook names")
    if hashlib.sha256(VAL.read_bytes()).hexdigest() != e1["dataset_sha256"]:
        stop("val_v1.jsonl is not the frozen file")
    items = [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    big = run["model"].split("/")[1]
    files = {big: preds, **{a: STORED / f"{a}.jsonl" for a in ("E1", "E5")}}
    arms, pairs = compare({a: V.score_arm(p, items) for a, p in files.items()}, big)

    def again(rule: str, rewrite) -> dict:
        got = {a: score_rewritten(p, items, rewrite) for a, p in files.items()}
        new_arms, new_pairs = compare({a: r for a, (r, _) in got.items()}, big)
        return {"rule": rule, "rewritten": {a: n for a, (_, n) in got.items()}, "arms": new_arms, "pairs": new_pairs}
    old = json.loads(PUBLISHED.read_text(encoding="utf-8"))["arms"]
    for a in ("E1", "E5"):
        if any(arms[a][m] != old[a]["bootstrap"][m] for m, _ in V.METRICS):
            stop(f"{a} is not the published validation result")
    return {"note": LABEL, "model": run["model"], "revision": run["revision"], "items": len(items), "items_sha256": e1["dataset_sha256"],
            "predictions_sha256": run["predictions_sha256"], "vllm_settings": meta["vllm_settings"], "repeats_itself": meta["degenerate_repetition_items"],
            "float32_check": "not run, the model does not fit in float32", "n_boot": 1000, "arms": arms, "pairs": pairs,
            "lenient": again("a bare list in the verdict tags is read as the flags, and nothing else is accepted", lambda text, status: lenient_text(text)),
            "content": again("as lenient, and a complete object whose closing tag is missing or after the explanation is read too", content_text),
            "parse_audit": {a: audit(p, items) for a, p in files.items()}}


def markdown(d: dict) -> str:
    from pramaan.readme_facts import large_facts
    f, names = large_facts(d), [*d["arms"]]
    L = ["# Bigger model, same rules", "",
         f"{LABEL[0].upper() + LABEL[1:]}. {f['n']} items of val_v1. {f['model']} is untrained and gets exactly the prompts of E1, with the same rule rows and the same decoding. "
         "95% bootstrap intervals, paired over the same resampled items.", "",
         "## Strict scoring, the protocol", "", "The official scorer counts an answer that it cannot read as wrong.", "", f["strict"], "",
         "## Lenient parser, a sensitivity analysis", "",
         "This parser reads a bare JSON list in the verdict tags as the flags, with no label warnings and no names that cannot be verified. It accepts nothing else. "
         f"The same parser was applied to all three models and the official scorer did the rest. It changed {', '.join(str(d['lenient']['rewritten'][a]) + ' answers of ' + a for a in names)}.", "", f["lenient"], "",
         "## Format set aside, a second sensitivity analysis", "",
         "Post-hoc, and added after we had seen the two tables above. This parser reads the bare lists and also every complete object whose closing tag is missing or stands after the explanation. "
         f"It was applied to all three models. It changed {', '.join(str(d['content']['rewritten'][a]) + ' answers of ' + a for a in names)}. "
         f"The {f['broken']} broken objects and the answer that was cut off still count as wrong.", "", f["content"], "",
         "## Parse audit", "", "| Answers | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    every = lambda key: dict.fromkeys(k for a in names for k in d["parse_audit"][a][key])
    L += [f"| Parse status `{k}` | " + " | ".join(str(d["parse_audit"][a]["parse_status"].get(k, 0)) for a in names) + " |" for k in every("parse_status")]
    L += ["", "Every answer that cannot be read, by reason. The last column counts the answers of the bigger model that would be exact if their content were read.", "",
          "| Reason | " + " | ".join(names) + " | Content exact |", "|---|" + "---|" * (len(names) + 1)]
    none = {"answers": 0, "content_exact": 0}
    L += [f"| {k[0].upper() + k[1:]} | " + " | ".join(str(d["parse_audit"][a]["unreadable"].get(k, none)["answers"]) for a in names)
          + f" | {d['parse_audit'][names[0]]['unreadable'].get(k, none)['content_exact']} |" for k in every("unreadable")]
    L += ["", "No answer is an object with missing keys. The item IDs of each group are in `analysis.json`.", "",
          "## What it means", "", *[f"{i}. {f[f'meaning.{i}']}" for i in (1, 2, 3)], "", "## Caveats", "",
          "- Validation only. The test set was not used.", "- One prompt, written for the 4B model and not tuned for the bigger one.",
          "- Single run in float16, without a float32 comparison because the model does not fit in float32.",
          f"- {f['repeats']} answers of the bigger model repeat themselves, so the repetition rule of the protocol changed nothing here.",
          "- Only the strict table follows the protocol. The other two parsers were written after we had seen the answers of the bigger model.",
          "- The rule rows come from the resolver that computed the gold answers, for all three models."]
    return "\n".join(L) + "\n"


def main() -> int:
    d = analyse()
    (FOLDER / "analysis.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    (FOLDER / "analysis.md").write_text(markdown(d), encoding="utf-8", newline="\n")
    print(markdown(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
