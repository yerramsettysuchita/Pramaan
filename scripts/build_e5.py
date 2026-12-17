"""Build the E5 training set: the e3_train rows rendered as arm E5 prompts, with E3's certified completions.

Usage: python scripts/build_e5.py

E5 = base model + LoRA trained on retrieval prompts (eval_infer.ARMS["E5"]: E1's user message, i.e. the oracle rule rows
+ "Question:" + the question, with NO system message). For every e3_train row:
  item       = {"prompt": the e3_train prompt, "inci_text": the seed meta inci_text of that row}
  prompt     = eval_infer.user_message(item, "E5")          (the column AutoScientist renders as the user turn)
  completion = the e3_train completion, unchanged
and it is asserted that render_chat(prompt) == build_prompt(item, "E5"), so the training prefix is byte-identical to
what the eval notebook sends for E5 (the chat-template check against the artifact template runs separately in
_local/e5/check_e5_rendering.py, with the tokenizer).
Contamination (all must be 0):
  - trainsets.overlap_checks of the source rows against test_v1, val_v1 and val_multi_v1;
  - no eval item's question appears inside any E5 training prompt;
  - no rule row of a held-out rule (heldout_rules_v1.json) appears in any E5 training prompt's retrieved context.
Writes data/processed/e5_train.jsonl (row_id, lang, task, prompt, completion), e5_train.csv (row_id, prompt,
completion; the AutoScientist upload) and e5_train_checks.json (counts only).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pramaan import eval_infer as ei  # noqa: E402
from pramaan.bench import (HELDOUT_JSON, POOL_PARQUET, SEED_JSONL, SEED_META, SEED_V3_JSONL,  # noqa: E402
                           SEED_V3_META, TEST_JSONL)
from pramaan.trainsets import overlap_checks, train_overlap_checks  # noqa: E402

P = ROOT / "data" / "processed"
FROZEN = {"val_v1": "c73eb1fcc6fe96c3f8f15c4caeb55d6cd7c6e512a1d69d36e4b1a2d27f71e9d7",
          "val_multi_v1": "dad564baf50b249a31ee7aa9de24be4731091b199d3b0f71a7af74a97f956a3f",
          "test_v1": "ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6"}
RULE_IN_LINE = re.compile(r"^- .* -> (EU-[^ |]+) \| ")


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def context_rule_ids(user_msg: str) -> list[str]:
    """Rule ids of the retrieved rows in an E5/E1 user message (the lines before "Question:")."""
    ctx = user_msg.split("\n\nQuestion:\n", 1)[0]
    return [m.group(1) for line in ctx.splitlines() if (m := RULE_IN_LINE.match(line))]


def build() -> tuple[list[dict], dict]:
    for name, sha in FROZEN.items():
        assert hashlib.sha256((P / f"{name}.jsonl").read_bytes()).hexdigest() == sha, f"{name} is not the frozen file"
    assert ei.ARMS["E5"] == {**ei.ARMS["E5"], "adapter": "e5", "system": None, "retrieval": True}
    e3 = jl(P / "e3_train.jsonl")
    meta = {m["row_id"]: m for m in jl(SEED_META) + jl(SEED_V3_META)}
    rows, n_ctx_rows, n_empty_ctx = [], [], 0
    for r in e3:
        m = meta[r["row_id"]]
        item = {"prompt": r["prompt"], "inci_text": m["inci_text"]}
        user = ei.user_message(item, "E5")
        assert ei.render_chat(user) == ei.build_prompt(item, "E5"), r["row_id"]      # training prefix == inference
        assert user.endswith(r["prompt"].strip()) and ei.FORMAT_SPEC not in user
        ids = context_rule_ids(user)
        n_ctx_rows.append(len(ids))
        n_empty_ctx += "(no rule rows found for these names)" in user
        rows.append({"row_id": r["row_id"], "lang": r["lang"], "task": r["task"], "prompt": user,
                     "completion": r["completion"], "context_rule_ids": ids})
    held = set(json.loads(HELDOUT_JSON.read_text(encoding="utf-8"))["rule_ids"])
    seed_prompts = {r["row_id"]: r["prompt"] for r in jl(SEED_JSONL) + jl(SEED_V3_JSONL)}
    pool = pd.read_parquet(POOL_PARQUET, columns=["code", "split"])
    test_pool = set(pool.loc[pool["split"] == "test", "code"])
    src_rows = [{"row_id": r["row_id"], "prompt": r["prompt"]} for r in e3]   # the question prompts (as for E3)
    evals = {"test_v1": jl(TEST_JSONL), "val_v1": jl(P / "val_v1.jsonl"), "val_multi_v1": jl(P / "val_multi_v1.jsonl")}
    checks = {}
    for name, items in evals.items():
        pool_codes = test_pool if name == "test_v1" else {i["source_product_code"] for i in items if i["source_product_code"]}
        c = overlap_checks(src_rows, meta, seed_prompts, items, pool_codes, held)
        e5_prompts = "\n\x00\n".join(r["prompt"] for r in rows)
        c["eval_questions_inside_e5_prompts"] = sum(1 for q in {i["prompt"].strip() for i in items} if q in e5_prompts)
        checks[name] = c
    # eval items vs the E5 training rows (as build_val checks val against training)
    train_codes = {meta[r["row_id"]]["source_product_code"] for r in e3 if meta[r["row_id"]]["source_product_code"]}
    train_t2 = {f"{meta[r['row_id']]['inci_text']}|{meta[r['row_id']]['concentrations']}" for r in e3
                if meta[r["row_id"]]["task"] == "T2"}
    for name, items in evals.items():
        checks[name] |= train_overlap_checks([{"row_id": i["id"], "prompt": i["prompt"]} for i in items],
                                             {i["id"]: i for i in items}, {r["prompt"] for r in rows} | {r["prompt"] for r in e3},
                                             train_codes, train_t2)
    heldout_in_context = sum(1 for r in rows for rid in r["context_rule_ids"] if rid in held)
    rows_with_heldout_context = sum(1 for r in rows if set(r["context_rule_ids"]) & held)
    summary = {
        "rows": len(rows), "task_mix": dict(sorted(Counter(r["task"] for r in rows).items())),
        "langs": dict(Counter(r["lang"] for r in rows)),
        "rendering_identical_to_build_prompt_E5": len(rows),
        "context_rule_rows": {"min": min(n_ctx_rows), "max": max(n_ctx_rows), "mean": round(sum(n_ctx_rows) / len(rows), 2),
                              "rows_without_any_rule_row": n_empty_ctx},
        "distinct_rules_in_context": len({rid for r in rows for rid in r["context_rule_ids"]}),
        "heldout_rules": len(held), "heldout_rule_rows_in_context": heldout_in_context,
        "rows_with_heldout_rule_in_context": rows_with_heldout_context,
        "overlap": checks,
        "completions_identical_to_e3_train": sum(a["completion"] == b["completion"] for a, b in zip(rows, e3)),
    }
    return rows, summary


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    rows, summary = build()
    bad = sum(v for c in summary["overlap"].values() for v in c.values()) + summary["heldout_rule_rows_in_context"]
    print(json.dumps(summary, indent=1))
    if bad:
        print(f"CONTAMINATION: {bad} (nothing written)")
        return 1
    with open(P / "e5_train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("row_id", "lang", "task", "prompt", "completion")}, ensure_ascii=False) + "\n")
    with open(P / "e5_train.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["row_id", "prompt", "completion"])
        for r in rows:
            w.writerow([r["row_id"], r["prompt"], r["completion"]])
    summary["files"] = {n: hashlib.sha256((P / n).read_bytes()).hexdigest() for n in ("e5_train.jsonl", "e5_train.csv")}
    (P / "e5_train_checks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote e5_train.jsonl / .csv / e5_train_checks.json: {len(rows)} rows; {summary['files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
