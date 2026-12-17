"""Write data/processed/fewshot_e0_v1.json: the 3 fixed worked examples of arm E0-3shot (no Adaption calls).

Usage: python scripts/build_fewshot.py
Source: data/processed/s0_train.jsonl (original seed prompt + gold verdict + English template explanation).
Selection (deterministic, no randomness): for each task, the candidates meeting its condition are sorted by
(len(prompt) + len(completion), row_id) and the median one is taken.
  T1: at least one flag and at least one label warning
  T2: at least one over_limit flag
  T5: at least one flag and at least one cannot-verify name
Writes row_ids, the selection rule, the s0_train SHA-256 and the examples (prompt, completion).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan.score import parse_verdict  # noqa: E402

S0 = ROOT / "data" / "processed" / "s0_train.jsonl"
OUT = ROOT / "data" / "processed" / "fewshot_e0_v1.json"
CONDITIONS = {
    "T1": ("at least one flag and at least one label warning", lambda v: bool(v["flags"]) and bool(v["label_warnings"])),
    "T2": ("at least one over_limit flag", lambda v: any(f["verdict"] == "over_limit" for f in v["flags"])),
    "T5": ("at least one flag and at least one cannot-verify name", lambda v: bool(v["flags"]) and bool(v["cannot_verify"])),
}


def select(rows: list[dict]) -> list[dict]:
    out = []
    for task, (_, cond) in CONDITIONS.items():
        cands = [r for r in rows if r["task"] == task and cond(parse_verdict(r["completion"]))]
        cands.sort(key=lambda r: (len(r["prompt"]) + len(r["completion"]), r["row_id"]))
        out.append(cands[len(cands) // 2])
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    rows = [json.loads(l) for l in S0.read_text(encoding="utf-8").splitlines() if l.strip()]
    chosen = select(rows)
    data = {
        "name": "fewshot_e0_v1",
        "arm": "E0-3shot",
        "source": "data/processed/s0_train.jsonl",
        "source_sha256": hashlib.sha256(S0.read_bytes()).hexdigest(),
        "selection": "per task, candidates meeting the condition sorted by (len(prompt)+len(completion), row_id); "
                     "the median candidate",
        "conditions": {t: c[0] for t, c in CONDITIONS.items()},
        "row_ids": [r["row_id"] for r in chosen],
        "examples": [{"row_id": r["row_id"], "task": r["task"], "prompt": r["prompt"], "completion": r["completion"]}
                     for r in chosen],
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {', '.join(f'{r['task']} {r['row_id']}' for r in chosen)}; "
          f"sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
