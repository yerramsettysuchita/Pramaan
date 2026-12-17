"""Record which gate items already repeat in float32, from Kaggle logs (FIX 4 after smoke run 2). No GPU, no network.

Usage: python scripts/record_fp32_evidence.py
Inputs (read only):
  _audit/kaggle_run1/predictions/val/E0.gate.hf-float32.json   run 1: transformers float32 gate outputs for E0 (5 items)
  _audit/kaggle_smoke2/pramaan-smoke.log                        smoke run 2: Plan B transformers float16 outputs for
                                                                 the same 5 E0 items (the worker log dump, where every
                                                                 output is printed in full after its "----- E0 · id" line)
Output: data/processed/fp32_repetition_evidence_v1.json
  comparison: per item, tokens and SHA-256 of both texts and whether they are byte-identical (the float16 text is
              rebuilt from the log lines: the Kaggle prefix "<time>s <line> " is removed and the lines are joined
              with "\\n"; print() added the final newline, which is not part of the text)
  fp32_repeats: items whose run-1 float32 gate reported degenerate repetition, with the SHA-256 of the prompt as
              eval_infer.build_prompt renders it today. pramaan.run_eval.recorded_fp32_repeats accepts an entry only
              when that prompt hash, the repetition rule and the prompt builder version still match.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pramaan import eval_infer as ei  # noqa: E402
from pramaan import run_eval as rv  # noqa: E402

FP32_GATE = ROOT / "_audit" / "kaggle_run1" / "predictions" / "val" / "E0.gate.hf-float32.json"
SMOKE_LOG = ROOT / "_audit" / "kaggle_smoke2" / "pramaan-smoke.log"
OUT = ROOT / "data" / "processed" / "fp32_repetition_evidence_v1.json"
ARM, TAG = "E0", "hf16-gpu0"
PREFIX = re.compile(r"^\S+s (\d+) ?(.*)$")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fp16_outputs(log_text: str, tag: str = TAG, arm: str = ARM) -> dict[str, dict]:
    """{id: {n_output_tokens, finish, text, log_lines}} from the LAST dump of the worker log in the notebook log."""
    lines = [PREFIX.match(l) for l in log_text.split("\n")]
    rows = [(int(m.group(1)), m.group(2)) for m in lines if m]
    start = max(i for i, (_, c) in enumerate(rows) if c.startswith("=" * 30 + f" {tag} log:"))
    hdr = re.compile(rf"^\[{re.escape(tag)} [\d:]+\] ----- {re.escape(arm)} · (\S+) · (\d+) tokens · finish (\S+)")
    out, cur = {}, None
    for n, c in rows[start + 1:]:
        m = hdr.match(c)
        if m:
            cur = m.group(1)
            out[cur] = {"n_output_tokens": int(m.group(2)), "finish": m.group(3), "lines": [], "first": n + 1, "last": n}
            continue
        if c.startswith("[") or c.startswith("=" * 30):
            cur = None
            if c.startswith("=" * 30):
                break
            continue
        if cur:
            out[cur]["lines"].append(c)
            out[cur]["last"] = n
    for v in out.values():
        v["text"] = "\n".join(v.pop("lines"))
        v["log_lines"] = f"{v.pop('first')}-{v.pop('last')}"
    return out


def main() -> int:
    gate = json.loads(FP32_GATE.read_text(encoding="utf-8"))
    log_text = SMOKE_LOG.read_text(encoding="utf-8")
    fp16 = fp16_outputs(log_text)
    items = {json.loads(l)["id"]: json.loads(l) for l in
             (ROOT / "data" / "processed" / "val_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    rep_ids = {r.split(":")[0] for r in gate.get("reasons", []) if "degenerate repetition" in r}
    ident = json.loads((ROOT / "data" / "processed" / "base_model_identity_v1.json").read_text(encoding="utf-8"))
    comparison, repeats = [], []
    for o in gate["outputs"]:
        i = o["id"]
        s = fp16.get(i)
        row = {"id": i, "prompt_sha256": sha(ei.build_prompt(items[i], ARM)),
               "fp32_tokens": int(o["n_output_tokens"]), "fp32_text_sha256": sha(o["text"]),
               "fp16_tokens": s["n_output_tokens"] if s else None, "fp16_finish": s["finish"] if s else None,
               "fp16_text_sha256": sha(s["text"]) if s else None, "fp16_log_lines": s["log_lines"] if s else None,
               "byte_identical": bool(s) and s["text"] == o["text"]}
        comparison.append(row)
        if i in rep_ids:
            repeats.append({"arm": ARM, "id": i, "prompt_sha256": row["prompt_sha256"],
                            "fp32_text_sha256": row["fp32_text_sha256"], "fp32_tokens": row["fp32_tokens"],
                            "fp16_byte_identical": row["byte_identical"],
                            "source": "Kaggle run 1, transformers float32 gate (E0.gate.hf-float32.json)"})
    ev = {
        "repetition_rule": rv.REPETITION_RULE, "prompt_builder": ei.PROMPT_BUILDER_VERSION,
        "items": "val_v1.jsonl", "items_sha256": hashlib.sha256((ROOT / "data/processed/val_v1.jsonl").read_bytes()).hexdigest(),
        "base_model": "Qwen/Qwen3.5-4B", "base_revision": ident["repos"]["Qwen/Qwen3.5-4B"]["commit"],
        "fp32_source": {"file": FP32_GATE.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(FP32_GATE.read_bytes()).hexdigest(),
                        "engine": "transformers (run 1, reference PyTorch linear-attention kernels: fallback warnings for chunk_gated_delta_rule and fused_recurrent_gated_delta_rule at _audit/kaggle_run1/logs/val/hf-fp32.log lines 6 and 8)",
                        "dtype": "float32",
                        "reasons": gate.get("reasons")},
        "fp16_source": {"file": SMOKE_LOG.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(SMOKE_LOG.read_bytes()).hexdigest(),
                        "engine": "transformers 5.20.2 (smoke run 2, Plan B worker hf16-gpu0; fla-core 0.6.1 installed; the log has "
                                  "fallback warnings only for causal_conv1d (lines 1572-1573, 1613-1614), none for the "
                                  "gated-delta functions, so these most likely ran on fla kernels; the run's kernel "
                                  "report said unknown because of a name lookup bug, fixed after the run)",
                        "dtype": "float16"},
        "comparison": comparison,
        "fp32_repeats": repeats,
        "note": "The float16 side is transformers, not vLLM: vLLM did not load in smoke run 2. The gate question is "
                "whether float32 reproduces a float16 repetition; run 1 shows float32 repeating on val-T1-0011.",
    }
    OUT.write_text(json.dumps(ev, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in comparison:
        print(f"{r['id']}: fp32 {r['fp32_tokens']} tokens, fp16 {r['fp16_tokens']} tokens ({r['fp16_finish']}), "
              f"byte-identical {r['byte_identical']}")
    print(f"fp32 repeats: {[r['id'] for r in repeats]}")
    print(f"wrote {OUT.relative_to(ROOT)} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
