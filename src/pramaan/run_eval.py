"""Inference outside the notebook kernel: one subprocess per engine run, so GPU memory is released on exit.

The notebook never imports torch or vLLM. It calls evaluate(), which
  1. reuses cached predictions (same items SHA-256, token cap, prompt builder, repetition rule, engine and dtype;
     an fp16 arm whose gate is still waiting for its fp32 repetition check is never reused);
  2. runs `python -m pramaan.run_eval gpu-check` and stops with GPU_BUSY_MSG if any target GPU already has
     more than 1 GiB in use (torch.cuda.mem_get_info per GPU, printed);
  3. phase 1, vLLM float16, data parallel: one worker per GPU (CUDA_VISIBLE_DEVICES=0 / 1), each running a
     different set of arms (longest-processing-time split). Each vLLM worker gets its own flashinfer JIT
     workspace (FLASHINFER_WORKSPACE_BASE, see vllm_jit_env) and worker k+1 starts only after worker k has
     loaded its engine (it writes a ready file) or has exited;
  4. phase 2, one transformers worker in float32 with device_map="auto" across all GPUs, batch HF_FALLBACK_BATCH
     (a batch that runs out of CUDA memory is halved and retried; one item that still does not fit is reported
     with the memory numbers, the dtype is never changed). It runs
       - the short fp32 repetition check for every arm whose fp16 gate saw degenerate repetition, and
       - the full arm for every arm without predictions (fp16 gate failed, vLLM failed to load, or the fp32
         check did not reproduce the fp16 repetition);
  5. returns per-arm status; the notebook then reads only the predictions files.

The gate, per arm, on 5 fixed items (one per task + the longest prompt):
  - empty output, a NaN/inf logprob or logit, or a NaN/inf warning fails the gate on every engine;
  - degenerate repetition (a 20-token span more than 5 times) fails the gate only on the float16 engine and only
    if the same item does not also repeat in float32. In float32, or when float32 reproduces it, it is recorded as
    model behaviour, the arm is kept, and the item is flagged in the predictions (degenerate_repetition) so the
    scorer counts it as wrong. Every full output is checked for repetition the same way.
Gate files: {arm}.gate.{engine}-{dtype}.json; fp32 repetition check: {arm}.repeat-check.{engine}-float32.json.

Errors are never shortened: the full traceback (with chained causes and, for a flashinfer JIT failure, the
complete ninja / compiler output that flashinfer puts in the exception) is printed to the worker log, written to
error_{worker}.txt and put in full in the status file.

Tokenizer per arm (eval_infer.TOKENIZER_POLICY, ArmTokenizers): every engine is given token IDs, never a string to
tokenize. Adapter arms are encoded with their adapter's training tokenizer.json, base arms with AutoTokenizer(base)
(what vLLM loads). vLLM gets vllm.inputs.TokensPrompt; transformers gets the IDs left-padded by hand. The same encoder
measures the prompt lengths before vLLM loads. Each predictions meta records the tokenizer; it is part of the cache key.

vLLM settings for T4 (VLLM_KW): float16, enforce_eager, gpu_memory_utilization 0.85, max_model_len 8192
in both modes (longest rendered prompt of val_v1 and test_v1 + 2048 must fit; asserted before loading), max_num_seqs 64, no image/video inputs,
LoRA with max_lora_rank 16. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set before torch is imported.

`python -m pramaan.run_eval smoke`: load the engine on the visible GPU, generate N gate items per arm, print every
output in full with timings, write smoke_{worker}.json (used by notebooks/pramaan_smoke.ipynb via smoke()).

Plan B (off by default; evaluate(engine="hf16") / smoke(engine="hf16")): transformers in float16, one worker per GPU,
with the flash-linear-attention kernels installed (PLAN_B_PIP) so Qwen3.5's gated-delta-rule layers do not use
transformers' reference PyTorch code. transformers 5.22.2 picks each kernel once, at import
(integrations/hub_kernels.py:1008-1020: import the package, else silently the torch function), so every HF worker
logs which implementation each of the four linear-attention functions resolved to (hf_kernel_report).

Fake mode (--fake / evaluate(fake=True)): the same orchestration and files with made-up outputs and a
simulated pair of GPUs, for the local smoke test. PRAMAAN_FAKE_GATE_FAIL=E1,... makes those arms repeat in
float16 (every gate item, and the first item of a full run); PRAMAAN_FAKE_REPEAT_FP32=E1,... makes them repeat
the same way in float32; PRAMAAN_FAKE_OOM_FP32=E1,... makes their full float32 run raise HfOutOfMemory;
PRAMAAN_FAKE_LOAD_FAIL=vllm-gpu0,... makes those workers' engine load raise a long multi-line error (as a
flashinfer ninja failure does); PRAMAAN_FAKE_GPU_USED_GIB=12.4 simulates a busy GPU 0.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before any torch / vLLM import

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from pramaan import eval_infer as ei  # noqa: E402

GPU_BUSY_MSG = "GPU busy: Run > Restart & clear outputs, then Run All"
GPU_BUSY_GIB = 1.0
EXIT_GPU_BUSY, EXIT_ENGINE_FAILED, EXIT_BAD_INPUT, EXIT_SMOKE_FAILED = 3, 4, 5, 6
MAX_MODEL_LEN = 8192                   # identical for val and test
VLLM_KW = {"dtype": "float16", "enforce_eager": True, "gpu_memory_utilization": 0.85, "max_model_len": MAX_MODEL_LEN,
           "max_num_seqs": 64, "limit_mm_per_prompt": {"image": 0, "video": 0}, "enable_lora": True,
           "max_lora_rank": 16, "max_loras": 1, "seed": 0}
VLLM_CHUNK = 256                       # prompts per generate() call, for progress lines
HF_BATCH_SIZE, HF_FALLBACK_BATCH = 16, 2
PRIMARY = ("vllm", "float16")
FALLBACK = ("hf", "float32")
GATE_N, REPEAT_SPAN, REPEAT_MAX = 5, 20, 5
REPETITION_RULE = f"span{REPEAT_SPAN}>{REPEAT_MAX}"      # recorded in every predictions meta; part of the cache key
SMOKE_N = 5
HF_FAST_BATCH = 8                      # Plan B fp16 batch (halved on CUDA out of memory)

# Plan B pins (verified from package metadata / source on 2026-12-14; vLLM 0.34.0 pins torch==2.14.0 and
# transformers>=5.16.1,<5.23.0):
#   fla-core 0.6.1 (wheel, py3-none-any): requires einops, packaging; extra "cuda": torch>=2.7.0, triton>=3.3.
#     Provides the import name `fla` that transformers loads (hub_kernels.py:1011-1016, ops.gated_delta_rule
#     per _KERNELS_INTERNAL_PATH_MAPPINGS :70-71). Pre-Ampere NVIDIA handling: fla/utils/hardware.py:115
#     IS_TF32_SUPPORTED = capability >= 8, :135-138 sets TRITON_F32_DEFAULT='ieee' "for old nvidia card";
#     ops/gated_delta_rule/chunk_fwd_intra.py:36-51 IEEE precision and smaller blocks without TF32 / Ampere
#     shared memory. No capability floor found. Installed without extras so torch is not touched.
#   causal-conv1d 1.7.0 (sdist only): setup.py:179-180 compiles -gencode arch=compute_75,code=sm_75, but the v1.7.0
#     GitHub release has no prebuilt wheel for torch 2.14 (newest: torch2.10), so installing it compiles from
#     source for 6-9 architectures (setup.py:179-199, no override). Optional: PLAN_B_CAUSAL_CONV1D_PIP.
PLAN_B_PIP = ["fla-core==0.6.1"]
PLAN_B_CAUSAL_CONV1D_PIP = ["--no-build-isolation", "causal-conv1d==1.7.0"]
LINEAR_ATTN_FUNCS = ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule", "causal_conv1d_fn",
                     "causal_conv1d_update")
# Module attribute names to look up for each kernel, first match wins. transformers 5.20.2 and 5.22.2 decorate the
# reference functions torch_chunk_gated_delta_rule / torch_recurrent_gated_delta_rule with
# use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule" / "fused_recurrent_gated_delta_rule", "fla")
# (modeling_qwen3_5.py:286-287 and :423-424 in both wheels); the hub names alone matched nothing, so smoke run 2
# reported "unknown" for both. The hub name is kept as a fallback for builds that bind it at module level.
LINEAR_ATTN_ATTRS = {
    "chunk_gated_delta_rule": ("torch_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
    "fused_recurrent_gated_delta_rule": ("torch_recurrent_gated_delta_rule", "fused_recurrent_gated_delta_rule"),
    "causal_conv1d_fn": ("causal_conv1d_fn",),
    "causal_conv1d_update": ("causal_conv1d_update",),
}
_NONFINITE = re.compile(r"(?<![A-Za-z])(nan|[+-]?inf|infinity)(?![A-Za-z])", re.I)

# flashinfer 0.7.3, flashinfer/jit/env.py:66-70 (read once, when flashinfer is imported):
#   FLASHINFER_BASE_DIR = pathlib.Path(os.getenv("FLASHINFER_WORKSPACE_BASE", pathlib.Path.home().as_posix()))
#   FLASHINFER_CACHE_DIR = FLASHINFER_BASE_DIR / ".cache" / "flashinfer"
# The JIT build dir (cached_ops) and its lock files (cached_ops/tmp/<module>.lock) live under it.
FLASHINFER_WORKSPACE_ENV = "FLASHINFER_WORKSPACE_BASE"
DEFAULT_JIT_ROOT = Path(tempfile.gettempdir()) / "pramaan-flashinfer"

_TAG = "main"


def log(msg: str) -> None:
    print(f"[{_TAG} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def engine_label(engine: str, fake: bool) -> str:
    return f"fake:{engine}" if fake else engine


# --------------------------------------------------------------------------- full error capture

def error_text(e: BaseException) -> str:
    """The complete traceback with chained causes and the full exception message (never shortened)."""
    return "".join(traceback.format_exception(type(e), e, e.__traceback__))


def record_error(err_path: Path, where: str, e: BaseException) -> str:
    """Append the full error to err_path, print it in full to the worker log, return the text."""
    text = error_text(e)
    err_path = Path(err_path)
    err_path.parent.mkdir(parents=True, exist_ok=True)
    with open(err_path, "a", encoding="utf-8") as f:
        f.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} [{_TAG}] {where}\n{text}\n")
    log(f"{where}: full error (also in {err_path.name}):\n{text}")
    return text


# --------------------------------------------------------------------------- GPU memory

def gpu_report(fake: bool = False) -> list[dict]:
    """[{index, name, free_gib, total_gib, used_gib}] from torch.cuda.mem_get_info for every visible GPU."""
    if fake:
        used0 = float(os.environ.get("PRAMAAN_FAKE_GPU_USED_GIB") or 0.3)
        return [{"index": i, "name": "FAKE T4", "total_gib": 14.56, "used_gib": used0 if i == 0 else 0.3,
                 "free_gib": 14.56 - (used0 if i == 0 else 0.3)} for i in range(int(os.environ.get("PRAMAAN_FAKE_GPUS", 2)))]
    import torch
    out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({"index": i, "name": torch.cuda.get_device_name(i), "free_gib": free / 2**30,
                    "total_gib": total / 2**30, "used_gib": (total - free) / 2**30})
    return out


def busy_gpus(report: list[dict], limit_gib: float = GPU_BUSY_GIB) -> list[int]:
    return [g["index"] for g in report if g["used_gib"] > limit_gib]


def print_gpu_report(report: list[dict]) -> None:
    for g in report:
        log(f"GPU {g['index']} {g['name']}: mem_get_info free {g['free_gib']:.2f} GiB / total {g['total_gib']:.2f} GiB "
            f"(used {g['used_gib']:.2f} GiB)")


# --------------------------------------------------------------------------- the sanity gate

def gate_items(items: list[dict], arm: str, n: int = GATE_N) -> list[dict]:
    """5 fixed items: the first item of each task (sorted task order), then the longest prompts for this arm."""
    chosen, seen = [], set()
    for task in sorted({it["task"] for it in items}):
        it = next(i for i in items if i["task"] == task)
        chosen.append(it)
        seen.add(it["id"])
    for it in sorted(items, key=lambda i: (-len(ei.build_prompt(i, arm)), i["id"])):
        if len(chosen) >= n:
            break
        if it["id"] not in seen:
            chosen.append(it)
            seen.add(it["id"])
    return chosen[:n]


def repeated_span(token_ids: list[int], span: int = REPEAT_SPAN, max_repeats: int = REPEAT_MAX) -> bool:
    """True if some span of `span` consecutive tokens occurs more than `max_repeats` times."""
    if len(token_ids) < span * (max_repeats + 1):
        return False
    counts = Counter(tuple(token_ids[i:i + span]) for i in range(len(token_ids) - span + 1))
    return max(counts.values()) > max_repeats


def flag_repetition(outputs: list[dict]) -> list[dict]:
    """Set degenerate_repetition on every output (written to the predictions; the scorer counts it as wrong)."""
    for o in outputs:
        o["degenerate_repetition"] = repeated_span(list(o.get("token_ids") or []))
    return outputs


def gate_findings(items: list[dict], outputs: list[dict], logged: list[str]) -> list[dict]:
    """[{id, kind, reason}], kind in empty / nonfinite / repetition / nonfinite_warning."""
    found = []
    for it, o in zip(items, outputs):
        if not ei.answer_text({"text": o.get("text")}).strip():
            found.append({"id": it["id"], "kind": "empty", "reason": f"{it['id']}: empty output"})
        if o.get("nonfinite"):
            found.append({"id": it["id"], "kind": "nonfinite", "reason": f"{it['id']}: NaN/inf logprob or logit"})
        if repeated_span(list(o.get("token_ids") or [])):
            found.append({"id": it["id"], "kind": "repetition", "reason": f"{it['id']}: degenerate repetition "
                          f"(a {REPEAT_SPAN}-token span occurs more than {REPEAT_MAX} times)"})
    for msg in logged:
        if _NONFINITE.search(msg):
            found.append({"id": None, "kind": "nonfinite_warning", "reason": f"NaN/inf warning: {msg}"})
    return found


def gate_reasons(items: list[dict], outputs: list[dict], logged: list[str]) -> list[str]:
    return [f["reason"] for f in gate_findings(items, outputs, logged)]


def gate_decision(dtype: str, findings: list[dict], fp32_repeats: set[str] | None = None,
                  recorded: dict[str, str] | None = None) -> dict:
    """verdict passed / failed / pending.

    Empty output and NaN/inf fail on every engine. Degenerate repetition fails only in float16, and only for an
    item that does not also repeat in float32 (fp32_repeats: ids that repeated in the fp32 check; None = not
    checked yet -> pending). Repetition in float32, or reproduced by float32, is model behaviour: passed, with
    the ids in model_behaviour. recorded = {id: source} from recorded_fp32_repeats (an earlier float32 run of the
    same prompt that repeated): when every repeating id is recorded, no new fp32 check is needed."""
    hard = [f for f in findings if f["kind"] != "repetition"]
    rep_ids = sorted({f["id"] for f in findings if f["kind"] == "repetition"})
    out = {"verdict": "passed", "reasons": [], "model_behaviour": [], "pending_fp32_check": []}
    if hard:
        return {**out, "verdict": "failed", "reasons": [f["reason"] for f in findings]}
    if not rep_ids:
        return out
    if dtype != "float16":
        return {**out, "model_behaviour": rep_ids,
                "reasons": [f"{i}: degenerate repetition in {dtype}: model behaviour, kept and scored as wrong" for i in rep_ids]}
    if fp32_repeats is None and recorded and all(i in recorded for i in rep_ids):
        return {**out, "model_behaviour": rep_ids,
                "reasons": [f"{i}: degenerate repetition in float16, reproduced in float32 earlier ({recorded[i]}): "
                            "model behaviour, kept and scored as wrong" for i in rep_ids]}
    if fp32_repeats is None:
        return {**out, "verdict": "pending", "pending_fp32_check": rep_ids,
                "reasons": [f"{i}: degenerate repetition in float16; float32 check pending" for i in rep_ids]}
    only16 = [i for i in rep_ids if i not in fp32_repeats]
    if only16:
        return {**out, "verdict": "failed",
                "reasons": [f"{i}: degenerate repetition in float16 only (float32 does not repeat)" for i in only16]}
    return {**out, "model_behaviour": rep_ids,
            "reasons": [f"{i}: degenerate repetition in float16, reproduced in float32: model behaviour, kept and "
                        "scored as wrong" for i in rep_ids]}


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def generate_captured(engine, arm: str, items: list[dict]) -> tuple[list[dict], list[str]]:
    """Generate with gate=True (finite checks on), capturing WARNING+ log records and Python warnings."""
    cap = _Capture()
    logging.getLogger().addHandler(cap)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outs = engine.generate([ei.build_prompt(i, arm) for i in items], adapter_for(arm), arm=arm,
                                   items=items, gate=True)
    finally:
        logging.getLogger().removeHandler(cap)
    return outs, cap.messages + [str(w.message) for w in caught]


FP32_EVIDENCE = ei.ROOT / "data" / "processed" / "fp32_repetition_evidence_v1.json"


def recorded_fp32_repeats(arm: str, items: list[dict], path: Path | None = None) -> dict[str, str]:
    """{item id: source} for items whose degenerate repetition an earlier float32 run already showed, from
    data/processed/fp32_repetition_evidence_v1.json (scripts/record_fp32_evidence.py). An entry counts only if its
    arm, repetition rule and prompt builder match and the SHA-256 of today's rendered prompt equals the recorded one."""
    p = Path(path) if path else FP32_EVIDENCE
    if not p.exists():
        return {}
    ev = json.loads(p.read_text(encoding="utf-8"))
    if ev.get("repetition_rule") != REPETITION_RULE or ev.get("prompt_builder") != ei.PROMPT_BUILDER_VERSION:
        return {}
    by_id = {i["id"]: i for i in items}
    out = {}
    for e in ev.get("fp32_repeats", []):
        it = by_id.get(e["id"])
        if e.get("arm") != arm or it is None:
            continue
        if hashlib.sha256(ei.build_prompt(it, arm).encode("utf-8")).hexdigest() == e.get("prompt_sha256"):
            out[e["id"]] = f"{p.name}: {e['source']}"
    return out


def run_gate(engine, arm: str, items: list[dict], dtype: str) -> dict:
    g_items = gate_items(items, arm)
    outs, logged = generate_captured(engine, arm, g_items)
    findings = gate_findings(g_items, outs, logged)
    d = gate_decision(dtype, findings, recorded=recorded_fp32_repeats(arm, g_items))
    return {"passed": d["verdict"] == "passed", **d, "findings": findings, "item_ids": [i["id"] for i in g_items],
            "outputs": [{"id": i["id"], "text": o.get("text"), "n_output_tokens": o.get("n_output_tokens")}
                        for i, o in zip(g_items, outs)]}


def gate_meta(gate: dict) -> dict:
    return {k: gate.get(k) for k in ("passed", "verdict", "reasons", "item_ids", "model_behaviour", "pending_fp32_check")}


# --------------------------------------------------------------------------- engines

def resolved_implementation(fn) -> str:
    """The function a transformers use_kernel_func_from_hub_with_fallback wrapper calls: the closure variable
    `implementation` (hub_kernels.py:1009-1025), found through the __wrapped__ chain."""
    import inspect
    for _ in range(6):
        if fn is None:
            break
        try:
            nl = inspect.getclosurevars(fn).nonlocals
        except (TypeError, ValueError):
            nl = {}
        if "implementation" in nl:
            impl = nl["implementation"]
            return f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__qualname__', getattr(impl, '__name__', '?'))}"
        fn = getattr(fn, "__wrapped__", None)
    return "unknown"


def hf_kernel_report(module=None) -> dict:
    """{function: implementation, ..., "fast": {function: bool}, "versions": {...}} for Qwen3.5's linear attention."""
    import importlib
    import importlib.metadata as md
    if module is None:
        module = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    found = {f: next((a for a in LINEAR_ATTN_ATTRS[f] if getattr(module, a, None) is not None), None)
             for f in LINEAR_ATTN_FUNCS}
    rep = {f: resolved_implementation(getattr(module, found[f])) if found[f] else "unknown" for f in LINEAR_ATTN_FUNCS}
    rep["fast"] = {f: not (rep[f] == "unknown" or rep[f].startswith("transformers.")) for f in LINEAR_ATTN_FUNCS}
    vers = {}
    for dist in ("transformers", "torch", "triton", "fla-core", "flash-linear-attention", "causal-conv1d"):
        try:
            vers[dist] = md.version(dist)
        except md.PackageNotFoundError:
            vers[dist] = None
    rep["versions"] = vers
    rep["attrs"] = found          # which module attribute each kernel was read from (None: not found)
    return rep


def adapter_for(arm: str):
    a = ei.ARMS[arm]["adapter"]
    return ei.ADAPTERS[a] if a else None


def hf_batches(lengths: list[int], batch_size: int) -> list[list[int]]:
    """Index batches with prompts of similar length together (longest first), to keep left padding small."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


class HfOutOfMemory(RuntimeError):
    """One item does not fit in float32 even alone; the message holds the memory numbers and the original error."""


def run_with_oom_halving(batches: list[list[int]], run_batch, is_oom, free, on_split=None) -> int:
    """Run every index batch in order. free() runs after every batch. A batch that raises an out-of-memory error
    (is_oom) is split in half and both halves are retried, after free(); a single item that still runs out of
    memory raises HfOutOfMemory with on_split's report. Returns the number of splits."""
    queue = [list(b) for b in batches]
    splits = 0
    while queue:
        idx = queue.pop(0)
        oom_text = None
        try:
            run_batch(idx)
        except Exception as e:                                          # noqa: BLE001
            if not is_oom(e):
                raise
            oom_text = error_text(e)          # keep text only: the traceback's frames hold the batch tensors
        free()
        if oom_text is None:
            continue
        if len(idx) == 1:
            raise HfOutOfMemory((on_split(idx, None) if on_split else f"item index {idx[0]}") + "\n" + oom_text)
        h = len(idx) // 2
        queue[:0] = [idx[:h], idx[h:]]
        splits += 1
        if on_split:
            on_split(idx, (idx[:h], idx[h:]))
    return splits


def time_estimate(batch_seconds: float, batch_n: int, batch_max_new: int, n_total: int, batch_size: int,
                  cap: int = ei.MAX_NEW_TOKENS) -> str:
    """Printed after the first batch. A batch runs until its longest output stops, so the time per decoding
    step (batch_seconds / batch_max_new) times the cap bounds every later batch."""
    n_batches = -(-n_total // batch_size)
    per100 = batch_seconds / batch_n * 100
    step = batch_seconds / max(batch_max_new, 1)
    worst = step * cap * n_batches
    return (f"first batch of {batch_n} in {batch_seconds:.0f}s, longest output {batch_max_new} tokens "
            f"({step * 1000:.0f} ms per decoding step) -> about {per100 / 60:.1f} min per 100 items, "
            f"about {per100 * n_total / 100 / 60:.0f} min for {n_total}; upper bound if every batch hits the "
            f"{cap}-token cap: {worst / 60:.0f} min ({step * cap * 100 / batch_size / 60:.1f} min per 100 items)")


def progress_line(done: int, total: int, elapsed: float, out_tokens: int) -> str:
    eta = elapsed / done * (total - done) if done else float("nan")
    return (f"{done}/{total} items · {elapsed / 60:.1f} min · {out_tokens / max(elapsed, 1e-9):.0f} output tokens/s · "
            f"ETA {eta / 60:.1f} min")


def _env_arms(name: str) -> set[str]:
    return {a.strip() for a in (os.environ.get(name) or "").split(",") if a.strip()}


class ArmTokenizers:
    """Per-arm encoders (eval_infer.TOKENIZER_POLICY): encoder(arm)(text) -> token IDs, no special tokens added.
    Adapter arm: tokenizers.Tokenizer.from_file(<adapter>/tokenizer.json), the adapter's training tokenizer.
    Base arm: AutoTokenizer.from_pretrained(base_model), the tokenizer vLLM loads for the base model.
    Each tokenizer is loaded once, on first use."""

    def __init__(self, base_model: str):
        self.base_model = base_model
        self._base = None
        self._files: dict[str, object] = {}

    def base(self):
        if self._base is None:
            from transformers import AutoTokenizer
            self._base = AutoTokenizer.from_pretrained(self.base_model)
        return self._base

    def encoder(self, arm: str):
        t = ei.arm_tokenizer(arm)
        if t["kind"] == "training":
            key = str(t["file"])
            if key not in self._files:
                from tokenizers import Tokenizer
                self._files[key] = Tokenizer.from_file(key)
            tk = self._files[key]
            return lambda text: list(tk.encode(text, add_special_tokens=False).ids)
        tok = self.base()
        return lambda text: list(tok.encode(text, add_special_tokens=False))


def tokenizer_meta(arm: str, fake: bool = False) -> dict:
    """What the predictions meta records about an arm's tokenizer (part of the cache key via "policy")."""
    t = ei.arm_tokenizer(arm)
    if t["kind"] == "training":
        f = Path(t["file"])
        return {"policy": ei.TOKENIZER_POLICY, "kind": "training", "file": f"{f.parent.parent.name}/{f.parent.name}/{f.name}",
                "sha256": ei.sha256_file(f) if f.exists() and not fake else None}
    return {"policy": ei.TOKENIZER_POLICY, "kind": "base", "source": "AutoTokenizer.from_pretrained(base_model)"}


class FakeEngine:
    """Made-up outputs (smoke test only): E3 = gold, E1 = gold on even items, others = no verdict.
    Arms in PRAMAAN_FAKE_GATE_FAIL repeat in float16, arms in PRAMAAN_FAKE_REPEAT_FP32 repeat in float32:
    every item of a gate / check call, and the first item of a full run."""
    dtype_ok = True

    def __init__(self, dtype: str):
        self.dtype = dtype
        self.repeat = _env_arms("PRAMAAN_FAKE_GATE_FAIL" if dtype == "float16" else "PRAMAAN_FAKE_REPEAT_FP32")
        self.oom = _env_arms("PRAMAAN_FAKE_OOM_FP32") if dtype == "float32" else set()

    def generate(self, prompts, adapter_dir=None, *, arm, items, gate=False):
        from pramaan.bench import completion
        if arm in self.oom and not gate:
            raise HfOutOfMemory(f"CUDA out of memory in {self.dtype} with a batch of 1: arm {arm}, item {items[0]['id']} "
                                "(fake). The dtype is not changed. Memory: " + self.memory_report())
        out = []
        for k, it in enumerate(items):
            if arm in self.repeat and (gate or k == 0):
                ids = list(range(20)) * 8
                out.append({"text": "abc " * 160, "finish_reason": "length", "n_output_tokens": len(ids), "token_ids": ids})
                continue
            good = arm == "E3" or (arm == "E1" and k % 2 == 0)
            text = completion(it["gold_full"]) if good else "I am not sure."
            ids = list(range(len(text) // 4))
            out.append({"text": text, "finish_reason": "stop", "n_output_tokens": len(ids), "token_ids": ids})
        return out

    def free(self):
        pass

    def memory_report(self) -> str:
        return "fake engine: no GPU memory"


class VllmEngine:
    def __init__(self, base_model: str, tokenizers: ArmTokenizers | None = None, **overrides):
        from vllm import LLM
        self.kw = {**VLLM_KW, **overrides}
        self.dtype = self.kw["dtype"]
        self.tokenizers = tokenizers or ArmTokenizers(base_model)
        self.llm = LLM(model=base_model, tokenizer=base_model, **self.kw)

    def generate(self, prompts, adapter_dir=None, *, arm, items, gate=False):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest
        encode = self.tokenizers.encoder(arm)          # the arm's own tokenizer; vLLM never tokenizes the prompt
        prompt_ids = [encode(p) for p in prompts]
        prompts = [TokensPrompt(prompt_token_ids=x) for x in prompt_ids]
        params = SamplingParams(**ei.sampling_settings(), **({"logprobs": 1} if gate else {}))
        key = ei.ARMS[arm]["adapter"]
        lora = LoRARequest(key, ei.adapter_int_id(key), str(adapter_dir)) if adapter_dir else None   # one id per adapter
        out, t0, n_tok = [], time.time(), 0
        for s in range(0, len(prompts), VLLM_CHUNK):
            for k, o in enumerate(self.llm.generate(prompts[s:s + VLLM_CHUNK], params, lora_request=lora, use_tqdm=False)):
                if list(o.prompt_token_ids or []) != prompt_ids[s + k]:     # vLLM must run exactly the IDs it was given
                    raise RuntimeError(f"{arm}: vLLM ran different prompt token IDs than the {ei.arm_tokenizer(arm)['kind']} "
                                       f"tokenizer gave (item {s + k}: {len(o.prompt_token_ids or [])} vs "
                                       f"{len(prompt_ids[s + k])} tokens)")
                c = o.outputs[0]
                nonfinite = False
                if gate:
                    lps = [lp.logprob for step in (c.logprobs or []) for lp in step.values()]
                    nonfinite = any(not math.isfinite(v) for v in lps) or (
                        c.cumulative_logprob is not None and not math.isfinite(c.cumulative_logprob))
                out.append({"text": c.text, "finish_reason": c.finish_reason, "n_output_tokens": len(c.token_ids),
                            "token_ids": list(c.token_ids), "nonfinite": nonfinite})
                n_tok += len(c.token_ids)
            if not gate:
                log(f"vllm {arm}: " + progress_line(len(out), len(prompts), time.time() - t0, n_tok))
        return out

    def free(self):
        gc.collect()

    def memory_report(self) -> str:
        import torch
        free, total = torch.cuda.mem_get_info()
        return f"vLLM engine loaded; mem_get_info free {free / 2**30:.2f} / {total / 2**30:.2f} GiB"


def left_pad(seqs: list[list[int]], pad_id: int, torch, device=None) -> dict:
    """{"input_ids", "attention_mask"} for a batch of token-ID lists, padded on the left (as a tokenizer with
    padding_side="left" does)."""
    width = max(len(s) for s in seqs)
    ids = torch.tensor([[pad_id] * (width - len(s)) + list(s) for s in seqs], dtype=torch.long)
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], dtype=torch.long)
    return {"input_ids": ids.to(device) if device is not None else ids,
            "attention_mask": mask.to(device) if device is not None else mask}


class HfEngine:
    """transformers (+ peft), greedy, left padding, batches sorted by length; one model per process.
    Batches of batch_size (default HF_FALLBACK_BATCH = 2); a batch that runs out of CUDA memory is halved and
    retried; memory is freed after every batch. The dtype is never changed."""

    def __init__(self, base_model: str, dtype: str = "float32", device_map="auto", batch_size: int = HF_FALLBACK_BATCH,
                 tokenizers: ArmTokenizers | None = None):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch, self.dtype, self.batch_size = torch, dtype, batch_size
        tdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        self.tokenizers = tokenizers or ArmTokenizers(base_model)
        self.tok = self.tokenizers.base()                # pad / eos ids and decoding; prompts use the arm's encoder
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        try:      # Qwen3.5 is a vision-language checkpoint; the adapter's keys assume model.language_model.*
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=tdtype, device_map=device_map)
        except (ImportError, ValueError, KeyError):
            self.model = AutoModelForCausalLM.from_pretrained(base_model, dtype=tdtype, device_map=device_map)
        self.model.eval()
        self.stop_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.oom_splits = 0
        try:
            self.kernels = hf_kernel_report(sys.modules.get(type(self.model).__module__))
        except Exception as e:                                        # noqa: BLE001
            self.kernels = {"error": error_text(e)}
        log(f"linear-attention kernels: {json.dumps(self.kernels)}")

    def free(self):
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def is_oom(self, e: BaseException) -> bool:
        torch = self.torch
        oom_types = tuple(t for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)) if t)
        return isinstance(e, oom_types) or "CUDA out of memory" in str(e)

    def memory_report(self) -> str:
        torch = self.torch
        parts = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            parts.append(f"GPU {i}: allocated {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB, reserved "
                         f"{torch.cuda.memory_reserved(i) / 2**30:.2f} GiB, peak allocated "
                         f"{torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB, mem_get_info free {free / 2**30:.2f} / "
                         f"{total / 2**30:.2f} GiB")
        placement = Counter(str(v) for v in (getattr(self.model, "hf_device_map", None) or {}).values())
        return "; ".join(parts) + f"; hf_device_map modules per device: {dict(placement)}"

    def _finite_check(self, n):
        torch = self.torch
        from transformers import LogitsProcessor

        class FiniteCheck(LogitsProcessor):
            def __init__(self):
                self.bad = torch.zeros(n, dtype=torch.bool)

            def __call__(self, input_ids, scores):
                self.bad |= (torch.isnan(scores) | torch.isposinf(scores)).any(dim=-1).cpu()
                return scores
        return FiniteCheck()

    def generate(self, prompts, adapter_dir=None, *, arm, items, gate=False):
        from transformers import LogitsProcessorList
        torch, tok = self.torch, self.tok
        model = self.model
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            model.eval()
        device = model.get_input_embeddings().weight.device
        encode = self.tokenizers.encoder(arm)          # the arm's own tokenizer (training tokenizer.json for adapters)
        prompt_ids = [encode(p) for p in prompts]
        lengths = [len(x) for x in prompt_ids]
        batches = hf_batches(lengths, self.batch_size)
        out: list = [None] * len(prompts)
        state = {"t0": time.time(), "done": 0, "n_tok": 0, "first": True}

        def run_batch(idx):
            tb = time.time()
            enc = left_pad([prompt_ids[i] for i in idx], tok.pad_token_id, torch, device)
            check = self._finite_check(len(idx))
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=False, max_new_tokens=ei.MAX_NEW_TOKENS, eos_token_id=self.stop_id,
                                     pad_token_id=tok.pad_token_id, logits_processor=LogitsProcessorList([check]))
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            del enc, gen
            for j, (i, ids) in enumerate(zip(idx, new)):
                ended = self.stop_id in ids
                ids = ids[:ids.index(self.stop_id)] if ended else [t for t in ids if t != tok.pad_token_id]
                out[i] = {"text": tok.decode(ids, skip_special_tokens=False), "finish_reason": "stop" if ended else "length",
                          "n_output_tokens": len(ids), "token_ids": ids, "nonfinite": bool(check.bad[j])}
                state["n_tok"] += len(ids)
            state["done"] += len(idx)
            if gate:
                return
            if state["first"]:
                state["first"] = False
                log(f"hf {arm}: " + time_estimate(time.time() - tb, len(idx), max(out[i]["n_output_tokens"] for i in idx),
                                                  len(prompts), self.batch_size))
            log(f"hf {arm}: batch of {len(idx)} · " + progress_line(state["done"], len(prompts), time.time() - state["t0"],
                                                                     state["n_tok"]))

        def on_split(idx, halves):
            if halves is None:
                i = idx[0]
                return (f"CUDA out of memory in {self.dtype} with a batch of 1: arm {arm}, item {items[i]['id']}, prompt "
                        f"{lengths[i]} tokens, max_new_tokens {ei.MAX_NEW_TOKENS}. The dtype is not changed. Memory: "
                        + self.memory_report())
            log(f"hf {arm}: CUDA out of memory on a batch of {len(idx)} (prompt tokens "
                f"{[lengths[i] for i in idx]}); retrying as {len(halves[0])} + {len(halves[1])}. " + self.memory_report())
            return ""

        try:
            self.oom_splits += run_with_oom_halving(batches, run_batch, self.is_oom, self.free, on_split)
        finally:
            if adapter_dir:
                self.model = model.unload()      # remove the LoRA layers so the next arm sees the plain base
            self.free()
        return out


# --------------------------------------------------------------------------- cache and files

def pred_path(pred_dir: Path, arm: str) -> Path:
    return Path(pred_dir) / f"{arm}.jsonl"


def cached_meta(pred_dir: Path, arm: str, items_sha: str, accepted: list[tuple[str, str]],
                cap: int = ei.MAX_NEW_TOKENS) -> dict | None:
    """The meta of a reusable predictions file: same items SHA-256, token cap, prompt builder, repetition rule,
    tokenizer policy,
    an (engine, dtype) in `accepted`, and a gate that is not waiting for its fp32 repetition check; the file
    must still match its recorded SHA-256."""
    p = pred_path(pred_dir, arm)
    mp = p.with_suffix(".meta.json")
    if not (p.exists() and mp.exists()):
        return None
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    ok = (m.get("dataset_sha256") == items_sha and (m.get("sampling") or {}).get("max_tokens") == cap
          and m.get("prompt_builder") == ei.PROMPT_BUILDER_VERSION and (m.get("engine"), m.get("dtype")) in accepted
          and m.get("repetition_check") == REPETITION_RULE and (m.get("gate") or {}).get("verdict") != "pending"
          and (m.get("tokenizer") or {}).get("policy") == ei.TOKENIZER_POLICY
          and m.get("predictions_sha256") == ei.sha256_file(p))
    return m if ok else None


def write_arm(path: Path, items: list[dict], arm: str, outputs: list[dict], meta: dict) -> str:
    slim = [{k: o.get(k) for k in ("text", "finish_reason", "n_output_tokens", "degenerate_repetition")} for o in outputs]
    return ei.write_predictions(path, items, arm, slim, {**meta, "repetition_check": REPETITION_RULE})


def check_prompt_lengths(prompts_by_arm: dict[str, list[str]], count, max_model_len: int = MAX_MODEL_LEN,
                         cap: int = ei.MAX_NEW_TOKENS) -> dict:
    """Longest rendered prompt (tokens) per arm; raises if longest + cap does not fit in max_model_len.
    count: text -> number of tokens, or {arm: that function} (each arm measured with its own tokenizer)."""
    per_arm = count if isinstance(count, dict) else {a: count for a in prompts_by_arm}
    longest = {a: max(per_arm[a](p) for p in ps) for a, ps in prompts_by_arm.items() if ps}
    worst = max(longest.values()) if longest else 0
    if worst + cap > max_model_len:
        raise AssertionError(f"longest rendered prompt {worst} tokens + {cap} new tokens = {worst + cap} > max_model_len "
                             f"{max_model_len} ({longest})")
    return longest


# --------------------------------------------------------------------------- worker (one process per engine run)

def _load_items(args) -> list[dict] | None:
    items_path = Path(args.items)
    if ei.sha256_file(items_path) != args.items_sha:
        log("items file does not match its SHA-256")
        return None
    return [json.loads(l) for l in items_path.read_text(encoding="utf-8").splitlines() if l.strip()]


FAKE_LOAD_ERROR_TAIL = "FAKE-END-OF-COMPILER-OUTPUT"


def _make_engine(args, label: str, todo_arms: list[str], items: list[dict]):
    if args.fake:
        if args.tag in _env_arms("PRAMAAN_FAKE_LOAD_FAIL"):
            lines = [f"[{k}/3] c++ fake compile step {k} " + "-I/usr/include/fake " * 40 for k in (1, 2, 3)]
            raise RuntimeError("Ninja build failed. Ninja output:\n" + "\n".join(lines)
                               + f"\nFAILED: [code=1] norm.so\n{FAKE_LOAD_ERROR_TAIL}")
        return FakeEngine(args.dtype)
    toks = ArmTokenizers(args.base_model)
    if args.engine == "vllm":
        counts = {a: (lambda enc: (lambda p: len(enc(p))))(toks.encoder(a)) for a in todo_arms}
        longest = check_prompt_lengths({a: [ei.build_prompt(i, a) for i in items] for a in todo_arms}, counts,
                                       args.max_model_len)
        log(f"longest rendered prompt per arm (tokens, each arm's own tokenizer): {longest}; + {ei.MAX_NEW_TOKENS} "
            f"fits in {args.max_model_len}; tokenizers {json.dumps({a: tokenizer_meta(a) for a in todo_arms})}")
        return VllmEngine(args.base_model, tokenizers=toks, max_model_len=args.max_model_len, dtype=args.dtype)
    return HfEngine(args.base_model, dtype=args.dtype, device_map="auto", batch_size=args.batch_size, tokenizers=toks)


def _write_ready(args, label: str, load_s: float) -> None:
    if args.ready_file:
        Path(args.ready_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.ready_file).write_text(json.dumps({"worker": args.tag, "engine": label, "dtype": args.dtype,
                                                     "load_seconds": round(load_s, 1), "time": time.time()}),
                                         encoding="utf-8")
        log(f"engine ready ({load_s:.0f}s to load); wrote {Path(args.ready_file).name}")


def _worker_header(args, label: str) -> None:
    log(f"worker start: engine {label}, dtype {args.dtype}, arms {args.arms}"
        + (f", fp32 repetition check {args.check_arms}" if getattr(args, "check_arms", "") else "")
        + f", CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')}, PYTORCH_CUDA_ALLOC_CONF="
        f"{os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}, {FLASHINFER_WORKSPACE_ENV}="
        f"{os.environ.get(FLASHINFER_WORKSPACE_ENV, '(unset: ~)')}, LIBRARY_PATH={os.environ.get('LIBRARY_PATH', '(unset)')}")


def _gpu_ok(args) -> bool:
    report = gpu_report(args.fake)
    if args.fake and os.environ.get("CUDA_VISIBLE_DEVICES"):
        report = [g for g in report if str(g["index"]) in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    print_gpu_report(report)
    if busy_gpus(report):
        log(GPU_BUSY_MSG)
        return False
    return True


def run_arm(engine, a: str, items: list[dict], args, label: str, pred_dir: Path) -> dict:
    """Gate + full arm. Returns the arm's status."""
    t0 = time.time()
    gate = run_gate(engine, a, items, args.dtype)
    (pred_dir / f"{a}.gate.{label.replace(':', '-')}-{args.dtype}.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8")
    if gate["verdict"] == "failed":
        log(f"{a}: GATE FAILED ({label}, {args.dtype}): " + "; ".join(gate["reasons"]))
        return {"status": "gate_failed", "engine": label, "dtype": args.dtype, "reason": "; ".join(gate["reasons"])}
    for r in gate["reasons"]:
        log(f"{a}: gate note: {r}")
    log(f"{a}: gate {gate['verdict']} on {', '.join(gate['item_ids'])}; running {len(items)} items")
    prompts = [ei.build_prompt(i, a) for i in items]
    outs = flag_repetition(engine.generate(prompts, adapter_for(a), arm=a, items=items))
    secs = time.time() - t0
    adapter = adapter_for(a)
    n_rep = sum(o["degenerate_repetition"] for o in outs)
    meta = {"base_model": args.base_model, "base_model_repo": args.base_repo, "base_model_commit": args.base_revision,
            "engine": label, "dtype": args.dtype, "fake": args.fake,
            "batch_size": args.batch_size if args.engine == "hf" else None,
            "hf_oom_splits": getattr(engine, "oom_splits", None) if args.engine == "hf" else None,
            "hf_kernels": getattr(engine, "kernels", None) if args.engine == "hf" else None,
            "vllm_settings": ({**VLLM_KW, "max_model_len": args.max_model_len} if args.engine == "vllm" else None),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "worker": args.tag,
            "adapter_dir": str(adapter) if adapter else None,
            "adapter_sha256": ei.sha256_file(Path(adapter) / "adapter_model.safetensors") if adapter and not args.fake else None,
            "tokenizer": tokenizer_meta(a, args.fake),
            "sampling": ei.sampling_settings(), "dataset": Path(args.items).name, "dataset_sha256": args.items_sha,
            "prompt_sha256": hashlib.sha256("".join(prompts).encode("utf-8")).hexdigest(),
            "gate": gate_meta(gate), "degenerate_repetition_items": n_rep, "seconds": round(secs, 1),
            "output_tokens": sum(o["n_output_tokens"] for o in outs)}
    sha = write_arm(pred_path(pred_dir, a), items, a, outs, meta)
    log(f"{a}: {len(items)} items in {secs / 60:.1f} min ({secs / len(items) * 100 / 60:.1f} min per 100 items), "
        f"{n_rep} with degenerate repetition (scored as wrong), predictions sha256 {sha}")
    if gate["verdict"] == "pending":
        return {"status": "pending_fp32_check", "engine": label, "dtype": args.dtype, "predictions_sha256": sha,
                "pending_fp32_check": gate["pending_fp32_check"], "reason": "; ".join(gate["reasons"]),
                "seconds": round(secs, 1)}
    return {"status": "ok", "engine": label, "dtype": args.dtype, "predictions_sha256": sha, "seconds": round(secs, 1),
            "gate_notes": gate["reasons"]}


def repeat_check(engine, a: str, items: list[dict], args, label: str, pred_dir: Path) -> tuple[dict, bool]:
    """fp32 check of an fp16 arm whose gate saw degenerate repetition. Returns (status, rerun_in_fp32)."""
    p = pred_path(pred_dir, a)
    mp = p.with_suffix(".meta.json")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("predictions_sha256") != ei.sha256_file(p) or m.get("dataset_sha256") != args.items_sha:
        raise ValueError(f"{a}: fp16 predictions changed after they were written; cannot check them")
    ids = (m.get("gate") or {}).get("pending_fp32_check") or []
    by_id = {i["id"]: i for i in items}
    check_items = [by_id[i] for i in ids]
    t0 = time.time()
    outs, logged = generate_captured(engine, a, check_items)
    fp32_findings = gate_findings(check_items, outs, logged)
    fp32_repeats = {f["id"] for f in fp32_findings if f["kind"] == "repetition"}
    fp16_findings = [{"id": i, "kind": "repetition", "reason": f"{i}: degenerate repetition"} for i in ids]
    d = gate_decision(m["dtype"], fp16_findings, fp32_repeats)
    report = {"arm": a, "fp16_engine": m["engine"], "fp16_dtype": m["dtype"], "checked_ids": ids,
              "fp32_engine": label, "fp32_dtype": args.dtype, "fp32_repeats": sorted(fp32_repeats),
              "fp32_other_findings": [f for f in fp32_findings if f["kind"] != "repetition"],
              "verdict": d["verdict"], "reasons": d["reasons"], "seconds": round(time.time() - t0, 1),
              "outputs": [{"id": i["id"], "text": o.get("text"), "n_output_tokens": o.get("n_output_tokens"),
                           "finish_reason": o.get("finish_reason")} for i, o in zip(check_items, outs)]}
    (pred_dir / f"{a}.repeat-check.{label.replace(':', '-')}-{args.dtype}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    fp16 = {"engine": m["engine"], "dtype": m["dtype"]}
    if d["verdict"] == "passed":
        gate = {**m["gate"], "passed": True, "verdict": "passed", "pending_fp32_check": [],
                "model_behaviour": d["model_behaviour"], "reasons": d["reasons"],
                "fp32_check": {k: report[k] for k in ("fp32_engine", "fp32_dtype", "checked_ids", "fp32_repeats")}}
        mp.write_text(json.dumps({**m, "gate": gate}, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"{a}: float32 reproduces the float16 repetition on {', '.join(ids)}: model behaviour; the float16 "
            "predictions are kept (those items are scored as wrong)")
        return ({"status": "ok", **fp16, "predictions_sha256": m["predictions_sha256"], "seconds": m.get("seconds"),
                 "gate_notes": d["reasons"]}, False)
    for suffix in (".jsonl", ".meta.json"):              # keep the rejected fp16 run as evidence, out of the cache
        src = p if suffix == ".jsonl" else mp
        src.replace(pred_dir / f"{a}.fp16-rejected{suffix}")
    log(f"{a}: FLOAT16 GATE FAILED: " + "; ".join(d["reasons"]) + f"; rerunning {a} in {args.dtype}")
    return ({"status": "gate_failed", **fp16, "reason": "; ".join(d["reasons"]),
             "rejected_predictions": f"{a}.fp16-rejected.jsonl"}, True)


def worker(args) -> int:
    global _TAG
    _TAG = args.tag
    label = engine_label(args.engine, args.fake)
    _worker_header(args, label)
    if not _gpu_ok(args):
        return EXIT_GPU_BUSY
    items = _load_items(args)
    if items is None:
        return EXIT_BAD_INPUT
    pred_dir = Path(args.out_dir)
    err_path = pred_dir / f"error_{args.tag}.txt"
    arms = [a for a in args.arms.split(",") if a]
    checks = [a for a in (args.check_arms or "").split(",") if a]
    status: dict = {}
    todo = []
    for a in arms:
        if cached_meta(pred_dir, a, args.items_sha, [(label, args.dtype)]):
            status[a] = {"status": "cached", "engine": label, "dtype": args.dtype}
            log(f"{a}: cached predictions reused ({label}, {args.dtype})")
        else:
            todo.append(a)
    status_path = pred_dir / f"status_{args.tag}.json"

    def save():
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")

    if not todo and not checks:
        save()
        return 0
    t_load = time.time()
    try:
        engine = _make_engine(args, label, todo or checks, items)
    except Exception as e:                                            # noqa: BLE001
        record_error(err_path, f"engine failed to load ({label}, {args.dtype})", e)
        reason = f"{type(e).__name__}: {e}"
        for a in checks + todo:
            status[a] = {"status": "engine_failed", "engine": label, "dtype": args.dtype, "reason": reason,
                         "error_file": err_path.name}
        save()
        return EXIT_ENGINE_FAILED
    _write_ready(args, label, time.time() - t_load)
    log(engine.memory_report())
    for a in checks:
        try:
            st, rerun = repeat_check(engine, a, items, args, label, pred_dir)
        except Exception as e:                                        # noqa: BLE001
            record_error(err_path, f"{a}: fp32 repetition check failed", e)
            st, rerun = {"status": "check_failed", "engine": label, "dtype": args.dtype,
                         "reason": f"{type(e).__name__}: {e}", "error_file": err_path.name}, False
        engine.free()
        status[a] = st
        save()
        if rerun:
            todo.append(a)
    for a in todo:
        prior = [status[a]] if a in status else []
        try:
            st = run_arm(engine, a, items, args, label, pred_dir)
        except HfOutOfMemory as e:
            record_error(err_path, f"{a}: out of memory ({label}, {args.dtype})", e)
            st = {"status": "oom", "engine": label, "dtype": args.dtype, "reason": str(e), "error_file": err_path.name}
        except Exception as e:                                        # noqa: BLE001
            record_error(err_path, f"{a}: failed ({label}, {args.dtype})", e)
            st = {"status": "arm_failed", "engine": label, "dtype": args.dtype, "reason": f"{type(e).__name__}: {e}",
                  "error_file": err_path.name}
        engine.free()
        status[a] = {**st, **({"history": prior} if prior else {})}
        save()
    save()
    return 0


def smoke_worker(args) -> int:
    """Load the engine, generate args.n gate items per arm, print every output in full, write smoke_{tag}.json."""
    global _TAG
    _TAG = args.tag
    label = engine_label(args.engine, args.fake)
    _worker_header(args, label)
    pred_dir = Path(args.out_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / f"smoke_{args.tag}.json"
    res = {"worker": args.tag, "engine": label, "dtype": args.dtype, "loaded": False,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "flashinfer_workspace_base": os.environ.get(FLASHINFER_WORKSPACE_ENV), "arms": {}}

    def save():
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    if not _gpu_ok(args):
        res["error"] = GPU_BUSY_MSG
        save()
        return EXIT_GPU_BUSY
    items = _load_items(args)
    if items is None:
        return EXIT_BAD_INPUT
    arms = [a for a in args.arms.split(",") if a]
    t_load = time.time()
    try:
        engine = _make_engine(args, label, arms, items)
    except Exception as e:                                            # noqa: BLE001
        res["error"] = record_error(pred_dir / f"error_{args.tag}.txt", f"engine failed to load ({label}, {args.dtype})", e)
        res["load_seconds"] = round(time.time() - t_load, 1)
        save()
        return EXIT_ENGINE_FAILED
    res["loaded"], res["load_seconds"] = True, round(time.time() - t_load, 1)
    res["kernels"] = getattr(engine, "kernels", None)
    _write_ready(args, label, res["load_seconds"])
    log(engine.memory_report())
    ok = True
    for a in arms:
        its = gate_items(items, a, args.n)
        t0 = time.time()
        try:
            outs, logged = generate_captured(engine, a, its)
        except Exception as e:                                        # noqa: BLE001
            res["arms"][a] = {"error": record_error(pred_dir / f"error_{args.tag}.txt", f"{a}: generation failed", e)}
            ok = False
            save()
            continue
        secs = time.time() - t0
        findings = gate_findings(its, outs, logged)
        decision = gate_decision(args.dtype, findings, recorded=recorded_fp32_repeats(a, its))
        n_tok = sum(o["n_output_tokens"] for o in outs)
        log(f"{a}: {len(its)} items in {secs:.1f}s, {n_tok} output tokens ({n_tok / max(secs, 1e-9):.1f} tokens/s)")
        for it, o in zip(its, outs):
            log(f"----- {a} · {it['id']} · {o['n_output_tokens']} tokens · finish {o['finish_reason']} · "
                f"nonfinite {bool(o.get('nonfinite'))}")
            print(o.get("text"), flush=True)
        for f in findings:
            log(f"{a}: finding: {f['reason']}")
        log(f"{a}: gate verdict ({label}, {args.dtype}): {decision['verdict']}"
            + (f" ({'; '.join(decision['reasons'])})" if decision["reasons"] else ""))
        ok &= not any(f["kind"] != "repetition" for f in findings)
        res["arms"][a] = {"seconds": round(secs, 1), "output_tokens": n_tok, "item_ids": [i["id"] for i in its],
                          "tokens_per_second": round(n_tok / max(secs, 1e-9), 1), "findings": findings,
                          "gate": {k: decision[k] for k in ("verdict", "reasons", "model_behaviour", "pending_fp32_check")},
                          "outputs": [{"id": i["id"], "text": o.get("text"), "n_output_tokens": o.get("n_output_tokens"),
                                       "finish_reason": o.get("finish_reason"), "nonfinite": bool(o.get("nonfinite"))}
                                      for i, o in zip(its, outs)]}
        save()
    res["passed"] = ok
    save()
    return 0 if ok else EXIT_SMOKE_FAILED


def gpu_check_main(args) -> int:
    global _TAG
    _TAG = "gpu-check"
    report = gpu_report(args.fake)
    print_gpu_report(report)
    print("GPU_REPORT " + json.dumps(report), flush=True)
    if busy_gpus(report):
        log(GPU_BUSY_MSG)
        return EXIT_GPU_BUSY
    return 0


# --------------------------------------------------------------------------- orchestration (notebook kernel side)

def split_arms(arms: list[str], costs: dict[str, float], n: int) -> list[list[str]]:
    """Longest-processing-time split of arms over n workers (deterministic)."""
    groups, load = [[] for _ in range(max(n, 1))], [0.0] * max(n, 1)
    for a in sorted(arms, key=lambda a: (-costs.get(a, 1.0), arms.index(a))):
        k = load.index(min(load))
        groups[k].append(a)
        load[k] += costs.get(a, 1.0)
    return [sorted(g, key=arms.index) for g in groups if g]


def arm_costs(items: list[dict], arms: list[str]) -> dict[str, float]:
    """Relative cost: prompt characters / 4 + an assumed 300 output tokens per item."""
    return {a: sum(len(ei.build_prompt(i, a)) / 4 + 300 for i in items) for a in arms}


def _cmd(sub: str, *args: str) -> list[str]:
    return [sys.executable, "-m", "pramaan.run_eval", sub, *args]


def _env(data: Path, devices: str | None, jit_dir: Path | None = None, extra: dict | None = None) -> dict:
    env = {**os.environ, "PYTHONPATH": str(Path(data) / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1",
           "PYTHONDONTWRITEBYTECODE": "1",          # never write __pycache__ into the attached dataset folder
           "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = devices
    if jit_dir is not None:
        env.update(vllm_jit_env(jit_dir))
    if extra:
        env.update(extra)
    return env


def vllm_jit_env(jit_dir: Path) -> dict:
    """A private flashinfer JIT workspace for one worker: flashinfer then builds and locks its modules under
    <jit_dir>/.cache/flashinfer/<version>/<arch>/cached_ops (flashinfer/jit/env.py:66-70, 384-396)."""
    Path(jit_dir).mkdir(parents=True, exist_ok=True)
    return {FLASHINFER_WORKSPACE_ENV: str(Path(jit_dir).resolve())}


# FIX 3 (smoke run 2): build flashinfer's "norm" JIT module before any vLLM worker starts, in a subprocess with that
# worker's exact environment, so the worker finds it built. flashinfer 0.7.3 source:
#   vLLM's Qwen3.5 RMSNorm -> flashinfer.norm.gemma_rmsnorm -> get_norm_module() = gen_norm_module().build_and_load()
#     (norm/__init__.py:158-165; gen_norm_module imported from flashinfer.jit.norm at :59)
#   JitSpecNvcc.try_load returns a module only for AOT artifacts (jit/core.py:577-583), so build_and_load always calls
#     build(): write_ninja + run_ninja (core.py:618-640); ninja then does nothing if the outputs are up to date for
#     the same commands. The commands depend on the environment (CUDA arch of the visible GPU, which picks the
#     <version>/<arch> dir, jit/env.py:382-391; FLASHINFER_JIT_DEBUG / FLASHINFER_JIT_VERBOSE switch on debug flags,
#     core.py:761-764), so the prebuild uses the worker's env unchanged and asks for verbose output through
#     build(verbose=True) (run_ninja streams ninja's stdout instead of piping it, cpp_ext.py:433-439), not the env.
# Per-worker workspaces are kept (prebuild once in each): sharing one cache would put both workers back on one
# workspace and one lock dir, the situation the per-worker workspace was introduced to avoid; the cost is one
# extra build of the norm module (about 45 s each in smoke run 2: 15:06:34 -> 15:07:20 and 15:08:08 -> 15:08:52).
PREBUILD_NORM_CODE = r'''
import json, sys, time
t0 = time.time()
from flashinfer.jit.norm import gen_norm_module
spec = gen_norm_module()
print(f"PREBUILD build_dir {spec.build_dir}", flush=True)
spec.build(verbose=True, need_lock=True)
spec.load()
so = spec.jit_library_path
print("PREBUILD_RESULT " + json.dumps({"so": str(so), "exists": so.exists(),
      "bytes": so.stat().st_size if so.exists() else None, "seconds": round(time.time() - t0, 1)}), flush=True)
'''
# the fake prebuild (tests and local notebook runs): writes <workspace>/.cache/flashinfer/fake/75/cached_ops/norm/norm.so
FAKE_PREBUILD_NORM_CODE = r'''
import json, os, pathlib
d = pathlib.Path(os.environ["FLASHINFER_WORKSPACE_BASE"]) / ".cache" / "flashinfer" / "fake" / "75" / "cached_ops" / "norm"
d.mkdir(parents=True, exist_ok=True)
print("ninja: Entering directory " + str(d) + " (FAKE)")
fail = os.environ.get("PRAMAAN_FAKE_PREBUILD_FAIL", "")
if fail and fail in os.environ["FLASHINFER_WORKSPACE_BASE"]:
    print("/usr/bin/ld: cannot find -lcuda: No such file or directory (FAKE)")
    raise SystemExit(1)
(d / "norm.so").write_bytes(b"FAKE")
print("PREBUILD_RESULT " + json.dumps({"so": str(d / "norm.so"), "exists": True, "bytes": 4, "seconds": 0.0}))
'''


class PrebuildFailed(RuntimeError):
    pass


def prebuild_norm(data: Path, jobs: list[dict], fake: bool = False, echo=print) -> dict:
    """Build flashinfer's norm module in every vLLM job's workspace with that job's env (one subprocess per job, in
    order); print the full output; raise PrebuildFailed (with the output) unless norm.so exists afterwards.
    Returns {tag: {exit, so, exists, bytes, seconds, output}}."""
    code = FAKE_PREBUILD_NORM_CODE if fake else PREBUILD_NORM_CODE
    out = {}
    for j in jobs:
        ws = j["env"].get(FLASHINFER_WORKSPACE_ENV)
        if not ws:
            raise PrebuildFailed(f"{j['tag']}: no {FLASHINFER_WORKSPACE_ENV} in the worker environment")
        echo(f"[prebuild {j['tag']}] building flashinfer norm in {ws} with the worker's environment "
             f"(CUDA_VISIBLE_DEVICES={j['env'].get('CUDA_VISIBLE_DEVICES')}, LIBRARY_PATH="
             f"{j['env'].get('LIBRARY_PATH', '(unset)')})")
        t = time.time()
        p = subprocess.run([sys.executable, "-c", code], env=j["env"], capture_output=True, text=True)
        text = (p.stdout or "") + (p.stderr or "")
        echo(f"[prebuild {j['tag']}] exit {p.returncode} in {time.time() - t:.0f}s; full output:\n{text}")
        res = {"exit": p.returncode, "output": text, "so": None, "exists": False}
        for line in text.splitlines():
            if line.startswith("PREBUILD_RESULT "):
                res.update(json.loads(line[len("PREBUILD_RESULT "):]))
        ok = p.returncode == 0 and res["exists"] and res["so"] and Path(res["so"]).exists()
        out[j["tag"]] = res
        if not ok:
            raise PrebuildFailed(f"{j['tag']}: flashinfer norm prebuild failed (exit {p.returncode}); norm.so "
                                 f"{'missing' if not res['exists'] else res['so']}. Full output:\n{text}")
        echo(f"[prebuild {j['tag']}] OK: {res['so']} exists ({res['bytes']} bytes)")
    return out


def run_jobs(jobs: list[dict], echo=print, poll: float = 2.0, timeout_min: float | None = None) -> dict[str, int]:
    """Run jobs (dict: tag, cmd, env, log[, after]) and echo their log lines as they arrive; wait for all.
    A job with after = {"tag": t, "ready": path} starts only once that path exists or job t has exited (so the
    next vLLM worker loads only after the previous one has its engine). A job running longer than timeout_min
    (from its own start) is killed (return code -9). Returns {tag: return code}."""
    procs, pending, started_at = {}, [j for j in jobs], {}
    codes: dict[str, int] = {}

    def start(j):
        Path(j["log"]).parent.mkdir(parents=True, exist_ok=True)
        fh = open(j["log"], "w", encoding="utf-8")
        procs[j["tag"]] = (subprocess.Popen(j["cmd"], env=j["env"], stdout=fh, stderr=subprocess.STDOUT), fh, j["log"], 0)
        started_at[j["tag"]] = time.time()

    def startable(j):
        a = j.get("after")
        if not a:
            return True, ""
        if Path(a["ready"]).exists():
            return True, f"{a['tag']} engine ready"
        if a["tag"] in codes:
            return True, f"{a['tag']} exited with code {codes[a['tag']]}"
        return False, ""

    try:
        while pending or len(codes) < len(procs):
            for j in list(pending):
                go, why = startable(j)
                if go:
                    if why:
                        echo(f"[{j['tag']}] starting after {why}")
                    start(j)
                    pending.remove(j)
                elif j.get("after") and not j.get("_announced"):
                    echo(f"[{j['tag']}] waiting for {j['after']['tag']} to load its engine")
                    j["_announced"] = True
            time.sleep(poll)
            for tag, (p, fh, lp, pos) in list(procs.items()):
                with open(lp, encoding="utf-8", errors="replace") as f:
                    f.seek(pos)
                    chunk = f.read()
                    procs[tag] = (p, fh, lp, f.tell())
                for line in chunk.splitlines():
                    if line.startswith("[") or "Error" in line or "error" in line or "Traceback" in line:
                        echo(line)
                if tag in codes:
                    continue
                if p.poll() is not None:
                    codes[tag] = p.returncode
                    fh.close()
                elif timeout_min and time.time() - started_at[tag] > timeout_min * 60:
                    p.kill()
                    p.wait()
                    codes[tag] = -9
                    fh.close()
                    echo(f"[{tag}] killed after {timeout_min} min")
    except KeyboardInterrupt:
        for p, fh, _, _ in procs.values():
            p.kill()
        raise
    return codes


def gpu_check(data: Path, fake: bool, echo=print) -> tuple[int, list[dict]]:
    p = subprocess.run(_cmd("gpu-check", *(["--fake"] if fake else [])), env=_env(data, None),
                       capture_output=True, text=True)
    report = []
    for line in p.stdout.splitlines():
        if line.startswith("GPU_REPORT "):
            report = json.loads(line[len("GPU_REPORT "):])
        else:
            echo(line)
    if p.returncode not in (0, EXIT_GPU_BUSY):
        echo(p.stderr)
    return p.returncode, report


def staggered_vllm_jobs(sub: str, groups: list[list[str]], common: list[str], data: Path, log_dir: Path,
                        ready_dir: Path, jit_root: Path | None, prefix: str = "vllm", extra_env: dict | None = None,
                        gpus: list[int] | None = None) -> list[dict]:
    """One job per GPU (gpus[k], default k); job k+1 waits for job k's ready file. vLLM jobs (jit_root given) each
    get their own flashinfer workspace; extra_env (e.g. the linker fix) goes to these jobs only."""
    jobs = []
    for k, g in enumerate(groups):
        gi = gpus[k] if gpus else k
        tag = f"{prefix}-gpu{gi}"
        ready = Path(ready_dir) / f"ready_{tag}.json"
        if ready.exists():
            ready.unlink()
        job = {"tag": tag, "arms": g, "log": Path(log_dir) / f"{tag}.log",
               "cmd": _cmd(sub, "--tag", tag, "--arms", ",".join(g), "--ready-file", str(ready), *common),
               "env": _env(data, str(gi), Path(jit_root) / tag if jit_root else None, extra_env)}
        if jobs:
            job["after"] = {"tag": jobs[-1]["tag"], "ready": str(jobs[-1]["ready"])}
        job["ready"] = ready
        jobs.append(job)
    return jobs


def evaluate(*, data: Path, items_path: Path, items_sha: str, arms: list[str], pred_dir: Path, base_model: str | None,
             base_repo: str, base_revision: str, engine: str = "vllm", fake: bool = False, log_dir: Path,
             max_model_len: int = MAX_MODEL_LEN, timeout_min: float | None = None, echo=print,
             jit_root: Path | None = None, worker_env: dict | None = None, prebuild: bool = True,
             worker_groups: list[list[str]] | None = None) -> dict:
    """Run every arm without reusable predictions (see the module docstring). Raises SystemExit(GPU_BUSY_MSG).
    engine: "vllm" (phase 1 vLLM fp16), "hf16" (Plan B: phase 1 transformers fp16 per GPU) or "hf" (fp32 only).
    worker_env: extra environment for the phase-1 vLLM workers only (e.g. kaggle_diag's LIBRARY_PATH fix).
    prebuild: build flashinfer's norm module in each vLLM worker's workspace first (prebuild_norm; raises
    PrebuildFailed before any worker starts if it cannot be built).
    worker_groups: fixed phase-1 arm groups, one list per GPU, in GPU order (they must cover `arms` exactly); used
    when at least that many GPUs are visible, otherwise split_arms decides. None: split_arms decides."""
    if worker_groups is not None and sorted(a for g in worker_groups for a in g) != sorted(arms):
        raise ValueError(f"worker_groups {worker_groups} must cover the arms {arms} exactly once")
    pred_dir, log_dir = Path(pred_dir), Path(log_dir)
    jit_root = Path(jit_root) if jit_root else DEFAULT_JIT_ROOT
    pred_dir.mkdir(parents=True, exist_ok=True)
    phase1 = engine in ("vllm", "hf16")
    primary = (engine_label("vllm" if engine == "vllm" else "hf", fake), "float16" if phase1 else "float32")
    fallback = (engine_label(FALLBACK[0], fake), FALLBACK[1])
    accepted = [primary, fallback]
    result = {"gpus": [], "plan": {}, "arms": {}}
    todo = []
    for a in arms:
        m = cached_meta(pred_dir, a, items_sha, accepted)
        if m:
            result["arms"][a] = {"status": "cached", "engine": m["engine"], "dtype": m["dtype"],
                                 "predictions_sha256": m["predictions_sha256"], "gate": m.get("gate")}
        else:
            todo.append(a)
    if not todo:
        return result
    code, report = gpu_check(data, fake, echo)
    result["gpus"] = report
    if code == EXIT_GPU_BUSY:
        raise SystemExit(GPU_BUSY_MSG)
    if code != 0 or not report:
        raise RuntimeError(f"gpu-check failed (exit {code}); no GPU visible?")
    items = [json.loads(l) for l in Path(items_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    common = ["--items", str(items_path), "--items-sha", items_sha, "--out-dir", str(pred_dir),
              "--base-model", str(base_model), "--base-repo", base_repo, "--base-revision", str(base_revision),
              "--max-model-len", str(max_model_len)] + (["--fake"] if fake else [])
    statuses: dict = {}

    def collect(tags):
        """Merge each worker's status file into statuses; earlier statuses of an arm move into its history."""
        reported = set()
        for t in tags:
            sp = pred_dir / f"status_{t}.json"
            if sp.exists():
                for a, st in json.loads(sp.read_text(encoding="utf-8")).items():
                    reported.add(a)
                    prev = statuses.get(a)
                    hist = (prev.get("history", []) + [{k: v for k, v in prev.items() if k != "history"}]) if prev else []
                    own = [h for h in st.pop("history", []) if h not in hist]   # e.g. the fp32 check before a rerun
                    statuses[a] = {**st, "history": hist + own}
        return reported

    for sp in pred_dir.glob("status_*.json"):
        sp.unlink()
    remaining, pending = list(todo), []
    if phase1:
        if worker_groups is not None and len(report) >= len(worker_groups):
            groups = [g for g in ([a for a in grp if a in todo] for grp in worker_groups) if g]
        else:
            groups = split_arms(todo, arm_costs(items, todo), len(report))
        if engine == "vllm":
            jobs = staggered_vllm_jobs("worker", groups, ["--engine", "vllm", "--dtype", "float16", *common], data,
                                       log_dir, pred_dir, jit_root, extra_env=worker_env)
            if prebuild:
                result["prebuild"] = {t: {k: v for k, v in r.items() if k != "output"}
                                      for t, r in prebuild_norm(data, jobs, fake=fake, echo=echo).items()}
        else:
            jobs = staggered_vllm_jobs("worker", groups, ["--engine", "hf", "--dtype", "float16", "--batch-size",
                                                          str(HF_FAST_BATCH), *common], data, log_dir, pred_dir, None,
                                       prefix="hf16")
        for j in jobs:
            result["plan"][j["tag"]] = j["arms"]
        codes = run_jobs(jobs, echo=echo, timeout_min=timeout_min)
        if EXIT_GPU_BUSY in codes.values():
            raise SystemExit(GPU_BUSY_MSG)
        collect([j["tag"] for j in jobs])
        for j in jobs:
            for a in j["arms"]:
                if a not in statuses:
                    statuses[a] = {"status": "worker_failed", "engine": primary[0], "dtype": primary[1],
                                   "reason": f"worker exit code {codes[j['tag']]}; see {j['log']}", "history": []}
        pending = [a for a in todo if statuses.get(a, {}).get("status") == "pending_fp32_check"]
        remaining = [a for a in todo if statuses.get(a, {}).get("status") not in ("ok", "cached", "pending_fp32_check")]
    if remaining or pending:
        tag = "hf-fp32"
        result["plan"][tag] = remaining + [f"{a} (fp32 repetition check)" for a in pending]
        all_gpus = ",".join(str(g["index"]) for g in report)
        job = {"tag": tag, "cmd": _cmd("worker", "--tag", tag, "--engine", "hf", "--dtype", "float32",
                                       "--batch-size", str(HF_FALLBACK_BATCH), "--arms", ",".join(remaining),
                                       "--check-arms", ",".join(pending), *common),
               "env": _env(data, all_gpus), "log": log_dir / f"{tag}.log"}
        codes = run_jobs([job], echo=echo, timeout_min=timeout_min)
        if codes[tag] == EXIT_GPU_BUSY:
            raise SystemExit(GPU_BUSY_MSG)
        reported = collect([tag])
        for a in remaining + pending:
            if a not in reported:                                       # the fp32 worker wrote nothing for it
                prev = statuses.get(a)
                hist = (prev.get("history", []) + [{k: v for k, v in prev.items() if k != "history"}]) if prev else []
                statuses[a] = {"status": "worker_failed", "engine": fallback[0], "dtype": fallback[1],
                               "reason": f"worker exit code {codes[tag]}; see {job['log']}", "history": hist}
    for a in todo:
        result["arms"][a] = statuses.get(a, {"status": "missing"})
    return result


def smoke(*, data: Path, items_path: Path, items_sha: str, arms: list[str], out_dir: Path, base_model: str | None,
          fake: bool = False, log_dir: Path, n: int = SMOKE_N, max_model_len: int = MAX_MODEL_LEN,
          timeout_min: float | None = 30, echo=print, jit_root: Path | None = None, engine: str = "vllm",
          gpus: list[int] | None = None, worker_env: dict | None = None, prebuild: bool = True) -> dict:
    """engine "vllm": vLLM float16 on GPU 0, then GPU 1 (started once GPU 0's engine is loaded), each with its own
    flashinfer workspace and worker_env; before any worker starts, flashinfer's norm module is built in each
    workspace (prebuild_norm; raises PrebuildFailed with the full output if norm.so is not there afterwards).
    engine "hf16" (Plan B): transformers float16 on `gpus` (default [0]). `gpus` also limits the vLLM workers.
    n gate items per arm on each. Returns {gpus, codes, workers: {tag: smoke json}, logs}."""
    out_dir, log_dir = Path(out_dir), Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code, report = gpu_check(data, fake, echo)
    if code == EXIT_GPU_BUSY:
        raise SystemExit(GPU_BUSY_MSG)
    if code != 0 or not report:
        raise RuntimeError(f"gpu-check failed (exit {code}); no GPU visible?")
    common = ["--items", str(items_path), "--items-sha", items_sha, "--out-dir", str(out_dir), "--base-model",
              str(base_model), "--max-model-len", str(max_model_len), "--n", str(n)] + (["--fake"] if fake else [])
    if engine == "vllm":
        use = list(gpus) if gpus else [g["index"] for g in report]      # default: every GPU
        common += ["--engine", "vllm", "--dtype", "float16"]
        jit, prefix, extra = (Path(jit_root) if jit_root else DEFAULT_JIT_ROOT), "vllm", worker_env
    else:
        use = list(gpus) if gpus else [report[0]["index"]]
        common += ["--engine", "hf", "--dtype", "float16", "--batch-size", str(HF_FAST_BATCH)]
        jit, prefix, extra = None, "hf16", None
    for g in use:
        p = out_dir / f"smoke_{prefix}-gpu{g}.json"
        if p.exists():
            p.unlink()
    jobs = staggered_vllm_jobs("smoke", [list(arms) for _ in use], common, data, log_dir, out_dir, jit, prefix=prefix,
                               extra_env=extra, gpus=use)
    t0 = time.time()
    prebuilt = prebuild_norm(data, jobs, fake=fake, echo=echo) if engine == "vllm" and prebuild else {}
    codes = run_jobs(jobs, echo=echo, timeout_min=timeout_min)
    workers = {}
    for j in jobs:
        sp = out_dir / f"smoke_{j['tag']}.json"
        workers[j["tag"]] = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    return {"engine": engine, "gpus": [g for g in report if g["index"] in use], "codes": codes, "workers": workers,
            "seconds": round(time.time() - t0, 1), "logs": {j["tag"]: str(j["log"]) for j in jobs},
            "prebuild": {t: {k: v for k, v in r.items() if k != "output"} for t, r in prebuilt.items()}}


# --------------------------------------------------------------------------- CLI

def _common_worker_args(w) -> None:
    w.add_argument("--tag", required=True)
    w.add_argument("--arms", required=True)
    w.add_argument("--items", required=True)
    w.add_argument("--items-sha", required=True)
    w.add_argument("--out-dir", required=True)
    w.add_argument("--base-model", required=True)
    w.add_argument("--base-repo", default="")
    w.add_argument("--base-revision", default="")
    w.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    w.add_argument("--ready-file", default="")
    w.add_argument("--fake", action="store_true")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pramaan.run_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu-check")
    g.add_argument("--fake", action="store_true")
    w = sub.add_parser("worker")
    _common_worker_args(w)
    w.add_argument("--engine", choices=["vllm", "hf"], required=True)
    w.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], required=True)
    w.add_argument("--check-arms", default="")
    w.add_argument("--batch-size", type=int, default=HF_FALLBACK_BATCH)
    s = sub.add_parser("smoke")
    _common_worker_args(s)
    s.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    s.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    s.add_argument("--batch-size", type=int, default=HF_FAST_BATCH)
    s.add_argument("--n", type=int, default=SMOKE_N)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    if args.cmd == "gpu-check":
        return gpu_check_main(args)
    try:
        return worker(args) if args.cmd == "worker" else smoke_worker(args)
    except BaseException as e:                                        # noqa: BLE001
        if not isinstance(e, SystemExit):
            record_error(Path(args.out_dir) / f"error_{args.tag}.txt", "worker crashed", e)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
