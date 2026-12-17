"""Write kaggle/notebooks/pramaan_smoke.ipynb: a short Kaggle check that vLLM loads and generates on each T4.

Usage: python scripts/build_smoke_notebook.py   (scripts/build_kaggle_upload.py runs it)
Run it on Kaggle (GPU T4 x2, internet on) with pramaan-code and pramaan-adapters attached, BEFORE any full run.
Order (FIX 2 after smoke run 2: fail fast):
  1. configuration, then the dataset check in the same first cell: both datasets found by the dataset_name in their
     MANIFEST.json anywhere under /kaggle/input, every file's SHA-256 checked (standard library only; build_notebook
     DISCOVER);
  2. pramaan.kaggle_diag FIRST, before pip installs vLLM and before the model download (it needs only nvcc and c++
     from the base image): toolchain, an nvcc sm_75 + flashinfer-style link test, and when the link cannot find
     -lcuda the driver-library search (ctypes + /proc/self/maps, 7 directories, ldconfig) and the private
     libcuda.so shim with a retry. If the link still fails, the notebook stops here with the full linker output;
  3. installs and versions, then the base model at the pinned commit;
  4. flashinfer's norm module is built once in each vLLM worker's own workspace with that worker's environment
     (run_eval.prebuild_norm, full ninja output, norm.so must exist), then vLLM float16 on GPU 0, then on GPU 1
     (started once GPU 0's engine is loaded): 5 val_v1 items per arm (E0, E3) on each, every output in full;
  4b. the per-arm tokenizer on the GPU (Option A): E4 on 5 Hindi / Telugu val_multi_v1 items + 5 val_v1 items on GPU 0.
     vLLM gets token IDs from E4's training tokenizer.json; the worker raises if vLLM's prompt_token_ids differ from
     them. Before it runs, the cell shows that exactly the 5 hi/te prompts tokenize differently under vLLM's own text
     tokenization (so the run exercises the fix) and the 5 val_v1 prompts do not;
  5. Plan B (RUN_PLAN_B, off: 11.9 tokens/s in smoke run 2 is too slow for full runs).
It reads val_v1 and val_multi_v1 only (never test_v1; an attached pramaan-test stops the first cell). Target: under
15 minutes.
Local check without a GPU: python scripts/run_notebook_local.py --notebook smoke (PRAMAAN_ENGINE=fake).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_notebook import DISCOVER, NOTEBOOK_DIR, code, md  # noqa: E402

OUT = NOTEBOOK_DIR / "pramaan_smoke.ipynb"

CELLS = [
    md("""
# Pramaan · Kaggle smoke test

Attach **pramaan-code** and **pramaan-adapters**; GPU T4 x2; internet on. The first code cell finds both datasets by
the `dataset_name` in their `MANIFEST.json` and checks every file's SHA-256; on any problem it stops with `STOP:` and
lists what is under `/kaggle/input`.

1. **Linker diagnosis first** (before `pip install vllm` and before the model download, so a failure costs about a
   minute): toolchain listing, then a one-kernel `.cu` compiled with `nvcc -arch=sm_75` and linked exactly like
   flashinfer's JIT (`-shared -L…/lib64 -L…/lib64/stubs -lcudart -lcuda`). If that link cannot find `-lcuda`: find the
   real driver library (`ctypes.CDLL("libcuda.so.1")` + `/proc/self/maps`, 7 directories, the ldconfig cache), a
   private `libcuda.so` symlink to it, a retry, and `LIBRARY_PATH` for the vLLM workers only. **If the link still
   fails, the notebook stops here** with the full linker output.
2. Installs, versions, the base model at the pinned commit.
3. **flashinfer norm prebuild**: built once in each vLLM worker's own workspace with that worker's environment, full
   ninja output, `norm.so` must exist. Then **vLLM** (float16) on **GPU 0**, then on **GPU 1** (started only after
   GPU 0's engine has loaded): **5 val_v1 items per arm (E0, E3)** on each GPU, every output in full.
4. **Per-arm tokenizer on the GPU**: **E4 on 5 Hindi / Telugu val_multi_v1 items + 5 val_v1 items** (GPU 0). vLLM is
   given token IDs from the adapter's training `tokenizer.json`; the worker stops if vLLM ran other IDs.
5. **Plan B** (`RUN_PLAN_B`, off: 11.9 tokens/s in smoke run 2 is too slow for full runs): transformers float16 with
   `fla-core`, 5 E0 items with the gate on GPU 0.

val_v1 and val_multi_v1 only: this notebook never reads test_v1. The vLLM check must pass before any full run of
`pramaan_eval.ipynb`. Target: under 15 minutes.
"""),
    code(r'''
# ---- configuration -------------------------------------------------------------------------
import os, sys, json, glob, hashlib, time, subprocess
from pathlib import Path

T_START = time.time()
SMOKE_ARMS = ["E0", "E3"]
N_ITEMS = 5
TOK_SMOKE_ARM = "E4"          # per-arm tokenizer check on the GPU: 5 hi/te val_multi_v1 items + 5 val_v1 items
TARGET_MIN = 15
ENGINE = os.environ.get("PRAMAAN_ENGINE", "vllm")   # "vllm" | "fake" (local check only)
FAKE = ENGINE == "fake"
BASE_MODEL = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VLLM_SPEC = "vllm==0.34.0"
# transformers fp16 + fla-core ran at 11.9 tokens/s in smoke run 2 (too slow): off unless PRAMAAN_RUN_PLAN_B=1
RUN_PLAN_B = os.environ.get("PRAMAAN_RUN_PLAN_B", "0") == "1"
PLAN_B_ARMS = ["E0"]
PLAN_B_BUILD_CAUSAL_CONV1D = False   # causal-conv1d 1.7.0 has no wheel for torch 2.14: it compiles from source (slow)

print(f"engine {ENGINE}{'  (FAKE: local check only)' if FAKE else ''}")
''' + DISCOVER + r'''
SMOKE_DIR = WORK / "smoke"
SMOKE_DIR.mkdir(parents=True, exist_ok=True)
'''),
    code(r'''
# ---- the smoke items: val_v1 only (checked against its recorded and packaged SHA-256) ----------------------------
ITEMS_PATH = DATA / "data/processed/val_v1.jsonl"
ITEMS_SHA = sha256_file(ITEMS_PATH)
assert ITEMS_SHA == (DATA / "data/processed/val_v1.sha256").read_text().split()[0] \
    == MANIFESTS["pramaan-code"]["provenance"]["val_v1_sha256"], "val_v1 does not match its SHA-256"
from pramaan import run_eval as rv
from pramaan import eval_infer as ei
if (Path(ei.ADAPTERS["e5"]) / "adapter_model.safetensors").exists():   # pramaan-adapters-e5 attached: smoke E5 too
    SMOKE_ARMS = SMOKE_ARMS + ["E5"]
print(f"items {ITEMS_PATH.name} {ITEMS_SHA[:16]}; arms {SMOKE_ARMS}")
'''),
    code(r'''
# ---- linker diagnosis FIRST: before pip installs vLLM and before the model download (nvcc + c++ only) -------------
from pramaan import kaggle_diag as kd
t = time.time()
if not FAKE:
    DIAG = kd.diagnose(SMOKE_DIR / "diag")
else:
    DIAG = {"skipped": "FAKE run: no CUDA toolchain", "worker_env": {}, "link_test": {"ok": None}, "link_ok": None}
WORKER_ENV = DIAG["worker_env"]
print(f"\nlink test passed: {DIAG['link_test']['ok']}; libcuda.so shim actions: {DIAG.get('actions', [])}; "
      f"link works now: {DIAG['link_ok']}; extra environment for the vLLM workers: {WORKER_ENV or 'none'} "
      f"({time.time() - t:.0f}s)")
(SMOKE_DIR / "diag.json").write_text(json.dumps(DIAG, indent=2), encoding="utf-8")
if not FAKE:
    try:
        kd.require_link_ok(DIAG)
    except kd.LinkFailed as e:
        print(f"\nSTOP: {e}")
        raise SystemExit("SMOKE FAILED: link test (see the full linker output above)")
'''),
    code(r'''
# ---- installs, versions and the JIT toolchain (printed in full) ----------------------------------------------
def run_print(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(f"$ {' '.join(cmd)}  (exit {p.returncode})\n{p.stdout}{p.stderr}")
    except FileNotFoundError as e:
        print(f"$ {' '.join(cmd)}  -> not found: {e}")

if not FAKE:
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", VLLM_SPEC, "huggingface_hub"], check=False)
    print(f"pip install: {time.time() - t:.0f}s")
    import importlib.metadata as md
    for pkg in ("vllm", "flashinfer-python", "torch", "transformers", "huggingface_hub"):
        try:
            print(f"{pkg:<18} {md.version(pkg)}")
        except md.PackageNotFoundError:
            print(f"{pkg:<18} not installed")
    for cmd in (["nvidia-smi"], ["nvcc", "--version"], ["/usr/local/cuda/bin/nvcc", "--version"], ["c++", "--version"],
                ["ninja", "--version"], ["ls", "-la", "/usr/local/cuda/lib64/stubs"]):
        run_print(cmd)
'''),
    code(r'''
# ---- base model at the pinned commit -----------------------------------------------------------------------
if not FAKE:
    from huggingface_hub import snapshot_download
    t = time.time()
    LOCAL_BASE = snapshot_download(BASE_MODEL, revision=BASE_REVISION,
                                   allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    print(f"{BASE_MODEL}@{BASE_REVISION[:8]} in {LOCAL_BASE} ({time.time() - t:.0f}s)")
else:
    LOCAL_BASE = None
'''),
    code(r'''
# ---- flashinfer norm prebuild in each worker's workspace, then vLLM on GPU 0, then GPU 1; 5 items per arm ---------
t = time.time()
try:
    SMOKE = rv.smoke(data=DATA, items_path=ITEMS_PATH, items_sha=ITEMS_SHA, arms=SMOKE_ARMS, out_dir=SMOKE_DIR,
                     base_model=LOCAL_BASE or "FAKE", fake=FAKE, log_dir=SMOKE_DIR / "logs", n=N_ITEMS, timeout_min=20,
                     worker_env=WORKER_ENV)
except rv.PrebuildFailed as e:
    print(f"\nSTOP before any vLLM worker started: {e}")
    raise SystemExit("SMOKE FAILED: flashinfer norm prebuild (see the full ninja output above)")
print(f"\nprebuild: {json.dumps(SMOKE['prebuild'])}")
print(f"smoke workers finished in {time.time() - t:.0f}s; exit codes {SMOKE['codes']}")
'''),
    code(r'''
# ---- per-arm tokenizer on the GPU: E4 on 5 Hindi / Telugu val_multi_v1 items + 5 val_v1 items, GPU 0 ---------------
MULTI_PATH = DATA / "data/processed/val_multi_v1.jsonl"
assert sha256_file(MULTI_PATH) == MANIFESTS["pramaan-code"]["provenance"]["val_multi_v1_sha256"], "val_multi_v1 SHA-256"
multi = [json.loads(l) for l in MULTI_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
hi_te = sorted((i for i in multi if i["lang"] in ("hi", "te")), key=lambda i: i["id"])
TOK_PICK = [i for i in hi_te if i["lang"] == "hi"][:3] + [i for i in hi_te if i["lang"] == "te"][:2]
TOK_VAL = [json.loads(l) for l in ITEMS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()][:5]
TOK_SMOKE_PATH = SMOKE_DIR / "tok_smoke_items.jsonl"
TOK_SMOKE_PATH.write_text("".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in TOK_PICK + TOK_VAL),
                          encoding="utf-8")
from pramaan import eval_infer as ei
TOK_DIFFER = None
if not FAKE:      # which prompts vLLM's own text tokenization would encode differently from E4's training tokenizer
    from transformers import AutoTokenizer
    _tk = AutoTokenizer.from_pretrained(str(LOCAL_BASE))
    _enc = rv.ArmTokenizers(str(LOCAL_BASE)).encoder(TOK_SMOKE_ARM)
    TOK_DIFFER = [i["id"] for i in TOK_PICK + TOK_VAL if _enc(ei.build_prompt(i, TOK_SMOKE_ARM))
                  != list(_tk(ei.build_prompt(i, TOK_SMOKE_ARM), add_special_tokens=True)["input_ids"])]
    print(f"{TOK_SMOKE_ARM}: prompts whose IDs differ from vLLM's text tokenization: {TOK_DIFFER} "
          f"(expected exactly the 5 hi/te items {[i['id'] for i in TOK_PICK]})")
t = time.time()
try:
    TOKSMOKE = rv.smoke(data=DATA, items_path=TOK_SMOKE_PATH, items_sha=sha256_file(TOK_SMOKE_PATH), arms=[TOK_SMOKE_ARM],
                        out_dir=SMOKE_DIR / "tok", base_model=LOCAL_BASE or "FAKE", fake=FAKE,
                        log_dir=SMOKE_DIR / "tok" / "logs", n=len(TOK_PICK) + len(TOK_VAL), timeout_min=20,
                        worker_env=WORKER_ENV, gpus=[0])
except rv.PrebuildFailed as e:
    print(f"\nSTOP: {e}")
    raise SystemExit("SMOKE FAILED: flashinfer norm prebuild for the per-arm tokenizer check")
print(f"per-arm tokenizer smoke ({TOK_SMOKE_ARM}, {len(TOK_PICK)} hi/te + {len(TOK_VAL)} val_v1 items) finished in "
      f"{time.time() - t:.0f}s; exit codes {TOKSMOKE['codes']}")
SMOKE["logs"].update({f"tok-{k}": v for k, v in TOKSMOKE["logs"].items()})
'''),
    code(r'''
# ---- complete worker logs (every output in full), then any error files in full --------------------------------
for tag, lp in SMOKE["logs"].items():
    print(f"\n{'=' * 30} {tag} log: {lp}\n" + Path(lp).read_text(encoding="utf-8", errors="replace"))
for ef in sorted(SMOKE_DIR.glob("error_*.txt")) + sorted((SMOKE_DIR / "tok").glob("error_*.txt")):
    print(f"\n{'=' * 30} {ef.name}\n" + ef.read_text(encoding="utf-8"))
'''),
    code(r'''
# ---- Plan B: transformers fp16 + flash-linear-attention kernels (fla-core), 5 E0 items with the gate on GPU 0 ----
PLANB = None
if RUN_PLAN_B:
    if not FAKE:
        for spec in [rv.PLAN_B_PIP] + ([rv.PLAN_B_CAUSAL_CONV1D_PIP] if PLAN_B_BUILD_CAUSAL_CONV1D else []):
            t = time.time()
            p = subprocess.run([sys.executable, "-m", "pip", "install", *spec], capture_output=True, text=True)
            print(f"$ pip install {' '.join(spec)}  (exit {p.returncode}, {time.time() - t:.0f}s)\n{p.stdout}{p.stderr}")
    t = time.time()
    PLANB = rv.smoke(data=DATA, items_path=ITEMS_PATH, items_sha=ITEMS_SHA, arms=PLAN_B_ARMS, out_dir=SMOKE_DIR,
                     base_model=LOCAL_BASE or "FAKE", fake=FAKE, log_dir=SMOKE_DIR / "logs", n=N_ITEMS,
                     timeout_min=20, engine="hf16", gpus=[0])
    print(f"Plan B worker finished in {time.time() - t:.0f}s; exit codes {PLANB['codes']}")
    for tag, lp in PLANB["logs"].items():
        print(f"\n{'=' * 30} {tag} log: {lp}\n" + Path(lp).read_text(encoding="utf-8", errors="replace"))
    for tag, w in PLANB["workers"].items():
        if not w:
            print(f"{tag}: no smoke file")
            continue
        print(f"\n{tag}: loaded {w['loaded']} in {w.get('load_seconds')}s")
        print("linear-attention kernels:", json.dumps(w.get("kernels"), indent=2))
        for arm, r in w["arms"].items():
            if "error" in r:
                print(f"    {arm}: generation failed (full error above)")
                continue
            print(f"    {arm}: {len(r['outputs'])} items in {r['seconds']}s · {r['output_tokens']} output tokens · "
                  f"{r['tokens_per_second']} tokens/s · gate {r['gate']['verdict']} {r['gate']['reasons'] or ''}")
'''),
    code(r'''
# ---- summary and verdict ----------------------------------------------------------------------------------
problems = []
for g in SMOKE["gpus"]:
    tag = f"vllm-gpu{g['index']}"
    w = SMOKE["workers"].get(tag)
    if not w:
        problems.append(f"{tag}: no smoke file (exit {SMOKE['codes'].get(tag)})")
        continue
    print(f"{tag}: GPU {g['index']} {g['name']} · loaded {w['loaded']} in {w.get('load_seconds')}s · "
          f"flashinfer workspace {w.get('flashinfer_workspace_base')}")
    if not w["loaded"]:
        problems.append(f"{tag}: engine did not load")
    for arm in SMOKE_ARMS:
        r = w["arms"].get(arm)
        if not r or "error" in r:
            problems.append(f"{tag} {arm}: no outputs")
            continue
        print(f"    {arm}: {len(r['outputs'])} items in {r['seconds']}s · {r['output_tokens']} output tokens · "
              f"{r['tokens_per_second']} tokens/s · findings: {[f['reason'] for f in r['findings']] or 'none'}")
        problems += [f"{tag} {arm}: {f['reason']}" for f in r["findings"] if f["kind"] != "repetition"]
        if r.get("gate", {}).get("model_behaviour"):
            print(f"        gate: {r['gate']['reasons']}")
    if SMOKE["codes"].get(tag) != 0:
        problems.append(f"{tag}: exit code {SMOKE['codes'].get(tag)}")
tok_ids = [i["id"] for i in TOK_PICK + TOK_VAL]
for tag, w in TOKSMOKE["workers"].items():       # per-arm tokenizer check (E4, hi/te + val_v1)
    r = (w or {}).get("arms", {}).get(TOK_SMOKE_ARM)
    if not w or not w["loaded"]:
        problems.append(f"tok {tag}: engine did not load (exit {TOKSMOKE['codes'].get(tag)})")
    elif not r or "error" in r:
        problems.append(f"tok {tag} {TOK_SMOKE_ARM}: no outputs (a prompt_token_ids mismatch is reported in the error above)")
    else:
        print(f"tok {tag}: {TOK_SMOKE_ARM} {len(r['outputs'])} items in {r['seconds']}s · {r['tokens_per_second']} tokens/s · "
              f"findings: {[f['reason'] for f in r['findings']] or 'none'}")
        if sorted(r["item_ids"]) != sorted(tok_ids):
            problems.append(f"tok {tag}: ran {r['item_ids']}, expected {tok_ids}")
        problems += [f"tok {tag} {TOK_SMOKE_ARM}: {f['reason']}" for f in r["findings"] if f["kind"] != "repetition"]
    if TOKSMOKE["codes"].get(tag) != 0:
        problems.append(f"tok {tag}: exit code {TOKSMOKE['codes'].get(tag)}")
if TOK_DIFFER is not None and sorted(TOK_DIFFER) != sorted(i["id"] for i in TOK_PICK):
    problems.append(f"tok: expected exactly the hi/te prompts to differ from vLLM's text tokenization, got {TOK_DIFFER}")
plan_b_problems = []
if PLANB is not None:
    for tag, w in PLANB["workers"].items():
        if not w or not w["loaded"]:
            plan_b_problems.append(f"{tag}: engine did not load")
            continue
        for arm in PLAN_B_ARMS:
            r = w["arms"].get(arm)
            if not r or "error" in r:
                plan_b_problems.append(f"{tag} {arm}: no outputs")
            elif r["gate"]["verdict"] == "failed":
                plan_b_problems.append(f"{tag} {arm}: gate failed: {r['gate']['reasons']}")
        k = w.get("kernels") or {}
        slow = [f for f, fast in (k.get("fast") or {}).items() if not fast and f.endswith("gated_delta_rule")]
        if not FAKE and slow:
            plan_b_problems.append(f"{tag}: still on the reference PyTorch code for {slow}")
print(f"linker diagnosis: link test {'passed' if DIAG['link_test']['ok'] else DIAG['link_test']['ok']}"
      + (f", retry with shim {'passed' if DIAG.get('link_test_retry', {}).get('ok') else 'failed'}" if 'link_test_retry' in DIAG else "")
      + (f"; shim -> {DIAG['actions'][0]['target']}" if DIAG.get("actions") else ""))
print("flashinfer norm prebuild: " + ("; ".join(f"{t}: {r['so']} ({r['bytes']} bytes)" for t, r in SMOKE["prebuild"].items())
                                     or "not run"))
print("Plan B: " + ("not run" if PLANB is None else ("PASSED" if not plan_b_problems else "FAILED: " + "; ".join(plan_b_problems))))
elapsed = (time.time() - T_START) / 60
print(f"\nnotebook time {elapsed:.1f} min (target < {TARGET_MIN} min)")
(SMOKE_DIR / "smoke_summary.json").write_text(
    json.dumps({"smoke": SMOKE, "tokenizer_smoke": TOKSMOKE, "tokenizer_smoke_differ": TOK_DIFFER, "problems": problems,
                "diag": DIAG, "plan_b": PLANB, "plan_b_problems": plan_b_problems,
                "minutes": round(elapsed, 1)}, indent=2, default=str), encoding="utf-8")
if problems:
    print("SMOKE FAILED (vLLM path):\n  " + "\n  ".join(problems))
    raise SystemExit("SMOKE FAILED")
print("SMOKE PASSED (vLLM path)" + ("  (FAKE: local check only)" if FAKE else ""))
'''),
]


def main() -> int:
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "dataSources": [], "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(CELLS)} cells ({sum(c['cell_type'] == 'code' for c in CELLS)} code)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
