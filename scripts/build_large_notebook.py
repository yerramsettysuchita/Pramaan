"""Write kaggle/notebooks/pramaan_large_baseline.ipynb: a bigger untrained model with E1's prompt, on val_v1 only.

Usage: python scripts/build_large_notebook.py            (CPU; writes the notebook)
       python scripts/build_large_notebook.py --package   (also release/kaggle_large, the folder for kaggle kernels push)

Post-hoc, added in v1.2 (18 Dec 2026), validation only. STATUS: not run on Kaggle yet. Tried locally with the fake engine.

Which model, and why (sizes of the weight files on Hugging Face, read on 18 Dec 2026; two T4 cards have 2 x 14.6 GiB):
  Qwen3.5-9B                 18.0 GiB in 16 bit   chosen, about 9 GiB per card, the same precision and engine as our runs
  Qwen3.5-27B                51.7 GiB in 16 bit   does not fit. FP8 28.7 GiB and GPTQ-Int4 28.2 GiB leave no room for the answers
  Qwen3.5-35B-A3B            67.0 GiB in 16 bit   does not fit. FP8 34.9 GiB does not fit either
  Qwen3.5-35B-A3B-GPTQ-Int4  22.7 GiB             would fit by size, but its weights are rounded to 4 bit, so a difference could come
                                                  from the rounding. We have not tried it on a T4
So the 9B model is the largest one that fits without rounding the weights.

The run uses pramaan.run_eval's own worker for arm E1 (prompt builder, decoding, repetition gate, file format). Only two
things differ from the E1 run of 17 Dec 2026, the base model and tensor_parallel_size = 2. The 9B repository has the same
tokenizer.json as the 4B one (same SHA-256), and the notebook checks that the prompts are byte-identical.
A float32 repetition check does not fit (36 GiB). An answer that repeats itself counts as wrong, as everywhere else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import build_results_notebook as B  # noqa: E402
import build_try_notebook as T  # noqa: E402

OUT = T.NOTEBOOK_DIR / "pramaan_large_baseline.ipynb"
PUSH = ROOT / "release/kaggle_large"
OWNER = "suchitayerramsetty"
MODEL, REVISION = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
E1_META = ROOT / "results/kaggle_outputs/val/predictions/val/E1.meta.json"
METADATA = {"id": f"{OWNER}/pramaan-large-baseline", "title": "Pramaan large baseline", "code_file": OUT.name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/pramaan-code"], "competition_sources": [], "kernel_sources": [], "model_sources": []}

HERO = B.hero("A bigger model with the same rules", "Qwen3.5-9B, untrained, gets exactly the prompt of arm E1 on the validation set.", ("Try notebook", B.TRY_NB))
INTRO = f"""
<div style="font-family:{B.FONT};font-size:15px;line-height:1.6;color:{B.NAVY};max-width:760px;">
<p><b>The question.</b> Arm E1 is the untrained Qwen3.5-4B with the matching rule rows in its prompt. Does a model of about twice the size do better with the same prompt?</p>
<p><b>The model.</b> Qwen3.5-9B is the largest Qwen3.5 instruct model that fits on two T4 cards without rounding its weights to 8 or 4 bit.</p>
<p><b>The limits.</b> This is post-hoc, added in v1.2 (18 Dec 2026), and validation only. It uses the 200 items of val_v1 and never the test set. The rule rows come from the resolver that computed the gold answers.</p>
</div>
"""

CONFIG = r'''
import os, sys, json, hashlib, shutil, time, subprocess
from pathlib import Path
ENGINE = os.environ.get("PRAMAAN_ENGINE", "vllm")      # "fake" = local check without a GPU
FAKE = ENGINE == "fake"
ARM = "E1"                                              # the prompt, the decoding and the checks of this arm
BASE_MODEL, BASE_REVISION = "__MODEL__", "__REVISION__"
VLLM_SPEC = "vllm==0.34.0"
E1_PROMPTS_SHA256 = "__E1_PROMPTS__"    # all 200 prompts of the E1 run of 17 Dec 2026, joined
VAL_SHA256 = "__VAL_SHA__"
'''

RUN = r'''
# ---- E1 with the bigger model: pramaan.run_eval's own worker, one model spread over both cards --------------------------
from pramaan import eval_infer as ei, run_eval as rv
ITEMS_PATH = DATA / "data/processed/val_v1.jsonl"
if sha256_file(ITEMS_PATH) != VAL_SHA256:
    stop("val_v1.jsonl is not the frozen file")
ITEMS = [json.loads(l) for l in ITEMS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
if hashlib.sha256("".join(ei.build_prompt(i, ARM) for i in ITEMS).encode("utf-8")).hexdigest() != E1_PROMPTS_SHA256:
    stop("the prompts are not those of the E1 run")
if not FAKE and sha256_file(Path(LOCAL_BASE) / "tokenizer.json") != "__TOKENIZER__":
    stop("this model has another tokenizer than Qwen3.5-4B")
print(f"{len(ITEMS)} prompts, byte-identical to those of the E1 run")

RUNNER = WORK / "two_cards.py"
RUNNER.write_text("""import json, os, sys
from pramaan import run_eval as rv
if __name__ == "__main__":                     # vLLM starts one process per card and imports this file again
    rv.VLLM_KW.update(json.loads(os.environ["PRAMAAN_VLLM_EXTRA"]))
    raise SystemExit(rv.main(sys.argv[1:]))
""", encoding="utf-8")


def attempt(extra, tag):
    out = WORK / tag
    ready = out / "ready.json"
    job = {"tag": tag, "log": WORK / "logs" / f"{tag}.log", "ready": ready,
           "cmd": [sys.executable, str(RUNNER), "worker", "--tag", tag, "--arms", ARM, "--ready-file", str(ready), "--items", str(ITEMS_PATH), "--items-sha", VAL_SHA256,
                   "--out-dir", str(out), "--base-model", str(LOCAL_BASE), "--base-repo", BASE_MODEL, "--base-revision", BASE_REVISION,
                   "--engine", "vllm", "--dtype", "float16", *(["--fake"] if FAKE else [])],
           "env": rv._env(DATA, "0,1", rv.DEFAULT_JIT_ROOT / tag, {**WORKER_ENV, "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "PRAMAAN_VLLM_EXTRA": json.dumps(extra)})}
    out.mkdir(parents=True, exist_ok=True)
    rv.prebuild_norm(DATA, [job], fake=FAKE)
    rv.run_jobs([job], timeout_min=150)
    p = out / f"status_{tag}.json"
    status = json.loads(p.read_text(encoding="utf-8")).get(ARM, {}) if p.exists() else {}
    print(tag, status)
    if status.get("status") not in ("ok", "pending_fp32_check"):
        print(Path(job["log"]).read_text(encoding="utf-8", errors="replace")[-6000:])
        return None
    return out, status


DONE = attempt({"tensor_parallel_size": 2}, "two-cards") or attempt({"tensor_parallel_size": 2, "disable_custom_all_reduce": True}, "two-cards-plain")
if not DONE:
    stop("the model did not answer; the end of the worker logs is above")
FOLDER, STATUS = DONE
'''

SAVE = r'''
# ---- a first look and the files to download -------------------------------------------------------------------------------
from pramaan.score import score_item
RECS = ei.read_predictions(FOLDER / f"{ARM}.jsonl")
by_id = {r["id"]: r for r in RECS}
S = [score_item("" if by_id[i["id"]].get("degenerate_repetition") else ei.answer_text(by_id[i["id"]]), i) for i in ITEMS]
exact = sum(s["parsed"] and not any(s[k] for k in ("flag_fp", "flag_fn", "lw_fp", "lw_fn", "cv_fp", "cv_fn")) for s in S)
print(f"exact answers {exact} of {len(S)}, readable {sum(bool(s['parsed']) for s in S)}, repeats itself {sum(bool(r.get('degenerate_repetition')) for r in RECS)}"
      + ("  (FAKE engine, these counts mean nothing)" if FAKE else ""))
NAME = BASE_MODEL.split("/")[1].lower()
RESULT = WORK / "baseline_large"
RESULT.mkdir(exist_ok=True)
for end in (".jsonl", ".meta.json"):
    shutil.copyfile(FOLDER / f"{ARM}{end}", RESULT / f"{NAME}_{ARM}{end}")
(RESULT / "run.json").write_text(json.dumps({"fake": FAKE, "arm_prompt": ARM, "model": BASE_MODEL, "revision": BASE_REVISION, "attempt": FOLDER.name, "status": STATUS,
    "predictions_sha256": sha256_file(RESULT / f"{NAME}_{ARM}.jsonl"), "exact": exact, "items": len(S)}, indent=1), encoding="utf-8")
shutil.copytree(WORK / "logs", RESULT / "logs", dirs_exist_ok=True)
shutil.make_archive(str(WORK / "baseline_large"), "zip", RESULT)
print("wrote baseline_large.zip. Unpack it into results/baseline_large/ and run scripts/analyse_large_baseline.py")
'''


def build_cells() -> list[dict]:
    meta = json.loads(E1_META.read_text(encoding="utf-8"))
    subs = {"__MODEL__": MODEL, "__REVISION__": REVISION, "__E1_PROMPTS__": meta["prompt_sha256"], "__VAL_SHA__": B.FROZEN["val"], "__TOKENIZER__": TOKENIZER_SHA256}
    if meta["dataset_sha256"] != B.FROZEN["val"]:
        raise SystemExit("the E1 run is not on val_v1")

    def c(text: str) -> dict:
        for k, v in subs.items():
            text = text.replace(k, v)
        return B.code(text)
    discover = T.DISCOVER[:T.DISCOVER.index('RULES = one_folder(')].replace("find the two public datasets", "find the public code dataset") + 'sys.path.insert(0, str(DATA / "src"))\n'
    return [B.md(HERO), B.md(INTRO), c(CONFIG), c(discover), c(T.INSTALL), B.md("## 1 The bigger model answers the 200 validation questions"), c(RUN),
            B.md("## 2 A first look and the files to download"), c(SAVE)]


def package(out: Path = PUSH) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"STOP: {out} is not empty. Move it away first")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT, out / OUT.name)
    (out / "kernel-metadata.json").write_text(json.dumps(METADATA, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}. Nothing was uploaded")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--package", action="store_true")
    a = ap.parse_args(argv)
    B.write_notebook(OUT, build_cells())
    print(f"wrote {OUT} (sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()})")
    if a.package:
        package()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
