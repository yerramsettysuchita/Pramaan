# Local FP8 check on a laptop, 15 Dec 2026

**Status: pipeline check only, not a results path.** FP8 changes E0's output far more than the fp16 vs fp32 difference does (see section 4). Comparing E0 with the adapter arms under FP8 could therefore bias the comparison towards the adapters. No numbers from this machine go into the results.

Scripts and raw evidence are in [`_local/`](../_local/README.md), and the raw outputs and logs are in `_local/results/`. `_local/` is in neither `kaggle/` nor any zip.

No inference ran on test_v1. There were no Adaption calls. No packaged file, zip or frozen file was edited.

## 1. Machine and software

| | |
|---|---|
| OS | Windows 11, WSL2 Ubuntu 22.04, about 11 GiB RAM visible, 8 cores |
| GPU | RTX 4060 Laptop, 8,188 MiB, compute capability 8.9 (sm_89) |
| Driver | 616.87; CUDA driver API 13.4 (`cuDriverGetVersion` 13040) |
| nvcc | 13.0.88 (`nvidia-cuda-nvcc`, `-crt`, `-nvvm` 13.0.88; `nvidia-cuda-cccl` 13.0.85) |
| cudart (torch) | 13.0 (`cudaRuntimeGetVersion` 13000; torch 2.14.0+cu130) |
| Python | 3.13.18 (uv); Kaggle ran 3.13.16 |
| Packages | vllm 0.34.0, transformers 5.22.2, triton 3.8.0, peft 0.22.0, flashinfer-python 0.7.3, ninja 1.13.2, pandas 3.1.2, pyarrow 26.0.1; `pip check`: no broken requirements |
| Base model | Qwen/Qwen3.5-4B @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Shards checked against `base_model_identity_v1.json`. |

Local-only overrides, all in memory in the local process. The packaged code and zips are unchanged.

| Override | Value | Reason |
|---|---|---|
| vLLM `quantization` | `fp8` (= `fp8_per_tensor`), then `fp8_per_channel` | The fp16 LM layers and embedding take 7.83 GiB, which leaves no room on 8 GB. |
| `max_model_len` | 4352 | The longest prompt is 2,197 tokens (E1, val_multi). 2,197 + 2,048 output tokens = 4,245. |
| `GPU_BUSY_GIB` | 1.0 → 1.25 | A fresh CUDA context on WSL2 alone shows 1.07 GiB used, while nvidia-smi shows 0 MiB and no processes. |
| `FLASHINFER_CUDA_ARCH_LIST` | `8.9` | Build for the 4060 (sm_89) only. |
| `HF_HUB_OFFLINE` | 1 | The base model was placed in the cache beforehand. |

## 2. What passed

| Check | Result |
|---|---|
| Zip sha256 against `UPLOAD_STEPS.md` | Both match: `pramaan-code.zip` `67b7a6e5…`, `pramaan-adapters.zip` `293250a8…` |
| Notebook discovery and MANIFEST hashes (cells 0–1) | `pramaan-code`: 27 files match its MANIFEST; `pramaan-adapters`: 44 files match. The val_v1 sha256 assert passed (`c73eb1fc…`). |
| Link test (cell 2) | `nvcc` compile exit 0, then link exit 0. The notebook printed "link test passed: True; libcuda.so shim actions: []; link works now: True". |
| flashinfer build for sm_89 | `norm.so` was built at `…/flashinfer/0.7.3/89/cached_ops/norm/`, 1,425,904 bytes, in 28.4 s (26.7 s and 27.9 s in two other cold runs). The nvcc command shows `-gencode=arch=compute_89,code=sm_89`. |
| Adapter loading via `PRAMAAN_ADAPTERS_ROOT` | E3 ran with its LoRA from the unpacked `pramaan-adapters` dataset: 5 items, then 40 items. |
| Smoke notebook end to end | **SMOKE PASSED (vLLM path)** in 3 runs: per-tensor FP8 (E0 + E3), per-channel FP8 (E0), and the per-channel 40-item probe (E0 + E3). |
| Vision tower | Not loaded. In vLLM 0.34, `limit_mm_per_prompt` image 0 / video 0 (already in the packaged `VLLM_KW`) skips the tower, and the MTP weights are dropped. |

## 3. Measured memory and speed

Memory, from the per-tensor FP8 run. The per-channel runs gave the same figures to within 0.01 GiB.

| Quantity | Value |
|---|---|
| Free at start (CUDA context only) | 6.93 GiB of 8.00 (1.07 GiB used) |
| "Model loading took" | 4.63 GiB in 37.7 s (per-tensor); 4.64 GiB in 69.4 s and 57.2 s (per-channel) |
| Quantized linear layers | 250, FP8, `CutlassFP8ScaledMMLinearKernel` |
| Weights + non-torch | 4.82 GiB |
| Peak activation | 0.65 GiB |
| KV cache | 1.33 GiB available. Attention block size is set to 576 tokens to match the mamba page. |
| GPU KV cache size | 7,149 tokens; "maximum concurrency for 4,352 tokens per request: 1.64x" |
| Free after the engine loaded | 1.65–1.66 GiB of 8.00 |
| nvidia-smi peak during the 40-item probe | 5,759 MiB (341 samples, every 2 s) |
| Engine start (load, profile, warm-up) | 223.1 s, 183.6 s and 222.3 s |

Speed:

| Run | Arm | Items | Seconds | Output tokens | Tokens/s | Mean tokens/item |
|---|---|---|---|---|---|---|
| Per-tensor FP8 | E0 | 5 | 68.1 | 4,184 | 61.4 | 837 |
| Per-tensor FP8 | E3 | 5 | 35.5 | 1,439 | 40.6 | 288 |
| Per-channel FP8 | E0 | 5 | 21.9 | 1,366 | 62.2 | 273 |
| **Per-channel FP8 probe** | **E0** | **40** | **191.6** | **16,299** | **85.1** | **407.5** |
| **Per-channel FP8 probe** | **E3** | **40** | **284.3** | **17,027** | **59.9** | **425.7** |

The probe items are the first item of each task plus the longest E0 prompts. Both arms received the same 40 items.

## 4. Precision findings

All comparisons cover the 5 fp32-evidence items (val-T1-0000, T2-0080, T3-0130, T5-0160, T1-0011). Both references are recorded Kaggle transformers outputs: fp32 from `_audit/kaggle_run1/predictions/val/E0.gate.hf-float32.json` and fp16 from `_audit/kaggle_smoke2/pramaan-smoke.log`. "Same verdict" counts only items where both outputs parse.

### 4.1 Baseline: fp16 vs fp32 (Kaggle, transformers, E0)

| Item | fp16 tokens | fp32 tokens | Byte-identical | Common prefix (chars) | Similarity | Same verdict |
|---|---|---|---|---|---|---|
| T1-0000 | 207 | 207 | yes | 650 | 1.000 | yes |
| T2-0080 | 106 | 97 | no | 76 | 0.564 | no |
| T3-0130 | 451 | 451 | yes | 1,390 | 1.000 | yes |
| T5-0160 | 196 | 192 | no | 577 | 0.974 | yes |
| T1-0011 | 2,048 | 2,048 | yes | 5,702 | 1.000 | n/a (neither parses) |
| **Total** | | | **3/5** | | | **3/4** |

Each precision parses 4/5. Neither matches gold exactly on any of the 5 items. Source: `_local/results/baseline_fp16_vs_fp32_kaggle.json`.

### 4.2 Per-tensor FP8 (`quantization="fp8"`), E0 vs the fp16 reference

| Item | FP8 tokens | Finish | Parses | Common prefix | Similarity (fp16) |
|---|---|---|---|---|---|
| T1-0000 | 2,048 | length; repeats "EU-II-1223-2009-Annex-II-…" | no | 0 | 0.048 |
| T2-0080 | 36 | stop | no | 0 | 0.417 |
| T3-0130 | 36 | stop | no | 0 | 0.096 |
| T5-0160 | 16 | stop | no | 0 | 0.164 |
| T1-0011 | 2,048 | length; repeats | no | 29 | 0.896 |

E0 results:
- Parses **0/5**; the fp16 reference parses 4/5.
- Byte-identical 0/5. Same verdict 0 of the 4 items where fp16 parses.
- Four outputs have no `<verdict>` tag.
- The gate is pending on T1-0000 and T1-0011, which repeat.

E3 (adapter) in the same engine parses **4/5**: T1-0011 does not parse, at 567 tokens. There is no E3 reference in fp16 or fp32.

### 4.3 Per-channel FP8 (`fp8_per_channel`), E0 vs the fp16 reference

| Item | FP8 tokens | Finish | Parses | Common prefix | Similarity (fp16) | Similarity (fp32) |
|---|---|---|---|---|---|---|
| T1-0000 | 716 | stop | yes | 76 | 0.430 | 0.430 |
| T2-0080 | 36 | stop | no | 0 | 0.417 | 0.493 |
| T3-0130 | 258 | stop | yes | 105 | 0.414 | 0.414 |
| T5-0160 | 168 | stop | yes | 86 | 0.688 | 0.699 |
| T1-0011 | 188 | stop | yes | 88 | 0.116 | 0.116 |

E0 results:
- Parses **4/5**; fp16 parses 4/5 too, but a different set of items.
- Byte-identical 0/5. Same verdict **0** of the 4 items where fp16 parses: T2-0080 does not parse, and the other three parse with different verdicts.
- On T1-0011 FP8 stops at 188 tokens, while both references repeat to 2,048.
- Exact vs gold 0/5. The gate passed.

| Comparison (E0, 5 items) | Byte-identical | Same verdict, of items where both parse |
|---|---|---|
| fp16 vs fp32 | 3/5 | 3/4 |
| Per-channel FP8 vs fp16 | 0/5 | 0/3 |
| Per-tensor FP8 vs fp16 | 0/5 | 0/0 (FP8 parses none) |

### 4.4 The 40-item probe (per-channel FP8): pipeline-health counts only

| Arm | Items | Parse | Degenerate repetition | Hit 2,048 tokens | Gate |
|---|---|---|---|---|---|
| E0 | 40 | 35 | 6 | 4 | pending on val-T1-0010, T1-0025, T1-0040, T3-0159, T5-0192, T5-0197 |
| E3 | 40 | 37 | 2 | 2 | pending on val-T1-0032, T1-0037 |

None of these 8 ids is in `fp32_repetition_evidence_v1.json`, which records only E0 val-T1-0011. No output contained NaN or inf. Per-item scores are in `_local/results/probe_fp8ch/compare_vs_gold.json`, but they are not reported here because this machine is not a results path.

### 4.5 Settings that failed

| Setting | Result |
|---|---|
| `quantization="int8_per_channel_weight_only"` | The engine did not load (50.4 s). `RuntimeError: CUDA driver error: device not ready … Failed to create GPU mapping` at `vllm/model_executor/layers/linear.py:195 create_weights`. |
| fp16 + `cpu_offload_gb=3.5` | The model loaded (4.39 GiB on GPU, 193.3 s). vLLM warned: "Pinned host memory is not available on this platform; UVA buffers fall back to pageable host memory". Then generation failed: `RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered` in `vllm/lora/ops/triton_ops/lora_expand_op.py` `_lora_expand_kernel`. |
| fp16 without quantization | Not run: the fp16 LM layers and embedding take 7.83 GiB, against 6.93 GiB free. |
| fp32 transformers gate | Not run: the fp32 weights take 17.4 GiB, against 8 GB VRAM and about 11 GiB WSL RAM. |

Full tracebacks are in `_local/results/smoke_int8wo/error_vllm-gpu0.txt` and `_local/results/smoke_fp16off/error_vllm-gpu0.txt`.

After the probe: no local GPU processes and 0 MiB used. All local experiments are stopped.

---

## 5. Plan B: local per-channel FP8 run of all arms (NOT RUN; needs approval)

This applies only if no Kaggle T4 is available before **16 Dec 2026, 14:00**.

### 5.1 Setup, identical for every arm

- One vLLM engine with `fp8_per_channel` and `max_model_len` 4352.
  - Every other setting is the packaged `VLLM_KW`: fp16 activations, `enforce_eager`, `gpu_memory_utilization` 0.85, `max_num_seqs` 64, seed 0, greedy decoding.
- `GPU_BUSY_GIB` 1.25 in memory.
- The same pinned base revision, adapters, val_v1 and val_multi_v1 files (sha256 checked by the notebook path).
- No arm gets a different setting.

### 5.2 Time estimate (from the probe)

Each estimate is items × mean tokens per item ÷ tokens/s from the probe.

| Split | Arm | Basis | Estimate |
|---|---|---|---|
| val_v1 (200) | E0 | 200 × 407.5 / 85.1 | 958 s = 16.0 min |
| val_v1 | E3, S0, E2, E4 | 200 × 425.7 / 59.9 each | 1,421 s = 23.7 min each, 94.8 min total |
| val_v1 | E0-3shot, E1 | **not measured**; E0's rate used as a floor | ≥ 16.0 min each |
| val_v1 total | | | **≥ 2.4 h**, plus 184–223 s per engine start |
| val_multi_v1 (753) | E3, E4 | 753 × 425.7 / 59.9 each | 5,351 s = 89.2 min each |
| val_multi_v1 | E0-3shot | **not measured**; E0's rate used as a floor | ≥ 60.1 min |
| val_multi_v1 total | | | **≥ 4.0 h**, plus engine starts |

Limits of these estimates:
- The probe picked long-prompt items.
- E0-3shot and E1 prompts are longer than E0's. On val_v1 the means are 1,502 and 758 tokens against E0's 357 (4.2× and 2.1×). The maximums are 1,746 and 2,144 on val_v1, and 1,811 and 2,197 on val_multi_v1. With 7,149 KV tokens, fewer sequences fit at once, so their real rate is lower than E0's by an unmeasured amount.
- Output lengths for hi/te/fr are not measured.
- A 40-item probe of E0-3shot and E1 (about 10 min) would replace the floors with measurements. It is not run.

### 5.3 The fp32 gate on this machine

The packaged rule:
- Each arm's gate checks 5 items: the first item of each task, then the longest prompts.
- If any of those repeat in fp16 and are not in `fp32_repetition_evidence_v1.json`, the arm becomes `pending_fp32_check`.
- `evaluate()` then starts an `hf-fp32` transformers worker on the repeating ids.
- If fp32 does not reproduce the repetition, the fp16 predictions are set aside as `*.fp16-rejected.*` and the whole arm is rerun in fp32.

Both fp32 steps are impossible here (17.4 GiB of weights).

What the probe shows for these 5 items:
- In the per-channel E0 smoke, the gate passed.
- In the 40-item probe, none of the 8 repeating ids is among the 5 gate items of E0 or E3. Under per-channel FP8, the E0 and E3 gates would have passed.
- The other five arms are not measured.

Proposed handling, the same for every arm (one to be chosen):
- **(a) Preferred.** A local in-memory override stops `evaluate()` after phase 1. Any arm whose gate is pending is recorded as "fp32 check not run (local FP8)". The pending fp32 checks (≤ 5 items per arm) run later on Kaggle, if a GPU frees up. That check compares fp32 with FP8 output, not fp16, and the record must say so.
- **(b)** No fp32 check at all. A pending arm stays "not run". Its repeating items are already scored as wrong by the scorer, the same as in the Kaggle path, for all arms alike.

Either way, a run that rejects the arm and reruns it in fp32 cannot happen locally. An arm whose fp32 check later fails would have to be reported as gate-failed, not rerun.

### 5.4 Provenance gap to close before any local run

The prediction meta records `vllm_settings` from the packaged `VLLM_KW` and `dtype: "float16"`. The quantization override is applied inside `vllm.LLM.__init__`, so **the meta would not show FP8**. A local run therefore needs two things:
- A `_local` step that writes `local_run_provenance.json`, covering the overrides, `max_model_len`, `GPU_BUSY_GIB`, the machine, and the sha256 of each predictions file.
- Every table built from those predictions must carry the label "local per-channel FP8, not comparable with Kaggle fp16".

### 5.5 Draft LIMITATIONS.md text (not written to the file)

> ### Results from a local FP8 run
> The val results in this section come from one laptop GPU (RTX 4060, 8 GB) with vLLM per-channel FP8 weights, not from the planned float16 run, because no Kaggle T4 was available in time. Every arm used the same engine and settings.
>
> FP8 changes the base model's answers more than the float16-vs-float32 difference does. On the same 5 val items (E0):
> - float16 and float32 gave byte-identical text on 3/5 and the same verdict on 3 of the 4 items both could parse;
> - per-channel FP8 and float16 gave byte-identical text on 0/5 and the same verdict on 0 of 3.
>
> With per-tensor FP8 the base model's output stopped parsing on all 5 items, while the E3 adapter's output still parsed on 4/5.
>
> So FP8 can hurt the prompt-only arms (E0, E0-3shot, E1) more than the adapter arms (E3, S0, E2, E4). That would inflate every adapter-minus-baseline gap. We did not measure the size or even the direction of this effect for the adapters, because no float16 adapter output exists to compare with. Treat each adapter-vs-E0 difference as an upper bound of unknown size.
>
> The float32 repetition gate was [not run / run later on Kaggle for N items] because float32 weights (17.4 GiB) do not fit on this machine. Outputs with degenerate repetition are scored as wrong in every arm.

### 5.6 Approval (16 Dec 2026) and what is in place

Approved as a fallback only, with these conditions:
- Start only if a Kaggle T4 x2 smoke has not passed by 16 Dec 14:00 IST.
- fp32 gate: option (a). It stays (b) unless the checks are later run on Kaggle, and they would be recorded as fp32 vs FP8.
- The provenance fix comes before any run.
- val_v1 (7 arms) first. val_multi_v1 only if it can finish before 17 Dec 10:00 IST.
- LIMITATIONS.md stays unchanged until a local run actually happens.

In place, in `_local/`: `local_eval.py`, `local_fp8.py`, `run_local_eval.sh`, `check_local_dry_run.py`.

Dry run on fake predictions (val, 7 arms, E1 made to repeat in phase 1): all 17 checks passed (`_local/results/dryrun_val_fake/check.txt`).
- 70 of 70 displays from cell 11 onward carry the label "local per-channel FP8, not comparable with Kaggle fp16", including 12 of 12 tables.
- `results_val.LOCAL_FP8.json` is labelled at the top level and on all 7 arms. No `results_val.json` was written, and `pramaan.fill.load_results` finds nothing in the run folder.
- `local_run_provenance.json` lists the sha256 of all 23 files in the predictions folder, and every value matches the disk.
- No `hf-fp32` worker ran. E1 was kept, scored, and recorded as "fp32 check not run (local FP8)".
- On a doctored copy (one display without the label, and the results file without its top-level label), the checker failed 3 checks. So it does detect a missing label.

**No real local run has been started.**
