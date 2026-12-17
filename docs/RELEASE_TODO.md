# Release checklist

Open items to finish before the release documents are filled. Until then, keep the repo identical to the uploaded `kaggle_upload/pramaan-code.zip` (sha256 `67b7a6e514c94e9e4c0aa841c74fa64bcea837fb8dfb35ccfe7875341202751e`) while Kaggle runs use it.

**Changed 2026-12-16 (approved plan, Phase 2):** `src/pramaan/eval_infer.py` and `run_eval.py` now differ from that zip (per-arm tokenizer, MODE test). The uploaded zip and the val notebook `890e0f38…` stayed unchanged; the next package was staged in `kaggle_upload_next/` and bundled with E5 in one rebuild.

**Layout change 2026-12-16 (approved):** there is one Kaggle folder, `kaggle/` (`kaggle/datasets/*.zip`, `kaggle/notebooks/*.ipynb`, `kaggle/UPLOAD_STEPS.md`), built by `scripts/build_kaggle_upload.py`. `kaggle_upload/` (the 14 Dec upload, pramaan-code `67b7a6e5…`), `kaggle_upload_next/` and `kaggle_inputs/` were moved, not deleted, to `_archive/kaggle_superseded_2026-12-16/` (every file and its sha256 in that folder's `MANIFEST.md`). `PRAMAAN_UPLOAD_DIR` is gone; the scripts and tests read `kaggle/`. test_v1 now runs in two frozen parts (`kaggle/notebooks/pramaan_eval_testA.ipynb`: E0, E0-3shot, E1, E3; `pramaan_eval_testB.ipynb`: S0, E2, E4, E5), which write `results_test_A.json` / `results_test_B.json`; `scripts/merge_test_results.py` merges them into `results_test.json` (the input `fill.py` reads). Point the guard steps below at `kaggle/` where they name `kaggle_upload/`.

## Local-label guard in `src/pramaan/fill.py`

**When:** after every evaluation run is finished, and before `scripts/fill_results.py` is run.

**Why:** a local per-channel FP8 run ([LOCAL_FP8_CHECK.md](LOCAL_FP8_CHECK.md), section 5) writes `results_<mode>.LOCAL_FP8.json`.
- Today, `fill.py` is protected only by the filename: it reads `results_<mode>.json` and nothing else.
- If someone renamed a local file to that name, it would pass every current check (`fake` is false, `mode` matches, `items_sha256` matches the frozen hash).
- The README and model-card tables would then be filled with no label.

**Rule:** the guard rejects only keys that appear in LOCAL_FP8 files and **never** in real Kaggle output.

### Key inventory as of 16 Dec 2026 (to be confirmed on a real file)

There is **no real Kaggle `results_val.json` yet**: no Kaggle eval run has completed, and none exists in the repo, `_archive/`, `_audit/` or the review bundle. The table below comes from two files:
- **Kaggle path:** `results_val.json` written by the unchanged `kaggle_upload/pramaan_eval.ipynb` and zips through `scripts/run_notebook_local.py --mode val`, with the fake engine and all 7 arms.
- **LOCAL_FP8:** `_local/results/dryrun_val_fake/results_val.LOCAL_FP8.json`.

Cell 16 builds `RESULTS` as a fixed dict literal. `FAKE` changes only the value of `fake`, not which keys exist, but this still has to be checked on the real file.

| Level | Kaggle path | Only in LOCAL_FP8 |
|---|---|---|
| Top level | `arms`, `base_model`, `base_revision`, `cross_lingual`, `engine`, `failed_arms`, `fake`, `items`, `items_sha256`, `max_new_tokens`, `mode`, `n_boot`, `paired`, `skipped_arms` | `label`, `local_run` |
| Per arm | `bootstrap`, `by_task`, `dtype`, `engine`, `gate`, `output`, `predictions_sha256`, `summary` | `label`, `local_gate`, `quantization` |

None of the five LOCAL_FP8-only keys appears at any depth in the Kaggle-path file.

**Update 2026-12-16 (eval notebook `890e0f38…`):** the regenerated notebook adds one top-level key, `tokenizer_check` (the cell-8 training vs inference tokenizer record, also written to `tokenizer_check.json`). A real `results_val.json` from that notebook has 15 top-level keys: the 14 above plus `tokenizer_check`. The guard must not reject it.

**Update 2026-12-16 (Phase 2 staging build, `kaggle_upload_next/`, not uploaded yet):** the next eval notebook also writes `test_protocol` (null for val / val_multi; the frozen-before-run record for MODE test), so `results_<mode>.json` will have 16 top-level keys, identical in every mode: the 14 above plus `tokenizer_check` and `test_protocol`. Per-arm keys are unchanged. The predictions `.meta.json` gains `tokenizer` (per-arm tokenizer policy; part of the cache key).

**Update 2026-12-16 (Phase 3, E5):** arm `E5` (adapter `e5`, retrieval, no system message) is defined in `eval_infer.ARMS`. It runs only when the optional Kaggle dataset `pramaan-adapters-e5` is attached, and the staged notebook lists it only if `models/e5_v1/manifest.json` records a verified artifact. With E5, `arms`, `paired` (adds E5 vs E1 and E5 vs E3) and the arm lists gain E5 entries. The top-level and per-arm key sets do not change. `fill.py` templates and `analyse_results.py` must accept 7 or 8 arms.

**Update 2026-12-16 (Phases 4–5):** `fill.py` also reads `analysis_val.json`, `analysis_val_multi.json` and `analysis_test.json` (written by `scripts/analyse_results.py`; sources `an_val`, `an_val_multi`, `an_test`). These carry the rows `E3_certified`, `E4_certified` and `E5_certified` and the path `ARM.group.<group>.<value>.<metric>`. The guard below must cover them too, because they are derived from the results files. `--allow-fake` exists only for `fill_results.py --check`; filling from fake files is refused. The guard steps below are still open.

### Steps

- [x] **First (done 17 Dec 2026):** the real Kaggle `results_val.json` (in `results/evaluation result.zip`, sha256 `e1bc791e26b8ab198e841e73414a042dda8c79d440fc0e7ca79c75980f3bf5a5`) has exactly the 16 top-level keys above (the 14 plus `tokenizer_check` and `test_protocol`) and exactly the 8 per-arm keys in every arm. None of `label`, `local_run`, `local_gate`, `quantization` appears. `results_val_multi.json`: not run yet; check it the same way when it arrives.
- [x] Copied unchanged to `tests/fixtures/kaggle_results_val.json` (same sha256).
- [x] `pramaan.fill.load_results` refuses a file with any LOCAL_FP8-only key (`fill.local_only_keys`), for every use including `--allow-fake`. `scripts/analyse_results.py` refuses such a results file before copying it into `results/`.
- [x] Tests in `tests/test_fill_local_guard.py`:
  - the fixture passes;
  - each key, one at a time, is refused by name and nothing is written;
  - the renamed LOCAL_FP8 dry-run file is refused;
  - analyse_results refuses a local results file.
- [ ] Run the full suite: `PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider`.
- [x] Do **not** rebuild `kaggle/datasets/pramaan-code.zip` (`89f0b358…`): test B and val_multi still run from it, and `merge_test_results.py` refuses two test parts made from different code. `fill.py` and `analyse_results.py` are not in that zip; they run locally only.

## Known issue: the float32 repetition check cannot run in the Kaggle image (torchao)

**Resolved 17 Dec 2026:** the check ran with torchao 0.18.0 in `pramaan_gpu_checks.ipynb`; all three items repeat in float32, the mark is lifted (`docs/LIMITATIONS.md`).

**Seen:** Kaggle val run, 16 Dec 2026 (`results/evaluation result.zip`, sha256 `7db65621…`). The transformers float32 worker (`hf-fp32`) loaded the base model, then failed in `PeftModel.from_pretrained` (`src/pramaan/run_eval.py`: `generate` → `repeat_check`):

`ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`

The error comes from peft's LoRA dispatcher (`peft/tuners/lora/torchao.py` → `is_torchao_available`). The image has transformers 5.20.2 and torch 2.14.0. Full traceback: `predictions/val/error_hf-fp32.txt` in that zip.

**Effect:**
- An arm reaches the float32 check only when its float16 gate sees degenerate repetition that has no earlier float32 evidence.
- In val that was S0 (`val-T1-0000`). S0 is in `failed_arms` with status `check_failed`. Its float16 predictions were written and kept (`S0.jsonl`, sha256 `db902f86477aaa4148fde179b21cdd048a3974fdfc8a01d591885c0efda11a9f`, 200 items, 15 with degenerate repetition).
- E0's gate repetition (`val-T1-0011`) had float32 evidence from Kaggle run 1, so E0 did not need the check.
- **Same code, same image:** test A, test B and val_multi can hit this for any arm whose gate sees new repetition.

**Handling (no code change on Kaggle):**
- `scripts/analyse_results.py` scores a `check_failed` / `engine_failed` arm from its float16 predictions, but only when their sha256 matches the recorded one.
- It marks the arm "fp32 check not run (...); degenerate items scored as wrong" and keeps it apart from ok arms. Degenerate repetition is scored as a wrong answer, as for every arm.

**Not fixed:**
- `run_eval.py` is unchanged on purpose. A fix changes the code sha256, and the two test parts must run the same code.
- Candidate fixes for after the test runs (untested): install torchao ≥ 0.16 in the float32 worker, or remove torchao there. Either must be shown to work in a smoke run before use.

## Results notebook on Kaggle (`kaggle/notebooks/pramaan_results.ipynb`)

Built by `scripts/build_results_notebook.py`; tested locally on the real val analysis and on a fake test analysis
(`tests/test_results_notebook.py`). On Kaggle it needs the `analysis_<mode>.json` files attached as a dataset (it
searches `/kaggle/input`). That dataset is not built and nothing is uploaded: after Phase 6, build it from
`results/analysis_{val,val_multi,test}.json` and ASK before uploading.

## Try-it notebook (`kaggle/notebooks/pramaan_try.ipynb`): not yet run on GPU

Built by `scripts/build_try_notebook.py`, tested with the fake engine only (`tests/test_try_notebook.py`). It uses the
datasets already on Kaggle (`pramaan-code` `89f0b358…`, `pramaan-adapters`, `pramaan-adapters-e5`); no new dataset is
needed. Before publishing it: one GPU run by hand, then remove the "not yet run on GPU" line.

## Verifier source: in every release plan (decided 17 Dec 2026)

`src/pramaan/release_package.py` builds the installable package (wheel + readable source + LICENSE + NOTICE). It goes into
the Hugging Face model and dataset repos and the Kaggle datasets `pramaan-eu-cosmetic-rules` and `pramaan-code`
(`scripts/release_kaggle.py` adds it to the unchanged content of `kaggle/datasets/pramaan-code.zip`).
`tests/test_release_package.py` installs it from a built folder into a new virtual environment and certifies an answer.

- [ ] Confirm the code licence. Apache 2.0, "The Pramaan authors", was chosen as the default because the base model and the
  adapters use it.
- [ ] After the upload: check on kaggle.com that `pramaan-code` is public. A new version does not change its visibility.
