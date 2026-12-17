# Kaggle upload steps

Built by `scripts/build_kaggle_upload.py` on 2026-12-16T15:58:29+00:00. Nothing here has been uploaded.

## 1. Datasets

| Dataset title (type exactly) | Upload this file | Size | SHA-256 |
|---|---|---|---|
| `pramaan-code` | `kaggle/datasets/pramaan-code.zip` | 1,499,360 bytes | `89f0b3581ad7b380a09c912ad33420eef80f7ce155497cb4fd999b00839134ee` |
| `pramaan-adapters` | `kaggle/datasets/pramaan-adapters.zip` | 355,616,561 bytes | `293250a82ac6e7bed835fe66657c2b87d02d8bf262ba2f8c793f6e8f96f3a92e` |
| `pramaan-test` | `kaggle/datasets/pramaan-test.zip` | 747,842 bytes | `343dbeef974bb3554e336b3e55f98292bc71ddf0e81c36ebfd22105f173b1a87` |
| `pramaan-adapters-e5` | `kaggle/datasets/pramaan-adapters-e5.zip` | 88,904,664 bytes | `705076c7680c14aefd3a035475748df75990f4b1b08ba9a02ff124b41cca4d69` |

A dataset whose SHA-256 equals the one already on Kaggle does not need a new version. `pramaan-test` is attached
ONLY to the two test-part notebooks, and only for their single runs.

On kaggle.com: Datasets, New Dataset, give the title above, drag in the zip, Create. Keep them private.
The notebooks find each dataset by the `dataset_name` field inside its `MANIFEST.json`, not by the title or the URL
slug. If Kaggle unpacks the zip, the notebooks search `/kaggle/input` at any depth for `MANIFEST.json`. If Kaggle keeps
the zip file as it is, they find the zip under `/kaggle/input` and unpack it into `/kaggle/working/_unzipped/` first.
Either way every file is then checked against its SHA-256 before anything else runs.

`pramaan-code` holds 27 files and no test_v1. `pramaan-adapters` holds 44 files: the E3, S0, E2 and E4
adapters. `pramaan-test` holds test_v1.jsonl and test_v1.sha256 only.

## 2. Notebooks

Import each notebook (File, Import Notebook) from `kaggle/notebooks/`. For **every** notebook:

| Setting | Value |
|---|---|
| Add Input (datasets) | `pramaan-code` **and** `pramaan-adapters` **and** `pramaan-adapters-e5` (plus `pramaan-test` for the two test-part notebooks only) |
| Accelerator | GPU T4 x2 |
| Internet | On (pip installs vLLM; the base model is downloaded from Hugging Face) |
| Secrets | optional `HF_TOKEN` (only the eval notebooks' base-model identity check uses it) |

## 3. Order

1. Run `pramaan_smoke.ipynb` first (Run All).
   - The first code cell checks every attached dataset. On a problem it stops within the first minute with a message that
     starts `STOP:` and lists what is under `/kaggle/input`.
   - The linker test runs next, before any install or download. A linker failure ends the run with
     `SMOKE FAILED: link test`.
   - **Pass** is this line at the end of the log: `SMOKE PASSED (vLLM path)`. Anything else, including
     `SMOKE FAILED`, is a fail: download the log and do not start the full run.
2. Only after the smoke test passes, run `pramaan_eval.ipynb` (Run All). It runs `MODE = "val"` (val_v1, 200 items,
   all arms whose adapter is attached). The last cell writes `/kaggle/working/results_val.json` and shows a box
   reading `Saved results_val.json (sha256 …)`. For the cross-lingual run set `MODE = "val_multi"` in the first cell and
   Run All again. `MODE = "test"` stops in this notebook.
3. **test_v1, only after the val review and explicit approval: two frozen parts, each run once.**
   `pramaan_eval_testA.ipynb` (`TEST_PART = "A"`) and `pramaan_eval_testB.ipynb` (`TEST_PART = "B"`) have
   `MODE = "test"` fixed; do not edit them. Attach `pramaan-test` as an extra input and keep every other input attached
   (both parts check that every `ARMS_TEST` adapter is attached). Run All in each, in separate sessions (they can run
   at the same time). Each checks test_v1's frozen SHA-256 (`ae339e52…`), writes `test_protocol_<part>.json` before
   inference and `results_test_<part>.json` at the end, and refuses to run again in a session that already has either
   file. Wrong answers are not printed. Download each session's whole `/kaggle/working` output (the results, the
   protocol and `predictions/test/`).
4. Merge locally: `python scripts/merge_test_results.py <part A output folder> <part B output folder>` writes
   `results_test.json` (paired bootstrap over the same 2,000 items, recomputed from both parts' prediction files). It
   refuses if the parts' frozen settings, test_v1 SHA-256 or code differ.

test_v1 is only in `pramaan-test`. With `MODE` val / val_multi, and in the smoke notebook, an attached `pramaan-test`
stops the first cell.
