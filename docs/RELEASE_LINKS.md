# Pramaan: release links

Written on 17 Dec 2026, updated on 18 Dec 2026. Every link below opens without an account.

## Hugging Face

| What | Link | v1.0 commit | v1.1 commit |
|---|---|---|---|
| Model: adapters E3, E4 and E5 for Qwen3.5-4B | https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics | [`ca646d45729b5cb657aad2e16a3d313d1bd6b946`](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics/tree/v1.0) | [`a1d3d3ddcb5674cd2da45c1ddd8be065473a9fe2`](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics/tree/v1.1) |
| Dataset: rule table, evaluation and training sets, results | https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci | [`396450f82698082db7c2aead6841f1deee78587e`](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/tree/v1.0) | [`0a7395f0fe777943fe91b9b1aae1f6a678c23296`](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/tree/v1.1) |

`main` is ahead of v1.1 in both repositories. The later commits add this file, the project README
(`docs/PROJECT_README.md`), the redesigned cards with their figures (`docs/assets/`), the screenshots of the Adaption app
(`docs/assets/adaption/`) and, in the dataset, the source files of those figures and a post-hoc count of the names that the
resolver recognises on harder labels. The adapters, the evaluation and training sets and the reported numbers are the same as in v1.1.

### Test predictions

The answers of all eight arms on test_v1 are in the dataset repository, in [`results/kaggle_outputs/test_A/predictions/test`](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/tree/main/results/kaggle_outputs/test_A/predictions/test) (E0, E0-3shot, E1 and E3)
and [`results/kaggle_outputs/test_B/predictions/test`](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/tree/main/results/kaggle_outputs/test_B/predictions/test) (S0, E2, E4 and E5). Commit
[`87159cab73e7fde6e01cc031ebcbd2349ff9158f`](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/tree/87159cab73e7fde6e01cc031ebcbd2349ff9158f) added them after v1.1. `scripts/verify_release.py` downloads them from that commit.

## Kaggle

| What | Link | v1.0 | v1.1 | Cards with figures |
|---|---|---|---|---|
| Dataset: adapters, rule table, data and results | https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules | version 1 | [version 2](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules/versions/2) | [version 3](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules/versions/3) |
| Dataset: the code the evaluation notebooks ran | https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-code | version 3 | [version 4](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-code/versions/4) | same as v1.1 |
| Notebook: results and figures (CPU, no internet, public datasets only) | https://www.kaggle.com/code/suchitayerramsetty/pramaan-results | – | version 1 | version 2, rewritten as a research paper. Version 3 is current, with a new header |
| Notebook: check your own product (GPU, internet on, public datasets only) | https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1 | – | – | version 1. Version 2 is current, with a new header |

Three more Kaggle datasets are public. They are the inputs of the evaluation notebook, as it used them.

| What | Link |
|---|---|
| Dataset: the adapters of the evaluation runs, without E5 | https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-adapters |
| Dataset: the adapter E5 | https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-adapters-e5 |
| Dataset: the test set, kept apart from the other inputs | https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-test |

The evaluation and GPU check notebooks themselves are not public on Kaggle.

## What changed in v1.1

- The float32 repetition checks passed for S0 and E4, so the "fp32 check not run" mark is gone. No reported number changed.
  The check reports are in the two data releases under `results/gpu_checks/`.
- `examples/infer.py` loads the adapter only with `AutoModelForImageTextToText`, and stops if the adapter was not applied.
  In v1.0 it fell back to `AutoModelForCausalLM` when that class was missing, and the fallback dropped the adapter silently.

If you use `examples/infer.py`, take it from v1.1, not v1.0.
