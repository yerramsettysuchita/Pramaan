# Pramaan model card

![Pramaan. Proof-backed EU cosmetic ingredient checks with a 4B model. On 2,000 test items adapter E5 gives 24.8% exact answers and 76.8% flag F1, and 0.6% of the ingredients it names are not in the list.](assets/banner.png)

[Model](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics) · [Dataset](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) · [Results notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-results) · [Try it](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) · [GitHub](https://github.com/yerramsettysuchita/Pramaan) · [Kaggle data](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules) · [All versions](RELEASE_LINKS.md)

**Pramaan checks a cosmetic ingredient list against EU law, and a rule verifier checks every claim the model makes.** It is a set of small add-ons (LoRA adapters) for Qwen3.5-4B. On 2,000 test items, training with rule rows lifts exact answers from 11.3% (E1) to 24.8% (E5). Most answers are still not exact, so use the verifier and the legal text before you rely on one.

[![Licence Apache 2.0](https://img.shields.io/badge/licence-Apache_2.0-193D56)](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics/blob/main/LICENSE) [![Base model Qwen3.5-4B](https://img.shields.io/badge/base_model-Qwen3.5--4B-193D56)](https://huggingface.co/Qwen/Qwen3.5-4B) ![Languages en fr hi te](https://img.shields.io/badge/languages-en_fr_hi_te-193D56) [![Test items](https://img.shields.io/badge/test_items-2,000-177D79)](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) [![Verifier package](https://img.shields.io/badge/verifier-Python_package-177D79)](#quick-start)

## Why it matters

The EU Cosmetics Regulation decides which ingredients a product may contain, at what level and with which label text. Small language models answer such questions fluently, but the untrained base model gets only 3.2% of our test items exactly right. Pramaan therefore pairs a small model with a verifier that is built from the legal text.

Scope: cosmetic regulatory information only. It is not medical, legal or safety advice, and it covers the EU annexes
only.

![Pipeline diagram. EU Regulation 1223/2009 becomes a table of 2,385 rules and a verifier. Open Beauty Facts labels go through Adaption Adaptive Data, certification by the verifier and AutoScientist LoRA training on Qwen3.5-4B to give adapters E3, E4 and E5. Each answer is checked by the same verifier and its claims are confirmed, need a check or are rejected.](assets/pipeline.png)

**Figure 1.** The pipeline. 2,385 rules from the EU annexes drive one verifier. It certifies the rows that Adaption's Adaptive Data enhanced and translated, and later it sorts each claim of an answer into confirmed, needs a check or rejected. Source `docs/assets/pipeline.mmd`.

## Results at a glance

**The eight arms.** E0 is the untrained base model, E0-3shot adds three worked examples and E1 adds rule rows. The other five are trained. S0 uses plain seed rows, E2 uses Adaption's uncertified rows, E3 uses certified rows, E4 uses certified rows in four languages and E5 uses certified rows with rule rows in the prompt.

### Training with rule rows lifts exact answers from 11.3% to 24.8%

![Bar chart of exact answers and flag F1 on test_v1. E0 3.2% and 4.3%; E0-3shot 11.2% and 40.3%; E1 11.3% and 22.3%; S0 14.5% and 57.3%; E2 0.5% and 11.3%; E3 10.4% and 55.2%; E4 15.5% and 63.3%; E5 24.8% and 76.8%.](assets/results_test.png)

**Figure 2.** All eight arms on test_v1 with 95% intervals, n = 2,000. The untrained model with the same rule rows (E1) reaches 11.3%, and the plain seed rows (S0) beat the certified rows (E3), 14.5% to 10.4%. Source `results/analysis_test.json`.

E5 has the highest share of exact answers and the highest flag F1 of the eight arms. E5's rule rows come from the same name resolver that computed the gold answers, so every needed row is there by construction, and recall on real-world labels is not yet measured.

### E4 gains on three worked examples, and E3 loses to the plain seed rows

![Forest plot of paired differences in exact answers. E5 minus E0-3shot +13.6 pp (+11.9 to +15.2), clear gain; E5 minus E1 +13.5 pp (+11.9 to +15.1), clear gain; E4 minus E0-3shot +4.2 pp (+2.4 to +5.9), clear gain; E4 minus S0 +1.0 pp (-0.4 to +2.3), no clear difference; E3 minus S0 -4.1 pp (-5.5 to -2.7), clear loss; E3 minus E2 +9.8 pp (+8.5 to +11.4), clear gain.](assets/paired_test.png)

**Figure 3.** Paired differences in exact answers with 95% intervals, n = 2,000. Four differences are clear gains, E4 minus S0 is not clear (+1.0 pp [-0.4, +2.3]), and E3 minus S0 is a clear loss (-4.1 pp [-5.5, -2.7]). Sources `results/analysis_test.json` and `results/posthoc/paired_extra.json`.

E5 gains +13.5 pp on the untrained model with the same rule rows. E3, which uses Adaption's rows after certification, scores -4.1 pp against plain seed rows, so certified adaptation did not help exact answers here.

### E4 leads in all four languages, but it agrees with its own English answer less often than E0-3shot

![Bar chart of exact answers by language. English E0-3shot 11.5%, E3 11.5%, E4 15.5%; French E0-3shot 12.4%, E3 4.7%, E4 15.3%; Hindi E0-3shot 10.9%, E3 6.2%, E4 14.5%; Telugu E0-3shot 12.1%, E3 1.6%, E4 12.6%.](assets/languages.png)

**Figure 4.** Exact answers on val_multi_v1, n = 753. E4's lead over E0-3shot is not a clear gain, +2.8 pp [-0.4, +6.0] over all items (post-hoc). Sources `results/analysis_val_multi.json` and `results/posthoc/paired_extra.json`.

E4 has the highest exact accuracy of the three in every language, and E3, trained in English only, drops in the other three. E4's lead
over E0-3shot is not a clear gain: +2.8 pp [-0.4, +6.0] over all 753 items (post-hoc). On consistency E4 is behind: it gives the
same verdict as its own English answer on 38.8% / 33.7% / 25.3% of the French / Hindi / Telugu items,
**below E0-3shot** (42.9% / 42.0% / 37.9%) and above E3 (16.5% / 14.0% / 7.9%).

### Bigger model, same rules

Post-hoc, v1.2 (18 Dec 2026), validation only. Qwen3.5-9B is untrained and gets exactly the prompts of E1, with the same rule rows and the same decoding. By the size of its weights it is the largest Qwen3.5 model that fits on Kaggle's two T4 cards in float16. All 200 items are from val_v1.

**Strict scoring, our protocol.** An answer that the official scorer cannot read counts as wrong.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 7.5% [4.0, 11.5] | 12.7% [9.1, 16.7] | 2.5% [0.4, 5.8] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -9.5 [-14.5, -5.0] | -11.6 [-17.1, -6.4] | -1.4 [-4.6, +1.8] |
| E5 minus Qwen3.5-9B, in points | +23.0 [+17.5, +29.0] | +69.3 [+64.2, +74.1] | -1.9 [-5.2, +0.2] |

127 answers of Qwen3.5-9B cannot be read, against 2 of E1 and 1 of E5. 79 are a bare list of flags instead of the required object. 35 hold the complete object but misplace or omit the closing tag, 12 are a broken object and 1 was cut off.

**Lenient parser, a sensitivity analysis.** It also reads a bare list as the flags and accepts nothing else. The same parser was applied to all three models.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 9.0% [5.5, 13.0] | 23.7% [19.2, 29.3] | 1.3% [0.4, 2.6] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -8.0 [-13.0, -3.5] | -0.6 [-6.5, +5.7] | -2.6 [-5.2, -0.6] |
| E5 minus Qwen3.5-9B, in points | +21.5 [+16.0, +27.5] | +58.3 [+52.3, +64.2] | -0.8 [-2.0, +0.3] |

**Format set aside, a second sensitivity analysis.** Post-hoc, and added after we had seen the two tables above. This parser also reads the 35 complete objects whose closing tag is missing or misplaced. It was applied to all three models too.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 14.0% [9.5, 19.0] | 28.5% [23.3, 34.3] | 1.6% [0.6, 2.8] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -3.0 [-7.0, +1.0] | +4.2 [-1.4, +10.2] | -2.4 [-5.0, -0.6] |
| E5 minus Qwen3.5-9B, in points | +16.5 [+11.5, +22.0] | +53.5 [+47.7, +59.3] | -1.0 [-2.2, +0.0] |

With the official scorer Qwen3.5-9B gives fewer exact answers than E1, and 127 of its 200 answers cannot be read because they do not keep the required format. When a bare list is accepted, its flag F1 rises from 12.7% to 23.7% and is no longer clearly different from that of E1, and when the complete objects are read too, the gap in exact answers is not clear either, at -3.0 [-7.0, +1.0] points. E5 leads clearly in exact answers and flag F1 in all three tables, so size without training did not replace its training on this prompt, but with the format set aside there is no evidence that the bigger model handles the rules less well than E1.

The limits are one prompt, written for the 4B model and not tuned for the bigger one, float16 and a single run. Only the strict table follows our protocol, and the 12 broken objects and the cut-off answer count as wrong in all three. The full audit is in [results/baseline_large/analysis.md](../results/baseline_large/analysis.md).

### The verifier leaves open what it cannot confirm

![Worked example, a leave-on face cream with hydroquinone. E5 says hydroquinone is not allowed, phenoxyethanol needs a limit check and linalool must be declared. The verifier confirms phenoxyethanol and linalool, sends hydroquinone to a person because of an exception for nail systems, and rejects nothing.](assets/example.png)

**Figure 5.** One real answer from E5 on a Kaggle GPU, 17 Dec 2026, n = 1. E5 is right that hydroquinone is not allowed in a face cream. The verifier does not read the product context, so it cannot rule out the exception for nail systems and leaves the claim open. Source `results/try_run/try_results.json`.

The verifier sorts each claim into confirmed, needs a check or rejected. Here the model is right and the verifier is careful, so the claim stays open and nothing calls the product allowed.

## Quick start

Everything needed is in this repo. `examples/infer.py` renders the prompt exactly as in training and evaluation, loads
the base model at the pinned revision with one adapter, and returns the answer. `pramaan_package/` holds the verifier,
the name resolver, the EU rule table and the prompt builder (`pramaan-prompt-v2`) as a Python package. The same
package is in the dataset repo and in the Kaggle dataset `pramaan-code`.

```
pip install pramaan_package/pramaan_verifier-1.0.0-py3-none-any.whl     # verifier only: CPU, pandas, pyarrow
pip install torch transformers peft                                     # only to run the model
```

```python
import sys
sys.path.insert(0, "examples")
from infer import load, answer                      # examples/infer.py
from pramaan.certify_text import certify_answer     # pramaan_package/

inci = "AQUA, GLYCERIN, HYDROQUINONE, LINALOOL"
item = {"inci_text": inci, "product_type": "leave_on", "product_context": "face cream"}
question = (f"I'm checking a leave-on product (face cream). Ingredients: {inci}. Is everything allowed in the EU? "
            "Flag any prohibited or restricted ingredient, any required label declaration, and any name you cannot verify.")

tok, model = load("e4")                             # downloads the base model; a GPU is recommended
text = answer(tok, model, question)

result = certify_answer(text, item)                 # checks every claim against the rule table; no model needed
print("certified:", result["certified"])            # the confirmed claims, or None if the answer has no valid block
print("to check: ", result["needs_check"])          # not refuted: the verifier cannot decide. Never read these as allowed
print("rejected: ", [c for c in result["claims"] if c[3]])      # (kind, ingredient, detail, reason), with the ones to check
print("added:    ", result["added"])                # required by the rule table, not said by the model
```

**Load with `AutoModelForImageTextToText`.** Do not load the base model with `AutoModelForCausalLM`: peft then silently drops the
adapter, and you get the untrained base model. The adapter's keys are named `model.language_model.layers…`, that class has
`model.layers…`. In our check on a Kaggle T4 it created 128 LoRA modules, and 0 of their 128 `lora_B` weights were non-zero
(`results/gpu_checks/quickstart/loads_fallback.json` in the dataset repo). `load` in `examples/infer.py` uses the right class and
stops with an error if no `lora_B` weight is non-zero.

**E5** expects rule rows before the question. Build them from the same item, then ask:

```python
from pramaan import eval_infer
text = answer(*load("e5"), eval_infer.user_message({**item, "prompt": question}, "E5"))
```

With the question alone, E5 is outside the setting it was trained and measured in.

In the Kaggle dataset `pramaan-eu-cosmetic-rules` the adapters are one folder down: use `load("adapters/e4")` there.

**What was tested.** Our tests install the package from the built release folder into a new virtual environment, certify
an answer there, and reproduce all 200 val_v1 gold answers. The quick start itself was verified on a Kaggle T4 on 17 Dec 2026
(transformers 5.20.2, peft 0.21.2): its answers were identical to the vLLM answers of our evaluation on 5 of 5 validation
items for E4 and 5 of 5 for E5 (`results/gpu_checks/quickstart_check.json` in the dataset repo). The zero-weight check in
`load` was added after that run; the loading call is the same. peft refuses to load an adapter when torchao 0.16.0 or older is
installed (the Kaggle image has 0.10.0; that run upgraded it to 0.18.0).

## What did not work

- **Certified rows did not beat plain seed rows.** E3 minus S0 is -4.1 pp [-5.5, -2.7] in exact answers.
- **E3 did not beat three worked examples.** E3 minus E0-3shot is -0.9 pp [-2.6, +0.8], which is not a clear difference.
- **E4 is not clearly better than the seed rows.** E4 minus S0 is +1.0 pp [-0.4, +2.3] (post-hoc).
- **Without rule rows, the adapters rarely cite the right rule.** Only 0.9% of E3's answers and 1.7% of E4's are exact and also cite a right rule.
- **The verifier lowers the exact answers of E3 and E4.** It removes correct flags that cite a wrong rule, so E3 goes from 10.4% to 5.3% and E4 from 15.5% to 8.3%.
- **Rules that were held out of training stay hard.** E5 answers 14.6% of those items exactly, against 30.5% of the others.

## Findings

### Today's default tokenizer reads Hindi and Telugu differently from the training stack

All five adapters ship a tokenizer that splits words at combining marks, and transformers 5.18 or later does not. Load the `tokenizer.json` in the adapter folder for Hindi and Telugu. The evidence is under "Tokenizer drift" below.

### Adaption's win rate and our accuracy point in opposite directions

![Scatter plot of Adaption best win rate against exact answers on test_v1. S0 0.5377 and 14.5%; E2 0.6711 and 0.5%; E3 0.2549 and 10.4%; E4 0.2831 and 15.5%; E5 0.0284 and 24.8%.](assets/winrate_vs_accuracy.png)

**Figure 6.** Adaption's best win rate against exact answers on test_v1, n = 2,000. Spearman rank correlation -0.7 over five adapters, descriptive only. The win rate compares each adapter with the base model on evaluations derived from its training set, and its judge is not documented. Sources `docs/ADAPTION_RUNS.md` and `results/analysis_test.json`.

The two numbers measure different things, and five adapters are too few for a test. We choose between adapters by checking answers against the rules.

## How we used Adaption, in its own app

These six screenshots show the work in the Adaption app. The run and dataset IDs are those of [ADAPTION_RUNS.md](ADAPTION_RUNS.md).

![List of datasets and AutoScientist runs in the Adaption app, with the gain of each run](assets/adaption/autoscientist_runs.png)

**Screenshot 1, the list of datasets and runs.** The Gain of each arm equals its best win rate in the API, with E2 at 67.1%, S0 at 53.8%, E4 at 28.3%, E3 at 25.5% and E5 at 2.8%. The Gemma row `eu_cosmetics_compliance_qa (augmented)` is run `cc976886-3da5-4eb4-a73d-351a1392cbd5`, an earlier exploration and not a Pramaan arm.

**Screenshot 2, the run that trained E5** (run `b2307207-1754-49b5-97b9-05a810291497`, dataset `ccbf1725-a211-4117-b6d5-dc55221908f1`). Adaption's judge prefers E5 in 3% of comparisons and the base model in 97%, while our verifier-scored test gives E5 24.8% exact answers and the base model 3.2%. The two metrics measure different things, and the Adaption judge is undocumented.

<details>
<summary>Open the screenshot of the E5 run</summary>

![AutoScientist page of the E5 run, win rate of the base model and of the adapted model](assets/adaption/run_e5.png)

</details>

**Screenshot 3, the run that trained E4** (run `be01dc35-9202-4b78-9257-72f4511359f4`, dataset `c240b3b9-97fe-47df-abf7-14507e6934b5`). It trained on 4,804 rows in four languages, and the judge prefers E4 in 28% of comparisons.

<details>
<summary>Open the screenshot of the E4 run</summary>

![AutoScientist page of the E4 run, win rate of the base model and of the adapted model](assets/adaption/run_e4.png)

</details>

**Screenshot 4, the quality evaluation of the translated validation questions** (dataset `975481c7-29bb-4aca-8c73-cc9822ac4f73`, shown in the app as its adapted version `1a7fe9b9-e503-4ea3-81e4-4ee5d03e6257`). Adaption translated our 200 validation items into French, Hindi and Telugu, and its quality score went from 6 to 7.8. This is validation data, and no model was trained on it.

<details>
<summary>Open the screenshot of the quality evaluation</summary>

![Adaption quality evaluation of the translated validation dataset, quality before and after](assets/adaption/quality_eval_valmulti.png)

</details>

**Screenshot 5, Visualize on the same validation dataset** (dataset `975481c7-29bb-4aca-8c73-cc9822ac4f73`). Its suggested charts count the ingredients and annexes that the questions and answers name.

<details>
<summary>Open the screenshot of the Visualize charts</summary>

![Adaption Visualize, suggested charts for the validation dataset](assets/adaption/visualize_valmulti.png)

</details>

**Screenshot 6, the Visualize chat on the extra English training rows** (dataset `50e5b29c-0fb9-4e0e-af08-6679e89a0f77`). The chat covered the first 1,000 of the 2,000 uploaded rows, before our certification.

<details>
<summary>Open the screenshot of the Visualize chat</summary>

![Adaption Visualize chat, completion lengths before and after, and the share of rows with a different or additional regulatory fact](assets/adaption/visualize_chat.png)

</details>

**What Visualize showed us.** We used it to see how Adaption's rewriting changed the answers, and it showed that they became 3.35 times as long and that 992 of 1,000 (99.2%) name a different or additional annex, entry number or percentage limit. Different or additional does not mean wrong, and Visualize does not check facts against the law. Our certification step does that.

**Two questions are still open.** On 17 Dec 2026 we asked in the HackCulture #adaption-hackathon channel whether `togethercomputer/Qwen3.5-4B` has the same weights as `Qwen/Qwen3.5-4B`, and how AutoScientist computes win rate and Gain. Both were unanswered at release.

## Full detail

<details>
<summary><b>The adapters and their training.</b> Lists the three released adapters, their training rows, the fixed recipe and the rule-row caveat for E1 and E5</summary>

Pramaan ("proof" in Sanskrit and Hindi) is a set of LoRA adapters for **Qwen/Qwen3.5-4B** that check a cosmetic
ingredient list against the EU Cosmetics Regulation (EC) No 1223/2009, Annexes II to VI. The answer is one
`<verdict>` JSON block (flags with rule IDs, required label declarations, names that cannot be verified) and at most
two sentences. Every training answer of the released adapters was checked, and repaired where wrong, by a rule
verifier built from the legal text, and the same verifier can certify an answer claim by claim at inference time.

| Folder | Arm | Training data | Prompt |
|---|---|---|---|
| `e3/` | E3 | 2,000 rows: Adaption-enhanced, then kept (79) or repaired (1,921) by the rule verifier | the question only |
| `e4/` | E4 | E3's 2,000 rows + 2,804 certified French, Hindi and Telugu rows (4,804) | the question only |
| `e5/` | E5 | E3's 2,000 rows with **oracle** rule rows inserted before the question | rule rows + question |

E4's French, Hindi and Telugu questions come from an Adaption translate job: 2,804 of 2,804 are identical to Adaption's
output. Certification kept 73 of Adaption's answers and repaired the other 2,731
(`docs/ADAPTION_RUNS.md`).

All three: LoRA rank 16, alpha 32, dropout 0, 2 epochs, learning rate 1e-4 (cosine, warmup 3%), loss on the answer only,
trained by Adaption AutoScientist (one iteration, no augmentation rows) with its `all-linear` setting. The adapters hold LoRA
weights for the MLP projections of all 32 layers and for the q, k, v and o projections of the 8 full-attention layers; the
attention part of the other 24 layers has none. Base model
`Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Prompt rendering, decoding (greedy,
at most 2,048 new tokens) and stop strings are in each folder's `pramaan_config.json`.

**E1 and E5 use oracle retrieval.** Their prompts contain the EU rule rows of every input name that our name
resolver matches. Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only). For v1.2 (18 Dec 2026, post-hoc) we added a curated list of everyday and other-language names to public retrieval only. On 300 other such products it raises this share from 41.8% [37.3, 45.9] to 45.3% [40.4, 49.6]. No evaluated arm used that list, and correctness on such labels is still unmeasured. E1 and E5 measure what a model does with the right rows in hand.

</details>

<details>
<summary><b>The evaluation setup.</b> States the hardware, the settings and the fixed training recipe shared by all arms</summary>

All 8 arms use the same base model, the same items, greedy decoding, float16 on 2 × Tesla T4 with vLLM, and
2,048 new tokens at most. All five trained arms (S0, E2, E3, E4, E5) deliberately used
one AutoScientist iteration with one fixed recipe: learning rate 1e-4, 2 epochs, LoRA rank 16 / alpha 32, `all-linear`
(`docs/ADAPTION_RUNS.md`). Differences between them therefore come from their data and not from tuning. Two things to keep in
mind: E4 has more rows (4,804 against 2,000), so it also trained for more steps, and each arm was trained once, so the
variation between repeated training runs is not measured.

</details>

<details>
<summary><b>All test results.</b> Table of the eight arms on test_v1 with intervals, rule-ID consistency, hallucinated ingredients and parse rate</summary>

test_v1 was run once, after explicit approval, in two frozen parts on Kaggle (E0, E0-3shot,
E1, E3 and S0, E2, E4, E5), with arms, prompts and settings fixed before the run. The first
part started while the validation run was still going, so no validation result shaped it. Nothing was changed because of
it. (The `test_protocol` records say "after the val review"; that wording is wrong, the freeze it records is not.) Intervals are 95% item-bootstrap intervals (1,000 resamples). "Exact answer" means every
flag (ingredient and verdict), label warning and cannot-verify name matches the gold answer. It **ignores rule IDs**:
an answer can be exact while citing the wrong rule (see "Exact answers that also cite the right rule"). "Rule-ID consistency"
is the share of predicted flags whose rule ID is a real rule of that ingredient. "Hallucinated ingredients" is the
share of named ingredients that are not in the input list.

| Arm | What it is | Exact answer [95% CI] | Flag F1 [95% CI] | Rule-ID consistency | Hallucinated ingredients | Parse rate |
|---|---|---|---|---|---|---|
| E0 | base model, zero-shot; output schema in the system message | 3.2% [2.5%, 4.0%] | 4.3% [3.8%, 4.9%] | 0.0% | 4.7% | 93.6% |
| E0-3shot | base model + schema + 3 fixed worked examples from s0_train (T1, T2, T5) | 11.2% [9.8%, 12.8%] | 40.3% [39.0%, 41.7%] | 19.4% | 2.7% | 92.5% |
| E1 | base model + schema + **oracle** rule rows (see the E1/E5 caveat) | 11.3% [10.0%, 12.8%] | 22.3% [21.2%, 23.4%] | 98.9% | 3.4% | 98.7% |
| S0 | LoRA on 2,000 seed rows: gold verdict + template explanation, no Adaption | 14.5% [13.0%, 16.2%] | 57.3% [55.9%, 58.7%] | 30.2% | 1.5% | 89.3% |
| E2 | LoRA on Adaption's raw output for the same 2,000 rows, uncertified | 0.5% [0.2%, 0.9%] | 11.3% [9.6%, 13.0%] | 8.7% | 7.9% | 62.6% |
| E3 | LoRA on the same 2,000 rows after the rule verifier kept (79) or repaired (1,921) them | 10.4% [9.1%, 11.9%] | 55.2% [53.8%, 56.5%] | 30.4% | 1.5% | 96.1% |
| E4 | LoRA on E3's rows + 2,804 certified fr / hi / te rows (4,804 rows) | 15.5% [13.9%, 17.2%] | 63.3% [61.9%, 64.6%] | 40.8% | 1.4% | 96.5% |
| E5 | LoRA on E3's rows re-rendered with **oracle** rule rows before the question (2,000 rows) | 24.8% [22.9%, 26.8%] | 76.8% [75.6%, 78.1%] | 99.9% | 0.6% | 100.0% |

The float32 repetition check passed for S0 and E4 (17 Dec 2026): the checked answers repeat themselves in float32 too, word for
word, so this is the models' own behaviour and not a float16 fault. Answers like that count as wrong (`docs/LIMITATIONS.md`).

</details>

<details>
<summary><b>Paired differences on the test set.</b> Table of eight comparisons, each on the same resampled items</summary>

| Difference | Meaning | Exact answer | Flag F1 |
|---|---|---|---|
| E3 − E0 | fine-tuning on certified rows vs zero-shot | +7.1 pp [+5.8, +8.5] | +50.9 pp [+49.4, +52.3] |
| E3 − E0-3shot | vs few-shot prompting | -0.9 pp [-2.6, +0.8] | +14.9 pp [+13.3, +16.4] |
| E3 − E1 | vs the base model given oracle rule rows | -1.0 pp [-2.5, +0.5] | +32.9 pp [+31.2, +34.6] |
| E3-S0 | certified Adaption rows vs seed rows | -4.1 pp [-5.5, -2.7] | -2.1 pp [-3.3, -0.9] |
| E3 − E2 | certified vs uncertified Adaption rows | +9.8 pp [+8.5, +11.4] | +43.9 pp [+41.8, +46.0] |
| E4 − E3 | adding certified fr / hi / te rows | +5.1 pp [+3.9, +6.4] | +8.0 pp [+6.9, +9.2] |
| E5 − E3 | adding oracle rule rows to the trained prompt | +14.4 pp [+12.8, +16.1] | +21.6 pp [+20.2, +22.9] |
| E5 − E1 | trained vs untrained, both with oracle rows | +13.5 pp [+11.9, +15.1] | +54.5 pp [+52.9, +55.9] |

</details>

<details>
<summary><b>Exact answers that also cite the right rule.</b> Table showing that only the arms with rule rows cite rules reliably</summary>

`cited_exact` = the answer is exact and every flag cites one of the gold answer's rule IDs. It was added after the
validation run, so it is secondary; the exact answer stays the primary metric. E3, E4 and S0 answer without rule rows
and rarely cite the right rule ID; take the rule from the verifier, not from their answers.

| Arm | Exact answer | cited_exact [95% CI] |
|---|---|---|
| E0 | 3.2% | 0.3% [0.1%, 0.5%] |
| E0-3shot | 11.2% | 0.7% [0.3%, 1.1%] |
| E1 | 11.3% | 11.3% [10.0%, 12.8%] |
| S0 | 14.5% | 0.9% [0.5%, 1.3%] |
| E2 | 0.5% | 0.4% [0.1%, 0.7%] |
| E3 | 10.4% | 0.9% [0.4%, 1.2%] |
| E4 | 15.5% | 1.7% [1.1%, 2.2%] |
| E5 | 24.8% | 24.6% [22.8%, 26.6%] |

</details>

<details>
<summary><b>Results by task.</b> Table of exact answers for list checks, limits, allergens and invented names</summary>

| Arm | T1 list check | T2 limit | T3 allergen | T5 invented names |
|---|---|---|---|---|
| E0 | 0.8% | 11.8% | 0.0% | 0.0% |
| E0-3shot | 1.8% | 42.0% | 0.3% | 0.0% |
| E1 | 0.8% | 44.2% | 0.0% | 0.0% |
| S0 | 3.0% | 51.4% | 1.0% | 1.5% |
| E2 | 1.0% | 0.0% | 0.0% | 0.8% |
| E3 | 2.6% | 36.4% | 0.0% | 1.2% |
| E4 | 4.1% | 53.6% | 0.3% | 2.0% |
| E5 | 6.0% | 83.6% | 3.7% | 4.8% |

</details>

<details>
<summary><b>Seen and unseen rules.</b> Table showing that every arm does worse on rules held out of training</summary>

83 of the 2,385 rules were held out of all training data (`data/processed/heldout_rules_v1.json`, seed 2026).
The 714 test items whose gold answer uses a held-out rule are "unseen"; validation has none.

| Arm | Seen rules: exact | Seen: n | Unseen rules: exact | Unseen: n |
|---|---|---|---|---|
| E0 | 3.7% | 1,286 | 2.5% | 714 |
| E0-3shot | 13.7% | 1,286 | 6.9% | 714 |
| E1 | 14.1% | 1,286 | 6.4% | 714 |
| S0 | 18.0% | 1,286 | 8.3% | 714 |
| E2 | 0.8% | 1,286 | 0.1% | 714 |
| E3 | 12.2% | 1,286 | 7.1% | 714 |
| E4 | 19.0% | 1,286 | 9.2% | 714 |
| E5 | 30.5% | 1,286 | 14.6% | 714 |

</details>

<details>
<summary><b>Certified Pramaan.</b> Table of the adapters alone and with the verifier, which is not independent accuracy</summary>

The verifier (`pramaan.verifier.certify`) checks every claim of an answer against the rule table and the product
type. In the rows below, claims the verifier rejects are removed and nothing is added. **The verifier is the engine
that computed the gold answers**, so these rows show what verification-gated output keeps: precision rises by
construction, and recall can only fall or stay. They are not independent accuracy.

| Row | Exact answer [95% CI] | Flag precision | Flag recall | Flag claims removed | Label-warning claims removed | Cannot-verify claims removed |
|---|---|---|---|---|---|---|
| E3 (model alone) | 10.4% [9.1%, 11.9%] | 51.8% | 59.2% | – | – | – |
| Certified Pramaan (E3 + verifier) | 5.3% [4.4%, 6.3%] | 100.0% | 32.8% | 5,229 | 825 | 3,002 |
| E4 (model alone) | 15.5% [13.9%, 17.2%] | 58.8% | 68.5% | – | – | – |
| Certified Pramaan (E4 + verifier) | 8.3% [7.1%, 9.6%] | 100.0% | 44.1% | 4,746 | 510 | 2,607 |
| E5 (model alone) | 24.8% [22.9%, 26.8%] | 70.6% | 84.2% | – | – | – |
| Certified Pramaan (E5 + verifier) | 42.2% [40.1%, 44.5%] | 100.0% | 83.8% | 2,309 | 219 | 2,767 |

</details>

<details>
<summary><b>Validation results.</b> Table of the eight arms on the 200 validation items</summary>

| Arm | Exact answer [95% CI] | Flag F1 | Parse rate |
|---|---|---|---|
| E0 | 6.5% [3.5%, 10.0%] | 3.8% | 94.5% |
| E0-3shot | 11.5% [7.5%, 16.0%] | 44.6% | 96.5% |
| E1 | 17.0% [12.0%, 22.5%] | 24.3% | 99.0% |
| S0 | 16.0% [11.0%, 21.0%] | 62.0% | 92.0% |
| E2 | 1.5% [0.0%, 3.5%] | 9.5% | 61.0% |
| E3 | 11.5% [7.5%, 16.0%] | 58.9% | 97.5% |
| E4 | 15.0% [10.0%, 20.0%] | 67.3% | 98.5% |
| E5 | 30.5% [24.5%, 37.0%] | 82.1% | 99.5% |

</details>

<details>
<summary><b>Agreement between languages.</b> Tables of exact answers and of agreement with the English answer on val_multi_v1</summary>

The 200 validation items in English plus their French, Hindi and Telugu translations (753 items: 200 en,
170 fr, 193 hi, 190 te; translations that failed the check were dropped; gold identical to the English item), run with
E0-3shot, E3 and E4.

**Exact answers by language**

| Arm | English | French | Hindi | Telugu |
|---|---|---|---|---|
| E0-3shot (untrained, 3 examples) | 11.5% | 12.4% | 10.9% | 12.1% |
| E3 (certified English rows) | 11.5% | 4.7% | 6.2% | 1.6% |
| E4 (+ certified fr / hi / te rows) | 15.5% | 15.3% | 14.5% | 12.6% |

**Same verdict as the arm's own English answer** (the parsed verdicts are compared; right or wrong does not matter here)

| Arm | French | Hindi | Telugu | All 4 languages give one verdict | All 4 languages correct |
|---|---|---|---|---|---|
| E0-3shot | 42.9% | 42.0% | 37.9% | 20.0% | 6.1% |
| E3 | 16.5% | 14.0% | 7.9% | 1.2% | 0.0% |
| E4 | 38.8% | 33.7% | 25.3% | 13.9% | 3.6% |

Hindi and Telugu prompts are the ones affected by the tokenizer finding below; every arm was encoded with its own tokenizer.

</details>

<details>
<summary><b>Tokenizer drift.</b> Explains why Hindi and Telugu prompts are encoded differently by current transformers</summary>

## Finding: trainer tokenizer drift for Qwen3.5 on Indic scripts

The adapters' `tokenizer.json` (SHA-256 `06b95093…`, identical for E2, E3, E4, E5 and S0) was saved by the training
stack with transformers 5.13.0. Its pre-tokenizer splits words with `\p{L}+`. transformers 5.18 and later load the same
base model with a `Qwen3_5Tokenizer` whose pattern is `[\p{L}\p{M}]+`, which keeps combining marks inside a word.
The two give different token IDs exactly where a script uses combining marks: in our sets, every Hindi and Telugu
prompt (383 of the 753 val_multi_v1 items, for each adapter arm) and no English or French prompt (0 differences on
val_v1, test_v1 and e3_train). A model served with today's default tokenizer therefore sees Hindi and Telugu input
tokenized differently from its training data, silently.

Our evaluation encodes every adapter arm with that arm's own training `tokenizer.json` and the base-model arms with
the base tokenizer (policy `per-arm-v1`), sends token IDs to vLLM, and checks that vLLM echoes the same IDs. The
notebook asserts 0 differences between the intended and the actual encoding before any model runs. If you serve these
adapters, load the `tokenizer.json` shipped in the adapter folder for Hindi and Telugu input.

</details>

<details>
<summary><b>Adaption training records.</b> Table of the five AutoScientist runs with Adaption's own win rate</summary>

| Arm | AutoScientist experiment | Status | Best win rate (Adaption's own judge) | Credits charged |
|---|---|---|---|---|
| S0 | `7bec6f01…` | succeeded | 0.5377 | 0 |
| E2 | `61ec63a0…` | succeeded | 0.6711 | 0 |
| E3 | `f9ef183d…` | succeeded | 0.2549 | 0 |
| E4 | `be01dc35…` | succeeded | 0.2831 | 0 |
| E5 | `b2307207…` | succeeded | 0.0284 | 0 |

AutoScientist's win rate is the share of head-to-head comparisons the adapted model wins against the base model on evaluations derived from the training dataset (Adaption docs, ["Interpreting results"](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/)); the judge is not documented. It is not one of our
metrics, and it runs opposite to our accuracy: E5's 0.0284 is the lowest win rate of the five, and E5 has the highest accuracy.
`docs/ADAPTION_FINDINGS.md` sets the two side by side. Our own scores above decide how the arms compare.

</details>

<details>
<summary><b>File fingerprints.</b> Table of the SHA-256 of every results file behind this card</summary>

| File | SHA-256 |
|---|---|
| results_test.json (merged from the two test parts) | `5f71a433b4196231b30b1cff5731a9a272c0957c89f672cd212a84439eee2ef4` |
| results_val.json | `e1bc791e26b8ab198e841e73414a042dda8c79d440fc0e7ca79c75980f3bf5a5` |
| results_val_multi.json | `692f34bd952a43d3e3a24a5c7b223a989eb7c0f37f303bbb91bad14911fb468a` |
| analysis_test.json | `354de36bcd3af309ee975d9d2f976bf13cb9da3381e80f15a407b2ade4ee5d91` |
| test_v1.jsonl | `ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6` |
| E3 / E4 / E5 test predictions | `e6b9fc3cceecf404a5fefed75d6350187543f7ab8d501218fb800ab3878e42a5` / `99eceeb660bc834bc78cfeec1f76dbdbcbf4780426cc595dbf56964645b4f709` / `3d05e0967a7cb08d9744029ea3a1054c61f2038f8208aa4b877ba7bcf6f30fe5` |

</details>

## Limitations

- Evaluation is in float16 (the T4 has no bfloat16). On 5 checked items float16 changed 1 verdict against float32 in
  transformers and none in the vLLM run we score; see `docs/LIMITATIONS.md`.
- **Annex II exceptions.** The verifier does not read the product context to rule out an Annex II exception. It answers
  `check_scope` (asks the user to check) where a product is clearly outside the exception, for example hydroquinone in a
  face cream: the ban excepts only artificial nail systems. Gold answers inherit this, so a model that says `not_allowed` is scored as
  wrong. Post-hoc count on test_v1: 99 of 6,505 gold flags are such cases; E5 said `not_allowed` for 59 of them, and accepting those
  would make 3 more of its 2,000 answers exact (E3 and E4: none). Future fix: resolve exception scopes from product type and context.
- Gold answers come from our resolver; a spelling variant it does not match has no gold flag (documented case in
  `docs/LIMITATIONS.md`).
- EU Annexes II to VI only (consolidated text of 18 May 2026, CosIng export of 13 Nov 2026). No other jurisdiction.
- E1 and E5 use oracle retrieval (see above).
- 4B parameters: answers can be wrong. Use the verifier, and the legal text, before relying on any answer.

## Changelog

- **v1.0 (17 Dec 2026).** First public release with the adapters E3, E4 and E5, the rule table, the frozen question sets and the results.
- **v1.1 (17 Dec 2026).** The float32 repetition checks passed for S0 and E4, and `examples/infer.py` now stops if an adapter was not applied. No reported number changed.
- **v1.2 (18 Dec 2026).** Post-hoc additions are a one-command check of the test numbers, 595 synonyms for public retrieval, a bigger untrained model on the validation items and a label sheet for an expert check. No adapter, frozen set or reported v1.1 number changed.

## License

Our weights delta (the LoRA tensors) is released under Apache 2.0 (`LICENSE`). The adapters only work on top of
Qwen/Qwen3.5-4B, whose licence terms, also Apache 2.0, apply to the base model (`LICENSE-Qwen3.5-4B.txt`). Our code, including `pramaan_package/`, is Apache 2.0 (`LICENSE`). The rule table and
glossary are derived from EU legal texts, © European Union, 1995-2026, source: EUR-Lex and CosIng, reused under
Decision 2011/833/EU and CC BY 4.0 with changes; only the Official Journal of the European Union is authentic. `NOTICE` lists
every source and what was changed. The training and evaluation data are ODbL-1.0 and contain information from Open Beauty Facts
(© Open Beauty Facts contributors); see `DATASET_CARD.md`.

## Citation

```bibtex
@misc{pramaan2026,
  title  = {Pramaan: Certified Data Adaptation for EU Cosmetic Ingredient Compliance in a 4B Model},
  author = {Yerramsetty Sai Venkata Suchita},
  year   = {2026},
  month  = dec,
  url    = {https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics}
}
```
