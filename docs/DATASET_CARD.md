# Pramaan dataset card

![Pramaan data. EU cosmetic rules, frozen test questions and certified training rows. 2,385 EU annex rules, 2,000 frozen test items, 4,804 certified training rows.](assets/banner_dataset.png)

[Model](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics) · [Dataset](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) · [Results notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-results) · [Try it](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) · [GitHub](https://github.com/yerramsettysuchita/Pramaan) · [Kaggle data](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules) · [All versions](RELEASE_LINKS.md)

**Pramaan data holds EU cosmetic rules in machine-readable form, test questions with gold answers, and the rows that trained the adapters.** A verifier built from the legal text computes every gold answer. The test set was scored once and is published here with its results.

[![Licence ODbL 1.0](https://img.shields.io/badge/licence-ODbL_1.0-193D56)](https://opendatacommons.org/licenses/odbl/1-0/) ![Languages en fr hi te](https://img.shields.io/badge/languages-en_fr_hi_te-193D56) ![EU rules](https://img.shields.io/badge/EU_rules-2,385-177D79) ![Test items](https://img.shields.io/badge/test_items-2,000-177D79)

Scope: cosmetic regulatory information only. Not medical, legal or safety advice.

## One verifier connects the law, the training rows and the answers

![Pipeline diagram. EU Regulation 1223/2009 becomes a table of 2,385 rules and a verifier. Open Beauty Facts labels go through Adaption Adaptive Data, certification by the verifier and AutoScientist LoRA training on Qwen3.5-4B to give adapters E3, E4 and E5. Each answer is checked by the same verifier and its claims are confirmed, need a check or are rejected.](assets/pipeline.png)

**Figure 1.** The pipeline. 2,385 rules from the EU annexes drive one verifier. It certifies the rows that Adaption's Adaptive Data enhanced and translated, and later it sorts each claim of an answer into confirmed, needs a check or rejected. Source `docs/assets/pipeline.mmd`.

## The verifier repaired most of the rows that Adaption rewrote

![Stacked bars of certification decisions. Seed v2, 108 kept, 3,643 repaired, 249 dropped; seed v3-extra, 66 kept, 1,809 repaired, 125 dropped; translated rows in E4, 73 kept, 2,731 repaired.](assets/funnel.png)

**Figure 2.** What certification did to Adaption's output. Seed v2 kept 108, repaired 3,643 and dropped 249 of 4,000 rows. Of the 2,804 translated rows in E4, 73 kept Adaption's answer and 2,731 were repaired. Sources `results/certification_funnel.json` and `docs/ADAPTION_RUNS.md`.

Adaption's questions survive in the kept and repaired rows, while most of its answers do not. The [funnel counts](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci/blob/main/results/certification_funnel.json) give the reasons for each repair and drop.

## Three question sets are frozen, and four of the five training sets have the same mix of tasks

| Set | Rows | T1 list check | T2 limit | T3 allergens | T5 invented names | Languages |
|---|---|---|---|---|---|---|
| `val_v1` | 200 | 80 | 50 | 30 | 40 | en |
| `val_multi_v1` | 753 | 309 | 177 | 111 | 156 | en, fr, hi, te |
| `test_v1` | 2,000 | 800 | 500 | 300 | 400 | en |
| `s0`, `e2`, `e3` and `e5_train`, each | 2,000 | 800 | 500 | 300 | 400 | en |
| `e4_train` | 4,804 | 1,965 | 1,124 | 727 | 988 | en, fr, hi, te |

**Table 1.** Rows per set and task. Sources `results/analysis_*.json` and `results/certification_funnel.json`.

## Three example rows

| Question | Gold answer | Set |
|---|---|---|
| A leave-on product contains POLYSILICONE-15 at 13%. Is that within the EU limit under Regulation (EC) No 1223/2009? | `over_limit`, rule `EU-VI-26` | `val_v1`, T2 |
| Here is the ingredient list of a leave-on product (deodorant): ALCOHOL DENAT, BUTANE, PROPANE, CALCIUM LINOLEYL NIACINATE, PARFUM, PROPYLENE GLYCOL, ETHYLHEXYLGLYCERIN. Under the EU Cosmetics Regulation (EC) No 1223/2009, which of these ingredients are prohibited or restricted, and does anything need a label warning? | cannot verify `CALCIUM LINOLEYL NIACINATE`, an invented name | `val_v1`, T5 |
| ఒక లీవ్-ఆన్ ఉత్పత్తిలో 0.03% HEXAMIDINE ఉంది. Regulation (EC) No 1223/2009 కింద ఇది EU పరిమితిలో ఉందా? | `within_limit`, rule `EU-V-47` | `val_multi_v1`, T2, Telugu |

**Table 2.** Real rows from the two validation sets. Sources `data/processed/val_v1.jsonl` and `data/processed/val_multi_v1.jsonl`.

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
<summary><b>What is in this dataset and where it comes from.</b> Table of the four sources with their versions</summary>

Data for checking cosmetic ingredient lists against the EU Cosmetics Regulation (EC) No 1223/2009, Annexes II to
VI: a machine-readable rule table built from the legal text, three evaluation sets with gold answers computed by a
rule verifier, and the five training sets of the Pramaan adapters.

| Source | Version | Used for |
|---|---|---|
| Regulation (EC) No 1223/2009, consolidated text | 18 May 2026 (plus the 2009 original and Regulation (EU) 2023/1545) | rule wording and scope |
| CosIng exports of Annexes II to VI | last update 13 Nov 2026 | the rule table |
| Commission Implementing Decision (EU) 2025/1175, ingredient glossary | 30,418 names | "cannot verify" decisions |
| Open Beauty Facts, `beauty.parquet` | 81,618 products (ODbL) | real ingredient lists in the prompts |

Ground truth comes only from binding legal text. Comedogenic ratings, "clean beauty" lists and app scores are not
used. Files in `data/raw/` are never edited; every derived table is rebuilt by a script.

</details>

<details>
<summary><b>The rule table.</b> Counts the rules per annex and describes their fields</summary>

`data/interim/rules_eu_v1.parquet` (and `.csv`): 2,385 rules, one per annex entry: Annex II (prohibited) 1,758,
Annex III (restricted) 381, Annex IV (colourants) 154, Annex V (preservatives) 58, Annex VI (UV filters) 34. Each
rule has its ID (`EU-<annex>-<entry>`), names, product-type scope, limits and conditions as parsed from the annex.

</details>

<details>
<summary><b>How gold answers are computed.</b> Explains the verifier, its known gap and the four tasks</summary>

Every gold answer is computed by `pramaan.verifier.analyse` from the rule table, the glossary and the product type:
flags (ingredient, rule ID, verdict), fragrance allergens that must be declared, and names that are not in the
glossary. The verifier reproduces all 200 val_v1 gold answers. Gold answers can miss an ingredient whose spelling the
resolver does not match (one documented case in `docs/LIMITATIONS.md`).

Tasks: **T1** full list check, **T2** one ingredient at a stated concentration (limit check), **T3** fragrance
allergen declaration, **T5** lists containing invented ingredient names that must be reported as "cannot verify".

</details>

<details>
<summary><b>The evaluation sets.</b> Table of the three frozen files with task mix, languages, held-out rules and SHA-256</summary>

| File | Items | T1 / T2 / T3 / T5 | Languages | Items using a held-out rule | SHA-256 |
|---|---|---|---|---|---|
| `val_v1.jsonl` | 200 | 80 / 50 / 30 / 40 | en | 0 | `c73eb1fcc6fe96c3f8f15c4caeb55d6cd7c6e512a1d69d36e4b1a2d27f71e9d7` |
| `val_multi_v1.jsonl` | 753 | 309 / 177 / 111 / 156 | en 200, fr 170, hi 193, te 190 | 0 | `dad564baf50b249a31ee7aa9de24be4731091b199d3b0f71a7af74a97f956a3f` |
| `test_v1.jsonl` | 2,000 | 800 / 500 / 300 / 400 | en | 714 | `ae339e52032f6725becc7cac1a928dcda56d01d62f5a3951d989e122d45811d6` |

Each set has a `.sha256` file next to it, and every evaluation checks it before running. val_multi_v1 holds the
val_v1 items in English and their French, Hindi and Telugu translations; a translation that lost an ingredient or a
number was dropped (`val_multi_v1_dropped.json`), and every kept item has the English item's gold answer. test_v1 was
scored once, after explicit approval and with everything frozen; nothing was changed because of it.

**Held-out rules.** 83 rules (`heldout_rules_v1.json`, seed 2026) appear in no training row. The 714 test items whose
gold answer uses one of them measure generalisation to unseen rules.

</details>

<details>
<summary><b>The training sets.</b> Table of the five files with how each was made, and the overlap checks</summary>

| File | Rows | Languages | How it was made |
|---|---|---|---|
| `s0_train.jsonl` | 2,000 | en | seed prompts + the verifier's gold verdict + a template explanation (no Adaption) |
| `e2_train.jsonl` | 2,000 | en | the same 2,000 seed rows enhanced by Adaption, uncertified |
| `e3_train.jsonl` | 2,000 | en | E2's rows checked by `pramaan.certify_adapted`: 79 kept, 1,921 repaired (gold verdict block, explanation checked or replaced by the template) |
| `e4_train.jsonl` | 4,804 | en 2,000, fr 861, hi 978, te 965 | E3's 2,000 rows + 2,804 certified French, Hindi and Telugu rows (across all 4,804 rows: 152 kept, 4,652 repaired) |
| `e5_train.jsonl` | 2,000 | en | E3's rows with the **oracle** rule rows of every resolved input name inserted before the question; completions identical to E3's |

Overlap checks (`pramaan.trainsets`) run when each set is built. For E5 every count against test_v1, val_v1 and
val_multi_v1 is 0 (prompts, source seed prompts, products, T2 ingredient + concentration pairs, held-out rules, and
evaluation questions inside the rule-row context), and no held-out rule row appears in any E5 prompt
(`e5_train_checks.json`). For E5 (and the E1 prompting arm): Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only). For v1.2 (18 Dec 2026, post-hoc) we added a curated list of everyday and other-language names to public retrieval only. On 300 other such products it raises this share from 41.8% [37.3, 45.9] to 45.3% [40.4, 49.6]. No evaluated arm used that list, and correctness on such labels is still unmeasured.

</details>

<details>
<summary><b>How the data relates to the results.</b> Points to the result files and their analysis</summary>

On test_v1 the zero-shot base model (E0) answers 3.2% of the items exactly and the E3
adapter 10.4%; the model card has every arm, interval and split. In the dataset repo and the Kaggle
dataset, `results/` holds the merged result files of
the Kaggle runs (`results_val.json`, `results_val_multi.json`, `results_test.json`) and their analysis (`analysis_*.json` and `.md`).
`results/gpu_checks/` holds the float32 repetition checks and the quick-start check of 17 Dec 2026.

</details>

<details>
<summary><b>The verifier as a Python package.</b> Shows how to install it and check one answer on a CPU</summary>

`pramaan_package/` in this repo installs with pip and holds the verifier that computed the gold answers, the name
resolver, the rule table data and the prompt builder. It checks a model answer claim by claim on a CPU:

```
pip install pramaan_package/pramaan_verifier-1.0.0-py3-none-any.whl
python -m pramaan.certify_text --inci "AQUA, GLYCERIN, HYDROQUINONE" --product-type leave_on --context "face cream" --answer answer.txt
```

</details>

## Changelog

- **v1.0 (17 Dec 2026).** First public release with the adapters E3, E4 and E5, the rule table, the frozen question sets and the results.
- **v1.1 (17 Dec 2026).** The float32 repetition checks passed for S0 and E4, and `examples/infer.py` now stops if an adapter was not applied. No reported number changed.
- **v1.2 (18 Dec 2026).** Post-hoc additions are a one-command check of the test numbers, 595 synonyms for public retrieval, a bigger untrained model on the validation items and a label sheet for an expert check. No adapter, frozen set or reported v1.1 number changed.

## License and attribution

**This dataset is released under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) (ODbL-1.0).** It contains
information from [Open Beauty Facts](https://world.openbeautyfacts.org), © Open Beauty Facts contributors, which is made available
under the Open Database License 1.0. If you publish a database derived from it, keep this attribution and share it under the ODbL.

The parts with their own terms:

| What | License | Source and credit |
|---|---|---|
| Evaluation and training sets (product ingredient lists, questions, answers) | ODbL-1.0 | derived from Open Beauty Facts, © Open Beauty Facts contributors |
| Rule table, name index, glossary | CC BY 4.0, and Decision 2011/833/EU for the legal texts | © European Union, 1995-2026, EUR-Lex and CosIng; parsed, normalised and indexed by us |
| Code in `pramaan_package/` | Apache 2.0 (`LICENSE`) | the Pramaan authors |
| LoRA adapters, where included | Apache 2.0 for our weights delta; the Qwen3.5-4B licence (Apache 2.0) applies to the base model | `MODEL_CARD.md` |

Only the Official Journal of the European Union is authentic and produces legal effects. `NOTICE` lists every act used, with
its link, and what was changed. IS 4707 (India, BIS) is copyrighted and is not included.
