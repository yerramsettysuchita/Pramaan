# Pramaan, Proof-Backed Cosmetic Ingredient AI

![Pramaan. Proof-backed EU cosmetic ingredient checks with a 4B model. On 2,000 test items adapter E5 gives 24.8% exact answers and 76.8% flag F1, and 0.6% of the ingredients it names are not in the list.](docs/assets/banner.png)

**Ask if a cosmetic's ingredient list is allowed in the EU, and see every claim in the answer checked against the law.**

[![Code Apache 2.0](https://img.shields.io/badge/code-Apache_2.0-193D56)](https://github.com/yerramsettysuchita/Pramaan/blob/main/LICENSE) [![Data ODbL 1.0](https://img.shields.io/badge/data-ODbL_1.0-193D56)](https://github.com/yerramsettysuchita/Pramaan/blob/main/NOTICE) [![Hugging Face model](https://img.shields.io/badge/Hugging_Face-model-177D79)](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics) [![Hugging Face dataset](https://img.shields.io/badge/Hugging_Face-dataset-177D79)](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) [![Kaggle research notebook](https://img.shields.io/badge/Kaggle-research_notebook-177D79)](https://www.kaggle.com/code/suchitayerramsetty/pramaan-results) [![Kaggle try-it notebook](https://img.shields.io/badge/Kaggle-try_it-177D79)](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) ![Python 3.11+](https://img.shields.io/badge/python-3.11+-193D56) [![Base model Qwen3.5-4B](https://img.shields.io/badge/base_model-Qwen3.5--4B-193D56)](https://huggingface.co/Qwen/Qwen3.5-4B) ![Languages en fr hi te](https://img.shields.io/badge/languages-en_fr_hi_te-193D56)

[Model](https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics) · [Dataset](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) · [Results notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-results) · [Try it](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) · [GitHub](https://github.com/yerramsettysuchita/Pramaan) · [Kaggle data](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules) · [All versions](docs/RELEASE_LINKS.md)

> [!NOTE]
> Scope is cosmetic regulatory information only. No diagnosis, no medical advice and no legal advice. The rules are EU Annexes II to VI.

## In one minute, a small model answers and a verifier checks every claim

- **The problem.** EU cosmetics law has 2,385 annex entries with scopes, limits and label duties. The untrained Qwen3.5-4B model answers only 3.2% of our test items exactly.
- **What Pramaan does.** It trains small add-ons (LoRA adapters) on data that a rule verifier has certified. The same verifier then checks each claim of every answer.
- **The result.** On 2,000 test items, training with rule rows lifts exact answers from 11.3% (E1) to 24.8% (E5). Most answers are still not exact, so use the verifier and the legal text before you rely on one.

| Measured on test_v1, n = 2,000 | E5, trained with rule rows | E1, untrained, same rule rows | E5 minus E1 |
|---|---|---|---|
| Exact answers | **24.8%** [22.9%, 26.8%] | 11.3% [10.0%, 12.8%] | +13.5 pp [+11.9, +15.1] |
| Flag F1 | **76.8%** [75.6%, 78.1%] | 22.3% [21.2%, 23.4%] | +54.5 pp [+52.9, +55.9] |
| Invented ingredients (lower is better) | **0.6%** [0.5%, 0.8%] | 3.4% [2.9%, 3.8%] | -2.8 pp [-3.2, -2.3] |

Brackets hold 95% bootstrap intervals. E5's rule rows come from the same name resolver that computed the gold answers, so every needed row is there by construction, and recall on real-world labels is not yet measured.

## Who this is for, and where to start

| You are | What you get | Start here |
|---|---|---|
| A challenge judge | One worked answer, the test results and what did not work | [See it work](#see-it-work-on-one-face-cream), then [the results](#results-show-that-e5-gains-with-rule-rows-while-e3-falls-below-plain-seed-rows) |
| An ML researcher | Eight arms scored on a frozen test set, with intervals and failure reports | [Results notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-results) and the [model card](docs/MODEL_CARD.md) |
| In a cosmetics brand or regulatory team | A first check of an ingredient list, with a rule ID for each flag | [Try notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) |
| A developer | A verifier that runs on a CPU and three adapters you can load | [Quick start](#quick-start-for-the-verifier-and-the-adapters) |

## See it work on one face cream

We asked E5 about a leave-on face cream in the public Try notebook. This is one real answer, not a measure of accuracy.

```text
Product       face cream, leave-on
Ingredients   AQUA, GLYCERIN, HYDROQUINONE, PHENOXYETHANOL, LINALOOL, PARFUM
Question      Is everything allowed in the EU?
```

The verifier sorted the model's claims into three groups.

| Group | Claims in this answer | What the group means |
|---|---|---|
| **Confirmed** | PHENOXYETHANOL, `check_limit (EU-V-29)`<br>LINALOOL, label declaration | The rule table supports the claim |
| **Needs a check** | HYDROQUINONE, `not_allowed (EU-II-1339)` | The verifier cannot decide, so a person must read the rule |
| **Rejected** | none in this answer | The claim does not match the rule table |

E5 is right that hydroquinone is not allowed in a face cream. The law has one exception, for artificial nail systems. The verifier does not read the product context, so it cannot rule that exception out and leaves the claim open.

> [!WARNING]
> "Needs a check" does not mean "allowed". Here the open claim is about a prohibited ingredient. Read the cited rule before you act.

Check your own product in the [Try notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1). Running it needs a Kaggle account.

## How it works, with one verifier before and after the model

The verifier is built from the legal text. It certifies the training rows first, and later it checks the answers.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420} } }%%
flowchart TB
  reg["EU Regulation 1223/2009<br/>Annexes II to VI"] --> rules["Rule table<br/>2,385 rules"]
  glo["EU ingredient glossary<br/>30,418 names"] --> ver
  rules --> ver["Verifier<br/>built on the rules"]
  obf["Open Beauty Facts<br/>real product labels"] --> ada["Adaption Adaptive Data<br/>enhance"]
  ada --> tra["Adaption Translate<br/>French, Hindi, Telugu"]
  ada --> cert["Certification by the verifier<br/>keep, repair or drop"]
  tra --> cert
  ver --> cert
  cert --> sci["Adaption AutoScientist<br/>LoRA on Qwen3.5-4B"]
  sci --> e3["E3<br/>certified English rows"]
  sci --> e4["E4<br/>plus French, Hindi, Telugu"]
  sci --> e5["E5<br/>rule rows in the prompt"]
  classDef source fill:#F6FAFC,stroke:#193D56,color:#111B31
  classDef step fill:#E6F2F1,stroke:#193D56,color:#111B31
  classDef ours fill:#177D79,stroke:#111B31,color:#FFFFFF
  class reg,glo,obf,rules source
  class ada,tra,sci step
  class ver,cert,e3,e4,e5 ours
  linkStyle default stroke:#5B8A95,stroke-width:2px
```

At answer time the verifier looks up every claim the model makes. E5 reads the matching rule rows before the question, while E3 and E4 read the question alone.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"actorBkg": "#E6F2F1", "actorBorder": "#193D56", "actorTextColor": "#111B31", "actorLineColor": "#5B8A95", "signalColor": "#193D56", "signalTextColor": "#111B31"} } }%%
sequenceDiagram
  participant U as You
  participant R as Name resolver
  participant A as Adapter
  participant V as Verifier
  rect rgb(246, 250, 252)
  U->>R: ingredient list and product type
  R->>A: question, plus rule rows for E5
  A->>V: flags, rule IDs and label duties
  V->>V: look up every claim
  end
  rect rgb(230, 242, 241)
  V-->>U: confirmed, the rule supports it
  end
  rect rgb(252, 243, 224)
  V-->>U: needs a check, a person decides
  end
  rect rgb(250, 232, 230)
  V-->>U: rejected, it does not match the rule
  end
```

## Certified data, where most adapted answers needed repair

Adaption's output for our training data had 6,000 rows. The verifier kept 174 answers as they were, repaired 5,452 and dropped 374.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420} } }%%
flowchart LR
  raw["Rows from Adaptive Data<br/>6,000"] --> ver["Verifier"]
  ver --> keep["Kept as written<br/>174"]
  ver --> fix["Answer repaired<br/>5,452"]
  ver --> drop["Dropped<br/>374"]
  keep --> train["Certified pool<br/>for E3, E4 and E5"]
  fix --> train
  classDef source fill:#F6FAFC,stroke:#193D56,color:#111B31
  classDef step fill:#E6F2F1,stroke:#193D56,color:#111B31
  classDef ours fill:#177D79,stroke:#111B31,color:#FFFFFF
  class raw,drop source
  class keep,fix,train step
  class ver ours
  linkStyle default stroke:#5B8A95,stroke-width:2px
```

![Stacked bars of certification decisions. Seed v2, 108 kept, 3,643 repaired, 249 dropped; seed v3-extra, 66 kept, 1,809 repaired, 125 dropped; translated rows in E4, 73 kept, 2,731 repaired.](docs/assets/funnel.png)

**Figure 1.** What certification did to Adaption's output. Seed v2 kept 108, repaired 3,643 and dropped 249 of 4,000 rows. Of the 2,804 translated rows in E4, 73 kept Adaption's answer and 2,731 were repaired. Sources `results/certification_funnel.json` and `docs/ADAPTION_RUNS.md`.

A repaired row keeps Adaption's question, and its whole answer is replaced by the verifier's verdict and our template text. A dropped row had lost or changed part of the question. The reasons are counted in [the certification funnel](docs/CERTIFICATION_FUNNEL.md).

## Results show that E5 gains with rule rows, while E3 falls below plain seed rows

**The eight arms.** E0 is the untrained base model, E0-3shot adds three worked examples and E1 adds rule rows. The other five are trained. S0 uses plain seed rows, E2 uses Adaption's uncertified rows, E3 uses certified rows, E4 uses certified rows in four languages and E5 uses certified rows with rule rows in the prompt.

### Trained with rule rows, E5 answers 24.8% of items exactly

![Bar chart of exact answers and flag F1 on test_v1. E0 3.2% and 4.3%; E0-3shot 11.2% and 40.3%; E1 11.3% and 22.3%; S0 14.5% and 57.3%; E2 0.5% and 11.3%; E3 10.4% and 55.2%; E4 15.5% and 63.3%; E5 24.8% and 76.8%.](docs/assets/results_test.png)

**Figure 2.** All eight arms on test_v1 with 95% intervals, n = 2,000. The untrained model with the same rule rows (E1) reaches 11.3%, and the plain seed rows (S0) beat the certified rows (E3), 14.5% to 10.4%. Source `results/analysis_test.json`.

### E5 gains clearly, while E3 falls below the plain seed rows

![Forest plot of paired differences in exact answers. E5 minus E0-3shot +13.6 pp (+11.9 to +15.2), clear gain; E5 minus E1 +13.5 pp (+11.9 to +15.1), clear gain; E4 minus E0-3shot +4.2 pp (+2.4 to +5.9), clear gain; E4 minus S0 +1.0 pp (-0.4 to +2.3), no clear difference; E3 minus S0 -4.1 pp (-5.5 to -2.7), clear loss; E3 minus E2 +9.8 pp (+8.5 to +11.4), clear gain.](docs/assets/paired_test.png)

**Figure 3.** Paired differences in exact answers with 95% intervals, n = 2,000. Four differences are clear gains, E4 minus S0 is not clear (+1.0 pp [-0.4, +2.3]), and E3 minus S0 is a clear loss (-4.1 pp [-5.5, -2.7]). Sources `results/analysis_test.json` and `results/posthoc/paired_extra.json`.

### E4 leads in all four languages, and E3 drops outside English

![Bar chart of exact answers by language. English E0-3shot 11.5%, E3 11.5%, E4 15.5%; French E0-3shot 12.4%, E3 4.7%, E4 15.3%; Hindi E0-3shot 10.9%, E3 6.2%, E4 14.5%; Telugu E0-3shot 12.1%, E3 1.6%, E4 12.6%.](docs/assets/languages.png)

**Figure 4.** Exact answers on val_multi_v1, n = 753. E4's lead over E0-3shot is not a clear gain, +2.8 pp [-0.4, +6.0] over all items (post-hoc). Sources `results/analysis_val_multi.json` and `results/posthoc/paired_extra.json`.

E4 has the highest exact accuracy of the three in every language, and E3, trained in English only, drops in the other three. On consistency E4 is behind. It gives the same verdict as its own English answer on 38.8% / 33.7% / 25.3% of the French / Hindi / Telugu items, **below E0-3shot** (42.9% / 42.0% / 37.9%) and above E3 (16.5% / 14.0% / 7.9%).

<details>
<summary><b>Headline results.</b> Table of four arms on test_v1 with exact answers, flag F1, rule-ID consistency and hallucinated ingredients</summary>

Headline on test_v1 (2,000 items, scored once, 95% bootstrap intervals). The full tables are in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

| Arm | Exact answer | Flag F1 | Rule-ID consistency | Hallucinated ingredients |
|---|---|---|---|---|
| E0 base model, zero-shot | 3.2% [2.5%, 4.0%] | 4.3% | 0.0% | 4.7% |
| E3 certified adapter | 10.4% [9.1%, 11.9%] | 55.2% | 30.4% | 1.5% |
| E4 certified + fr / hi / te | 15.5% [13.9%, 17.2%] | 63.3% | 40.8% | 1.4% |
| E5 certified + oracle rule rows | 24.8% [22.9%, 26.8%] | 76.8% | 99.9% | 0.6% |

The float32 repetition check passed for E4 (17 Dec 2026). The checked answer repeats itself in float32 too, word for word, so this is the model's own behaviour and not a float16 fault. Answers like that count as wrong ([docs/LIMITATIONS.md](docs/LIMITATIONS.md)).

E5 (like the E1 prompting arm) gets rule rows in its prompt. Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only). For v1.2 (18 Dec 2026, post-hoc) we added a curated list of everyday and other-language names to public retrieval only. On 300 other such products it raises this share from 41.8% [37.3, 45.9] to 45.3% [40.4, 49.6]. No evaluated arm used that list, and correctness on such labels is still unmeasured.

</details>

<details>
<summary><b>Results by language.</b> Table of exact answers in English, French, Hindi and Telugu, and where E4's translations come from</summary>

Exact answers on val_multi_v1, which holds the 200 validation items in English and their checked translations, 753 items in all.

| Arm | English | French | Hindi | Telugu |
|---|---|---|---|---|
| E0-3shot (untrained, 3 examples) | 11.5% | 12.4% | 10.9% | 12.1% |
| E3 (certified English rows) | 11.5% | 4.7% | 6.2% | 1.6% |
| E4 (+ certified fr / hi / te rows) | 15.5% | 15.3% | 14.5% | 12.6% |

E4's French, Hindi and Telugu questions come from an Adaption translate job: 2,804 of 2,804 are identical to Adaption's output. Certification kept 73 of Adaption's answers and repaired the other 2,731 ([docs/ADAPTION_RUNS.md](docs/ADAPTION_RUNS.md)).

</details>

## Bigger model, same rules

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

The limits are one prompt, written for the 4B model and not tuned for the bigger one, float16 and a single run. Only the strict table follows our protocol, and the 12 broken objects and the cut-off answer count as wrong in all three. The full audit is in [results/baseline_large/analysis.md](results/baseline_large/analysis.md).

## How we kept it honest, with frozen sets and one test run

```mermaid
%%{init: {"theme": "base", "themeVariables": {"cScale0": "#193D56", "cScaleLabel0": "#FFFFFF", "cScaleInv0": "#5B8A95", "cScale1": "#177D79", "cScaleLabel1": "#FFFFFF", "cScaleInv1": "#5B8A95", "cScale2": "#193D56", "cScaleLabel2": "#FFFFFF", "cScaleInv2": "#5B8A95", "cScale3": "#177D79", "cScaleLabel3": "#FFFFFF", "cScaleInv3": "#5B8A95", "cScale4": "#193D56", "cScaleLabel4": "#FFFFFF", "cScaleInv4": "#5B8A95", "cScale5": "#177D79", "cScaleLabel5": "#FFFFFF", "cScaleInv5": "#5B8A95", "cScale6": "#193D56", "cScaleLabel6": "#FFFFFF", "cScaleInv6": "#5B8A95", "lineColor": "#5B8A95"} } }%%
timeline
  Before any evaluation run : Question sets frozen, SHA-256 of each written down
  17 Dec 2026, 00.25 IST : Validation run saved, English items
  17 Dec 2026, 02.54 IST : Test run saved, run once in two parts
  17 Dec 2026, 09.59 IST : Validation run in four languages saved
  17 Dec 2026, 11.57 IST : float32 decision rule written
  17 Dec 2026, 12.45 IST : GPU check saved, all 3 answers repeat in float32
  After the GPU check : v1.0 released, then v1.1
```

- **Scored once.** test_v1 was run a single time, and nothing was tuned on it.
- **Frozen files.** The SHA-256 of test_v1 starts with `ae339e52032f`, val_v1 with `c73eb1fcc6fe` and val_multi_v1 with `dad564baf50b`. The filler refuses a results file with another hash.
- **Paired bootstrap.** Every difference compares two arms on the same resampled items, with 1,000 resamples.
- **One tokenizer per arm.** Each adapter is tested with the tokenizer it was trained with.
- **Rule before the check.** The float32 decision rule was written at 11:57 IST on 17 Dec 2026, before the checks ran. The test results were already known then, and [the limitations](docs/LIMITATIONS.md) say so.
- **Post-hoc is labelled.** Comparisons that we added after seeing results are marked post-hoc.

## Check our numbers yourself

This was added in v1.2 (18 Dec 2026), after the test run. One command scores the saved answers of all eight arms again and compares the result with the published table.

```
python scripts/verify_release.py
```

It needs no GPU and no account, only this repository with pandas and pyarrow (`pip install -r requirements.txt`). It downloads the public model answers, the test set and the rule table from [Hugging Face](https://huggingface.co/datasets/yerramsettysuchita/pramaan-certified-inci) and checks each file's SHA-256. Then it recomputes exact answers, flag F1 and hallucinated ingredients for every arm, and the paired differences E5 minus E1, E4 minus E0-3shot and E4 minus S0, with their intervals.

It prints PASS or FAIL beside each value, and a difference in the last digit is a FAIL. It took under a minute on our laptop, downloads included. PASS means that our numbers follow from our files. It does not show that the gold answers are right, because they come from our own verifier.

## How we used Adaption, and what its win rate did not tell us

Adaption rewrote and translated our questions, scored the data and trained all five adapters.

| Tool | What we used it for | Rows | Dataset ID | Run ID |
|---|---|---|---|---|
| Adaptive Data, enhance and Translate | Rewrote the first seed rows and added French, Hindi and Telugu | 1,000 in, 4,000 out | `0109892e-861a-4041-b4ad-11b344bb8295` | `dataset-183b6ef0-33ae-4193-b67d-cb77b30dbcb1-1796215747095` |
| Adaptive Data, enhance | Rewrote the extra English seed rows | 2,000 | `50e5b29c-0fb9-4e0e-af08-6679e89a0f77` | `dataset-d4a0392f-d50a-4607-822e-2552296772a2-1796219480155` |
| Translate | Translated the validation questions for val_multi_v1 | 200 in, 800 out | `975481c7-29bb-4aca-8c73-cc9822ac4f73` | `dataset-1a7fe9b9-e503-4ea3-81e4-4ee5d03e6257-1797253385604` |
| AutoScientist, S0 | Trained on plain seed rows | 2,000 | `9e4f5614-c59b-4d1c-88da-0df73249771a` | `7bec6f01-279f-4ffb-aacf-5057324167a4` |
| AutoScientist, E2 | Trained on uncertified rows | 2,000 | `8c033eb0-3142-4a78-83bc-faa2151ce6da` | `61ec63a0-b448-42bc-a101-36f419bd0bcf` |
| AutoScientist, E3 | Trained on certified rows | 2,000 | `ab93b234-0b14-49d3-9e0e-0608f7f57996` | `f9ef183d-f1d5-4591-927c-127cd7d30df1` |
| AutoScientist, E4 | Trained on certified rows in four languages | 4,804 | `c240b3b9-97fe-47df-abf7-14507e6934b5` | `be01dc35-9202-4b78-9257-72f4511359f4` |
| AutoScientist, E5 | Trained on certified rows with rule rows | 2,000 | `ccbf1725-a211-4117-b6d5-dc55221908f1` | `b2307207-1754-49b5-97b9-05a810291497` |

**One recipe for every arm.** All five runs used 1 iteration with learning rate 0.0001, 2 epochs and LoRA rank 16 / alpha 32. Differences between the trained arms come from their data and not from tuning. E4 has more rows, so it also trained for more steps. A sixth run of the account trained a Gemma model and is in no result.

**Dataset quality evaluation.** Adaption's headline score rose from 5 to 8 on the first dataset, 5 to 7.9 on the second and 6 to 7.8 on the third. The gain depends on which of Adaption's numbers you read. For the second dataset the headline says +58%, and the detailed results say -2.6%. All of these scores describe the data before our certification.

### The adapter with the lowest win rate gives the most exact answers

![Scatter plot of Adaption best win rate against exact answers on test_v1. S0 0.5377 and 14.5%; E2 0.6711 and 0.5%; E3 0.2549 and 10.4%; E4 0.2831 and 15.5%; E5 0.0284 and 24.8%.](docs/assets/winrate_vs_accuracy.png)

**Figure 5.** Adaption's best win rate against exact answers on test_v1, n = 2,000. Spearman rank correlation -0.7 over five adapters, descriptive only. The win rate compares each adapter with the base model on evaluations derived from its training set, and its judge is not documented. Sources `docs/ADAPTION_RUNS.md` and `results/analysis_test.json`.

The two numbers measure different things, and five adapters are too few for a test. We choose between adapters by checking answers against the rules. Every ID and setting is in [docs/ADAPTION_RUNS.md](docs/ADAPTION_RUNS.md).

## How we used Adaption, in its own app

These six screenshots show the work in the Adaption app. The run and dataset IDs are those of [docs/ADAPTION_RUNS.md](docs/ADAPTION_RUNS.md).

![List of datasets and AutoScientist runs in the Adaption app, with the gain of each run](docs/assets/adaption/autoscientist_runs.png)

**Screenshot 1, the list of datasets and runs.** The Gain of each arm equals its best win rate in the API, with E2 at 67.1%, S0 at 53.8%, E4 at 28.3%, E3 at 25.5% and E5 at 2.8%. The Gemma row `eu_cosmetics_compliance_qa (augmented)` is run `cc976886-3da5-4eb4-a73d-351a1392cbd5`, an earlier exploration and not a Pramaan arm.

**Screenshot 2, the run that trained E5** (run `b2307207-1754-49b5-97b9-05a810291497`, dataset `ccbf1725-a211-4117-b6d5-dc55221908f1`). Adaption's judge prefers E5 in 3% of comparisons and the base model in 97%, while our verifier-scored test gives E5 24.8% exact answers and the base model 3.2%. The two metrics measure different things, and the Adaption judge is undocumented.

<details>
<summary>Open the screenshot of the E5 run</summary>

![AutoScientist page of the E5 run, win rate of the base model and of the adapted model](docs/assets/adaption/run_e5.png)

</details>

**Screenshot 3, the run that trained E4** (run `be01dc35-9202-4b78-9257-72f4511359f4`, dataset `c240b3b9-97fe-47df-abf7-14507e6934b5`). It trained on 4,804 rows in four languages, and the judge prefers E4 in 28% of comparisons.

<details>
<summary>Open the screenshot of the E4 run</summary>

![AutoScientist page of the E4 run, win rate of the base model and of the adapted model](docs/assets/adaption/run_e4.png)

</details>

**Screenshot 4, the quality evaluation of the translated validation questions** (dataset `975481c7-29bb-4aca-8c73-cc9822ac4f73`, shown in the app as its adapted version `1a7fe9b9-e503-4ea3-81e4-4ee5d03e6257`). Adaption translated our 200 validation items into French, Hindi and Telugu, and its quality score went from 6 to 7.8. This is validation data, and no model was trained on it.

<details>
<summary>Open the screenshot of the quality evaluation</summary>

![Adaption quality evaluation of the translated validation dataset, quality before and after](docs/assets/adaption/quality_eval_valmulti.png)

</details>

**Screenshot 5, Visualize on the same validation dataset** (dataset `975481c7-29bb-4aca-8c73-cc9822ac4f73`). Its suggested charts count the ingredients and annexes that the questions and answers name.

<details>
<summary>Open the screenshot of the Visualize charts</summary>

![Adaption Visualize, suggested charts for the validation dataset](docs/assets/adaption/visualize_valmulti.png)

</details>

**Screenshot 6, the Visualize chat on the extra English training rows** (dataset `50e5b29c-0fb9-4e0e-af08-6679e89a0f77`). The chat covered the first 1,000 of the 2,000 uploaded rows, before our certification.

<details>
<summary>Open the screenshot of the Visualize chat</summary>

![Adaption Visualize chat, completion lengths before and after, and the share of rows with a different or additional regulatory fact](docs/assets/adaption/visualize_chat.png)

</details>

**What Visualize showed us.** We used it to see how Adaption's rewriting changed the answers, and it showed that they became 3.35 times as long and that 992 of 1,000 (99.2%) name a different or additional annex, entry number or percentage limit. Different or additional does not mean wrong, and Visualize does not check facts against the law. Our certification step does that.

**Two questions are still open.** On 17 Dec 2026 we asked in the HackCulture #adaption-hackathon channel whether `togethercomputer/Qwen3.5-4B` has the same weights as `Qwen/Qwen3.5-4B`, and how AutoScientist computes win rate and Gain. Both were unanswered at release.

## What did not work, and two silent failures you may hit

> [!IMPORTANT]
> - **Certified rows did not beat plain seed rows.** E3 minus S0 is -4.1 pp [-5.5, -2.7] in exact answers.
> - **E3 did not beat three worked examples.** E3 minus E0-3shot is -0.9 pp [-2.6, +0.8], which is not a clear difference.
> - **E4 is not clearly better than the seed rows.** E4 minus S0 is +1.0 pp [-0.4, +2.3] (post-hoc).
> - **Without rule rows, the adapters rarely cite the right rule.** Only 0.9% of E3's answers and 1.7% of E4's are exact and also cite a right rule.
> - **The verifier lowers the exact answers of E3 and E4.** It removes correct flags that cite a wrong rule, so E3 goes from 10.4% to 5.3% and E4 from 15.5% to 8.3%.
> - **Rules that were held out of training stay hard.** E5 answers 14.6% of those items exactly, against 30.5% of the others.

> [!CAUTION]
> **Hindi and Telugu can be read differently without any warning.** The adapters ship a tokenizer that splits words at combining marks, and transformers 5.18 or later does not. All 383 Hindi and Telugu validation prompts are encoded differently by the two. Load the `tokenizer.json` in the adapter folder for these languages. The evidence is in [docs/ADAPTION_FINDINGS.md](docs/ADAPTION_FINDINGS.md).

> [!CAUTION]
> **The text-only class drops the adapter without an error.** Load the base model with `AutoModelForImageTextToText`. With `AutoModelForCausalLM`, peft created LoRA modules with 128 `lora_B` weights and 0 of them were non-zero, so you get the untrained model. `examples/infer.py` stops if that happens.

## Quick start for the verifier and the adapters

> [!TIP]
> The [Try notebook](https://www.kaggle.com/code/suchitayerramsetty/pramaan-try-v1) needs no setup on your computer. Copy it on Kaggle, change the product and run all cells.

**1. Get the files.** The adapters, the verifier package and the example script are in the Hugging Face model repo.

```
pip install huggingface_hub
hf download yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics --local-dir pramaan-model
cd pramaan-model
```

**2. Install.** The verifier alone runs on a CPU.

```
pip install pramaan_package/pramaan_verifier-1.0.0-py3-none-any.whl     # verifier only: CPU, pandas, pyarrow
pip install torch transformers peft                                     # only to run the model
```

**3. Ask a question and check the answer.**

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

**E5 needs rule rows before the question.** Build them from the same item, then ask.

```python
from pramaan import eval_infer
text = answer(*load("e5"), eval_infer.user_message({**item, "prompt": question}, "E5"))
```

With the question alone, E5 is outside the setting it was trained and measured in.

Steps 2 and 3 were run on a Kaggle T4 on 17 Dec 2026 (transformers 5.20.2, peft 0.21.2). The answers were identical to those of our evaluation on 5 of 5 validation items for E4 and 5 of 5 for E5. The [model card](docs/MODEL_CARD.md) has the notes on versions.

## Reproduce the numbers without a GPU

The frozen question sets are on Hugging Face and not in this repository, so the second command fetches them. The models' answers are in the `results/*.zip` files.

```
pip install -r requirements.txt pytest huggingface_hub
hf download yerramsettysuchita/pramaan-certified-inci --repo-type dataset --include "data/processed/*" --local-dir .
python scripts/analyse_results.py --val "results/Pramaan Evaluation.zip" --val-multi "results/Pramaan Evaluation 2.zip" --test-a "results/Evaluation - Test A.zip" --test-b "results/Evaluation - Test B.zip" --fp32-checks results/gpu_checks/fp32_repeat_checks.json --out results/recheck
python -m pytest tests/test_verifier.py tests/test_score.py
```

Compare `results/recheck/analysis_test.json` with `results/fp32_checked/analysis_test.json`. The two files are byte-identical on our machine. `python scripts/fill_results.py` then writes the numbers into this README and the cards. To run the models again, follow [kaggle/UPLOAD_STEPS.md](kaggle/UPLOAD_STEPS.md).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420} } }%%
flowchart LR
  repo["Pramaan"] --> data["data<br/>rule table, glossary, source hashes"]
  repo --> src["src/pramaan<br/>verifier, scorer, evaluation"]
  repo --> scripts["scripts<br/>one command per build step"]
  repo --> tests["tests<br/>checks for code and documents"]
  repo --> kaggle["kaggle<br/>evaluation and public notebooks"]
  repo --> docs["docs<br/>cards, limitations, figures"]
  repo --> results["results<br/>answers, scores, GPU checks"]
  classDef source fill:#F6FAFC,stroke:#193D56,color:#111B31
  classDef step fill:#E6F2F1,stroke:#193D56,color:#111B31
  classDef ours fill:#177D79,stroke:#111B31,color:#FFFFFF
  class repo source
  class data,scripts,tests,kaggle,docs,results step
  class src ours
  linkStyle default stroke:#5B8A95,stroke-width:2px
```

<details>
<summary><b>Documents.</b> Lists the cards, the write-up and the record of what went wrong</summary>

- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) has the adapters, all 8 arms, paired differences, seen vs unseen rules, the Certified Pramaan rows, cross-lingual consistency and the Indic tokenizer finding.
- [docs/DATASET_CARD.md](docs/DATASET_CARD.md) has the rule table, evaluation sets and training sets.
- [docs/HACKCULTURE_SUBMISSION.md](docs/HACKCULTURE_SUBMISSION.md) is the challenge write-up.
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) records what was measured to go wrong.
- [docs/RELEASE_LINKS.md](docs/RELEASE_LINKS.md) has versions and commits. The current release is v1.1.
- Kaggle holds [the adapters, data and results](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-eu-cosmetic-rules) and [the evaluation code](https://www.kaggle.com/datasets/suchitayerramsetty/pramaan-code).

</details>

<details>
<summary><b>Source files.</b> Lists the original downloads behind the rule table and the questions, which are not in git</summary>

`data/raw/` holds the original downloads and is never edited. `data/SOURCES_MANIFEST.json` has the SHA-256 and origin of every source file.

| Folder | What it holds |
|---|---|
| `eu_annexes/` | CosIng exports of Annexes II to VI, last update 13 Nov 2026 |
| `eu_glossary/` | Implementing Decision (EU) 2025/1175, 30,418 ingredient names |
| `eu_regulation/` | Regulation 1223/2009 consolidated 18 May 2026, the original 2009 text, Regulation 2023/1545 |
| `india/` | Cosmetics Rules 2020 (CDSCO) |
| `openbeautyfacts/` | `beauty.parquet`, 81,618 products (ODbL licence) |

</details>

<details>
<summary><b>Setup on Windows.</b> Lists four steps with a check for each</summary>

1. Put the project in a short path, for example `C:\Projects\Pramaan`.
   Check that the folder contains `README.md`, `data`, `src` and `scripts`.
2. Open a terminal in that folder and create a virtual environment.
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Check that the prompt starts with `(.venv)` and `pip list` shows pandas and pyarrow.
3. If you have the original downloads in `data/raw/`, verify them.
   ```
   python scripts/verify_sources.py
   ```
   Check that the last line reads `ALL OK (12/12 files)`.
4. Optional, only to rebuild the glossary table yourself. Install poppler so `pdftotext` works, then run `python scripts/build_glossary.py`.
   Check for `entries 30418 / expected 30418 · missing 0`. The JSON is already included, so this step can be skipped.

</details>

## Limitations to know before you rely on an answer

- **Most answers are not exact.** E5 answers 24.8% of the test items exactly.
- **Perfect retrieval.** E1 and E5 get their rule rows from the resolver that computed the gold answers, so a real label may go worse.
- **Annex II exceptions.** The verifier answers `check_scope` even where a product is clearly outside an exception. Gold answers inherit this in 99 of 6,505 gold flags on test_v1 (post-hoc count).
- **float16 can change an answer.** The evaluation ran in float16 on T4 cards. In a transformers check of five items, one verdict changed against float32.
- **EU only.** It covers Annexes II to VI of one regulation and no other jurisdiction.

The full record, with the file behind each statement, is in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Changelog

- **v1.0 (17 Dec 2026).** First public release with the adapters E3, E4 and E5, the rule table, the frozen question sets and the results.
- **v1.1 (17 Dec 2026).** The float32 repetition checks passed for S0 and E4, and `examples/infer.py` now stops if an adapter was not applied. No reported number changed.
- **v1.2 (18 Dec 2026).** Post-hoc additions are a one-command check of the test numbers, 595 synonyms for public retrieval, a bigger untrained model on the validation items and a label sheet for an expert check. No adapter, frozen set or reported v1.1 number changed.

## Licences, citation and thanks

**Licences.** Code is Apache 2.0. Evaluation and training data are ODbL-1.0, derived from Open Beauty Facts. The adapters are Apache 2.0 for our weights delta, on top of Qwen3.5-4B (Apache 2.0). [NOTICE](NOTICE) lists every source.

**Data rules.**

- Ground truth comes only from binding legal text (EU annexes, glossary, regulations). Comedogenic ratings, "clean beauty" lists and app scores are excluded.
- Files in `data/raw/` are never edited. Every derived table is rebuilt by a script.
- Open Beauty Facts data is ODbL, so any derived product split is released under ODbL with attribution.
- IS 4707 (India, BIS) is copyrighted and is not stored here.

**Citation.**

```bibtex
@misc{pramaan2026,
  title  = {Pramaan: Certified Data Adaptation for EU Cosmetic Ingredient Compliance in a 4B Model},
  author = {Yerramsetty Sai Venkata Suchita},
  year   = {2026},
  month  = dec,
  url    = {https://huggingface.co/yerramsettysuchita/pramaan-qwen3.5-4b-eu-cosmetics}
}
```

**Acknowledgements.** Thanks to [Adaption Labs](https://adaptionlabs.ai) for Adaptive Data and AutoScientist, to HackCulture for the Adaptive Intelligence Challenge (submission window 10 to 17 Dec 2026), to the [Open Beauty Facts](https://world.openbeautyfacts.org) contributors for the product labels, and to EUR-Lex and CosIng for the legal text and annex tables.

**Author.** Yerramsetty Sai Venkata Suchita, on [GitHub](https://github.com/yerramsettysuchita), [Hugging Face](https://huggingface.co/yerramsettysuchita) and [Kaggle](https://www.kaggle.com/suchitayerramsetty).
