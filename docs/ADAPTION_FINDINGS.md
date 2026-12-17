# Findings from training with Adaption AutoScientist

Two things we found while training five LoRA adapters for Qwen/Qwen3.5-4B with Adaption's AutoScientist (SDK, LoRA r16,
2 epochs, no augmentation) and evaluating them ourselves. Both are measured; where we do not know something, we say
so.

## 1. The adapters ship a tokenizer that splits Hindi and Telugu differently from current transformers

**What the adapters contain.** All five adapters (S0, E2, E3, E4, E5) ship the same `tokenizer.json`
(SHA-256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`). Their `config.json` records
`"transformers_version": "5.13.0"` and their `tokenizer_config.json` gives `"tokenizer_class": "Qwen2Tokenizer"`.
The word pattern in that file's pre-tokenizer is `\p{L}+`.

**What the base model contains.** The base snapshot (`Qwen/Qwen3.5-4B` at `851bf6e8…`) has the pattern
`[\p{L}\p{M}]+`, which keeps combining marks (Unicode category M) inside a word. Devanagari and Telugu use combining
marks for vowel signs. The pattern `\p{L}+` breaks a word at every such mark.

**Which loader gives which pattern.** We encoded every rendered evaluation prompt with four tokenizers, under 13
transformers versions (tokenizers 0.23.3 throughout):

| transformers | AutoTokenizer(base) vs the adapters' `tokenizer.json` | AutoTokenizer(adapter folder) vs its own `tokenizer.json` |
|---|---|---|
| 5.13.0 (the training stack), 5.16.1, 5.17.0 | 0 texts differ | 0 texts differ |
| 5.18.0, 5.19.0, 5.20.0, 5.20.1, 5.20.2 (Kaggle), 5.21.0, 5.21.1, 5.22.0, 5.22.1, 5.22.2 | 2,681 texts differ | 2,681 texts differ |

From 5.18 on, `AutoTokenizer` loads Qwen3.5 as `Qwen3_5Tokenizer` with `[\p{L}\p{M}]+`, even from the adapter folder.

**Exact counts.**
- Evaluation prompts: the 2,681 texts are 383 per arm × 7 arms of val_multi_v1. 383 = every Hindi (193) and Telugu
  (190) item. No English or French text differs: 0 on val_v1, on test_v1 (2,000 items, none with a combining mark)
  and on e3_train.
- Training data: e4_train has 4,804 rows, 1,943 with combining marks (Hindi 978, Telugu 965). Under transformers
  5.20.2, `AutoTokenizer` on the adapter folder encodes exactly those 1,943 rows differently from the shipped
  `tokenizer.json`. Under 5.13.0 it encodes 0 rows differently.
- The real Kaggle val run (transformers 5.20.2) recorded 0 differences between the intended and the actual encoding
  for all 8 arms, and 0 between the training tokenizer and vLLM's text tokenization on val_v1, which has no Hindi or
  Telugu.

**Consequence.** A model served with today's default loader sees Hindi and Telugu input tokenized differently from how
the training stack tokenized its training data, and nothing warns about it. Our evaluation encodes each adapter arm with
its own shipped `tokenizer.json` and each base-model arm with the base tokenizer (policy `per-arm-v1`), sends token IDs
to vLLM, and asserts 0 differences before any model runs. If you serve these adapters, load the shipped
`tokenizer.json` for Hindi and Telugu input.

**Not known.** Whether Adaption's stack meant to save the `\p{L}+` pattern, and whether the base weights behind
`togethercomputer/Qwen3.5-4B` (the adapters' `base_model_name_or_path`) are byte-identical to `Qwen/Qwen3.5-4B`. Both
are unknown to us. We asked about the weights in the HackCulture #adaption-hackathon channel on 17 Dec 2026, and the question is
unanswered at release.

Evidence: `_local/tokcheck/out/cmp_*.json` (one file per transformers version), `_local/tokcheck/out/f1_e4_check.txt`,
the `tokenizer_check` record in each Kaggle `results_<mode>.json`.

## 2. Adaption's best win rate and our accuracy run in opposite directions

Each AutoScientist run reports a "best win rate". AutoScientist's win rate is the share of head-to-head comparisons the adapted model wins against the base model on evaluations derived from the training dataset (Adaption docs, ["Interpreting results"](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/)); the judge is not documented.
We asked in the same channel on 17 Dec 2026 how win rate and Gain are computed, and that question is also unanswered at release.
We therefore treat it only as Adaption's own number. Every run charged 0 credits.

**Validation set (val_v1, 200 items, English; from `analysis_val.json`):**

| Adapter | Trained on | Adaption best win rate | exact accuracy | flag F1 | cited_exact (secondary) |
|---|---|---|---|---|---|
| E2 | Adaption's raw output (enhanced prompt + completion) | 0.6711 | 1.5% | 9.5% | 1.5% |
| S0 | original seed prompts + gold verdict + template explanation | 0.5377 | 16.0% | 62.0% | 1.5% |
| E4 | E3 + certified fr / hi / te rows (4,804) | 0.2831 | 15.0% | 67.3% | 2.5% |
| E3 | Adaption's prompts, certified completions (2,000) | 0.2549 | 11.5% | 58.9% | 1.5% |
| E5 | E3's rows with rule rows before the question | 0.0284 | 30.5% | 82.1% | 30.0% |

S0 passed its float32 repetition check on 17 Dec 2026; answers that repeat themselves are scored as wrong (`docs/LIMITATIONS.md`).

On val, ranking the five adapters by win rate and by our exact accuracy gives Spearman ρ = −0.6. Ranking by flag F1
instead gives ρ = −0.7. With five adapters this is descriptive only, not a test. The arm Adaption rated highest (E2,
trained on its own uncertified output) is the lowest, or tied for the lowest, on each metric in this table. The arm it rated lowest (E5) is the
highest.

**Test set (test_v1, 2,000 items; scored once, nothing tuned on it):**

| Adapter | Adaption best win rate | exact accuracy | flag F1 | cited_exact (secondary) |
|---|---|---|---|---|
| E2 | 0.6711 | 0.5% | 11.3% | 0.4% |
| S0 | 0.5377 | 14.5% | 57.3% | 0.9% |
| E4 | 0.2831 | 15.5% | 63.3% | 1.7% |
| E3 | 0.2549 | 10.4% | 55.2% | 0.9% |
| E5 | 0.0284 | 24.8% | 76.8% | 24.6% |

S0 and E4 passed the same check on test.

On test the two rankings also run in opposite directions: Spearman ρ = −0.7 for exact accuracy and for flag F1 (five
adapters, descriptive only).

exact accuracy matches flags on (ingredient, verdict) and ignores the cited rule ID. cited_exact also requires every
flag to cite a rule of the gold answer; it was added after the val run, so it is a secondary metric.

**What this means for us.** A judge's win rate is not a substitute for checking answers against the regulation. We
choose between adapters by our own verified metrics.

Evidence: `logs/train_{s0,e2,e4,e5}_v1.log`, `logs/train_e3_v2.log` (experiment IDs, win rates, credits),
`results/analysis_val.json`, `results/analysis_test.json`.

## 3. How we used Adaption, in its own app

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
