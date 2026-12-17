# Adaption runs and datasets

Read from the Adaption API on 17 December 2026 with read-only calls (SDK 0.20.0). The full records, without the account's user ID, are in the project's `docs/ADAPTION_RUNS.json`, which is not part of the release.

AutoScientist win rate is the share of head-to-head comparisons the adapted model wins against the base model on evaluations derived from the training dataset (Adaption docs, Interpreting results). The judge is not documented. Our accuracy is checked against EU rule annexes, so the two measure different things.

## AutoScientist runs

The account has six runs. Every run succeeded with training method `instruction` and LoRA.

| Arm | Run ID | Model | Iterations (done / max) | Target win rate | Best win rate | Learning rate | Epochs | LoRA r / alpha | Modules |
|---|---|---|---|---|---|---|---|---|---|
| S0 | `7bec6f01-279f-4ffb-aacf-5057324167a4` | Qwen/Qwen3.5-4B | 1 / 1 | 0.7 | 0.5377 | 0.0001 | 2 | 16 / 32 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |
| E2 | `61ec63a0-b448-42bc-a101-36f419bd0bcf` | Qwen/Qwen3.5-4B | 1 / 1 | 0.7 | 0.6711 | 0.0001 | 2 | 16 / 32 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |
| E3 | `f9ef183d-f1d5-4591-927c-127cd7d30df1` | Qwen/Qwen3.5-4B | 1 / 1 | 0.7 | 0.2549 | 0.0001 | 2 | 16 / 32 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |
| E4 | `be01dc35-9202-4b78-9257-72f4511359f4` | Qwen/Qwen3.5-4B | 1 / 1 | 0.7 | 0.2831 | 0.0001 | 2 | 16 / 32 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |
| E5 | `b2307207-1754-49b5-97b9-05a810291497` | Qwen/Qwen3.5-4B | 1 / 1 | 0.7 | 0.0284 | 0.0001 | 2 | 16 / 32 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |
| none (see below) | `cc976886-3da5-4eb4-a73d-351a1392cbd5` | google/gemma-3-4b-pt | 3 / 3 | 0.7 | 0.6122 | 1e-05 | 3 | 32 / 64 | k_proj, up_proj, o_proj, q_proj, down_proj, v_proj, gate_proj |

| Arm | Dataset ID | Created (UTC) | Completed (UTC) | Prompt / completion columns | Warm start | Download available |
|---|---|---|---|---|---|---|
| S0 | `9e4f5614-c59b-4d1c-88da-0df73249771a` | 2026-12-14T12:37:50 | 2026-12-14T13:00:21 | original_prompt / original_completion | none | yes |
| E2 | `8c033eb0-3142-4a78-83bc-faa2151ce6da` | 2026-12-14T13:02:43 | 2026-12-14T13:27:25 | original_prompt / original_completion | none | yes |
| E3 | `ab93b234-0b14-49d3-9e0e-0608f7f57996` | 2026-12-02T17:42:43 | 2026-12-02T18:27:38 | original_prompt / original_completion | none | yes |
| E4 | `c240b3b9-97fe-47df-abf7-14507e6934b5` | 2026-12-14T13:02:46 | 2026-12-14T13:27:37 | original_prompt / original_completion | none | yes |
| E5 | `ccbf1725-a211-4117-b6d5-dc55221908f1` | 2026-12-16T15:03:45 | 2026-12-16T15:30:11 | original_prompt / original_completion | none | yes |
| none | `0109892e-861a-4041-b4ad-11b344bb8295` | 2026-12-02T13:49:31 | 2026-12-02T16:21:44 | rephrased_prompt / fused_generation | none | yes |

**Mapping to our arms.** All five are confirmed: the run ID, dataset ID, creation time and win rate equal those in `models/<arm>_v1/manifest.json`, and the dataset's name and row count equal our training file's. No mapping is unconfirmed.

**The sixth run is not a Pramaan arm.** It trained Gemma 3 4B with data augmentation, was started from the Adaption web wizard, and cost about 160 credits (project ledger note, 2 December 2026). It is in no experiment or result.

## Datasets

| Dataset | ID | Used for | Rows | Status | Quality before | Quality after | Improvement | Percentile after |
|---|---|---|---|---|---|---|---|---|
| pramaan-s0-train | `9e4f5614-c59b-4d1c-88da-0df73249771a` | trained S0 | 2,000 | succeeded | not evaluated | – | – | – |
| pramaan-e2-train | `8c033eb0-3142-4a78-83bc-faa2151ce6da` | trained E2 | 2,000 | succeeded | not evaluated | – | – | – |
| pramaan-e3-train | `ab93b234-0b14-49d3-9e0e-0608f7f57996` | trained E3 | 2,000 | succeeded | not evaluated | – | – | – |
| pramaan-e4-train | `c240b3b9-97fe-47df-abf7-14507e6934b5` | trained E4 | 4,804 | succeeded | not evaluated | – | – | – |
| pramaan-e5-train | `ccbf1725-a211-4117-b6d5-dc55221908f1` | trained E5 | 2,000 | succeeded | not evaluated | – | – | – |
| eu_cosmetics_compliance_qa | `0109892e-861a-4041-b4ad-11b344bb8295` | adapted and translated (fr, hi, te): source of E2 to E5 rows; dataset of the Gemma run | 1,000 | succeeded | 5 (D) | 8 (B) | +60% | 16.7 |
| eu_cosmetics_compliance | `50e5b29c-0fb9-4e0e-af08-6679e89a0f77` | adapted, English only: source of E2 to E5 rows | 2,000 | succeeded | 5 (D) | 7.9 (B) | +58% | 16.7 |
| eu_cosmetics_compliance | `975481c7-29bb-4aca-8c73-cc9822ac4f73` | translation of the 200 validation items (val_multi_v1) | 200 | succeeded | 6 (C) | 7.8 (B) | +30% | 17.8 |
| pramaan-val-multi-v1-source | `f0c89fbf-8837-4370-ad37-19399f208a80` | second upload of the validation source, never processed | 200 | awaiting_input | not evaluated | – | – | – |
| pramaan-seed-v1 | `52ff3510-84f4-4c38-8d21-66afef241d1f` | first seed upload, used for estimates only | 1,000 | awaiting_input | not evaluated | – | – | – |
| eu_cosmetics_compliance_qa (augmented) | `19011c94-1526-4f05-8941-882868bc8ac9` | made by the Gemma run | 18,562 | succeeded | not evaluated | – | – | – |

- The five training datasets were uploaded as finished files, so Adaption has no quality score for them. The scores above belong to the datasets that Adaption rewrote or translated, before our certification.
- **The improvement percentages need care.** Adaption's detailed results, from a sample of 100 input rows per dataset, start from a higher score than the headline does:

| Dataset | Headline before → after | Detailed before → after | Detailed overall gain | Prompt quality gain | Completion quality gain |
|---|---|---|---|---|---|
| `0109892e…` | 5 → 8 (+60%) | 7.5 → 8 | +6.8% | +5.4% | +8.6% |
| `50e5b29c…` | 5 → 7.9 (+58%) | 8.1 → 7.9 | -2.6% | +2.6% | -8.3% |
| `975481c7…` | 6 → 7.8 (+30%) | 6.3 → 7.8 | +23.83% | -9.9% | +87.4% |

  For the 2,000-row English dataset (`50e5b29c…`) the headline says +58%, but the detailed results say overall quality fell by 2.6% and completion quality by 8.3%. The API does not explain the difference.
- The dataset records contain no training type, translate, localize, expand, recipe or brand-control fields. Those settings are known only from the requests in our own call ledger.

## Did E4's French, Hindi and Telugu rows come from Adaption?

**Yes, from a translate job; no localize job was used.** The questions are Adaption's translations. Most answers were rewritten by our certification step.

- Request: `datasets.adapt` on `0109892e…`, 2 December 2026, 12:49 UTC, with `translate = {languages: [fr, hi, te], sample_rate: 1.0}` (our ledger). Its run ID equals the one the API shows for that dataset today.
- Download (`full_v2.jsonl`): 4,000 rows with a `target_language` column, 1,000 each for original, French, Hindi and Telugu. There is no `translation_join_id` column; rows are joined by our own `row_id`.
- Match: every one of the 2,804 rows is found in that download by row ID and language, and its prompt is identical to Adaption's `enhanced_prompt`.

| Language | Rows in E4 | Prompt identical to Adaption's output | Answer kept by certification | Answer repaired by certification |
|---|---|---|---|---|
| fr | 861 | 861 | 17 | 844 |
| hi | 978 | 978 | 27 | 951 |
| te | 965 | 965 | 29 | 936 |
| **Total** | **2,804** | **2,804** | **73** | **2,731** |

## Base model entry (`autoscientist.list_models`)

| ID | Display name | Model size | Methods | Training types | Train with reasoning |
|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B | Qwen3.5 4B | 4B | sft, dpo | lora, full | yes |
