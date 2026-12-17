# Limitations

This file lists limitations that were measured, with the file each statement comes from.

## Evaluation runs in float16, and float16 can change an answer

**What we measured.** The model was run on the same 5 validation prompts in float32 and in float16. 3 of the 5 outputs were byte-identical. 2 differed, and on 1 of those (val-T2-0080) the verdict label changed. float32 said `within_limit` and float16 said `not_allowed`.

**Why evaluation is in float16.** Qwen3.5-4B ships bfloat16 weights. The Kaggle GPUs are Tesla T4 cards with compute capability 7.5 ([smoke run 2 log](../_audit/kaggle_smoke2/pramaan-smoke.log), line 484). The T4 has no native bfloat16 support, so vLLM casts the weights to float16 ([run 1 vLLM log](../_audit/kaggle_run1/logs/val/vllm-gpu0.log), line 10: "Casting torch.bfloat16 to torch.float16"). float32 fits on the card but is far slower, so we use it only as a check.

### The 5 items

The source of every row is [data/processed/fp32_repetition_evidence_v1.json](../data/processed/fp32_repetition_evidence_v1.json), written by [scripts/record_fp32_evidence.py](../scripts/record_fp32_evidence.py). That script reads the run 1 float32 outputs ([E0.gate.hf-float32.json](../_audit/kaggle_run1/predictions/val/E0.gate.hf-float32.json)) and the smoke run 2 float16 outputs ([pramaan-smoke.log](../_audit/kaggle_smoke2/pramaan-smoke.log), lines 1617 to 1633). The arm is E0 (base model, zero-shot). Prompts were matched by SHA-256.

| Item | float32 tokens | float16 tokens | Byte-identical |
|---|---|---|---|
| val-T1-0000 | 207 | 207 | yes |
| val-T2-0080 | 97 | 106 | no, and the verdict label changed |
| val-T3-0130 | 451 | 451 | yes |
| val-T5-0160 | 192 | 196 | no, same flags with different wording |
| val-T1-0011 | 2048 | 2048 | yes (both hit the token limit while repeating) |

### val-T2-0080 in detail

| | Rule cited | Verdict |
|---|---|---|
| float32 | EU-II-10 | `within_limit` |
| float16 | EU-II-10 | `not_allowed` |
| Gold answer ([val_v1.jsonl](../data/processed/val_v1.jsonl)) | EU-III-260 | `over_limit` |

The item asks about HC YELLOW NO 7 at 0.325% in an oxidative hair dye. In the [rule table](../data/interim/rules_eu_v1.parquet), EU-III-260 is HC Yellow No 7 with a maximum of 0.25% in oxidative hair dye products, so 0.325% is over the limit. EU-II-10 is trichloroacetic acid. Both precisions cited the wrong rule, so on this item float16 did not turn a correct answer into a wrong one. It did change the label the scorer reads.

### What this measurement cannot tell you

1. **It is 5 items.** It shows that float16 can change a verdict. It gives no rate for how often that happens.
2. **The float16 side of this table is transformers, not vLLM.** vLLM did not load in smoke run 2. The vLLM comparison was made later, see "Check after the full val run" below.
3. **Precision is not the only difference.** The float32 run used transformers' reference PyTorch code for the gated delta rule. Its log warns that both gated delta functions fell back ([hf-fp32.log](../_audit/kaggle_run1/logs/val/hf-fp32.log), lines 6 and 8). The float16 run had fla-core 0.6.1 installed, and its log has that warning only for causal_conv1d (lines 1572 to 1573 and 1613 to 1614), so it most likely ran fla's kernels for the gated delta rule. The differences above therefore mix precision with kernel implementation and cannot be assigned to precision alone.

### How the evaluation handles it

- Repetition is judged against float32. If a float16 output repeats a 20-token span more than 5 times, the gate checks whether float32 repeats too. If it does, the output counts as model behaviour and is scored as wrong, instead of being rejected as a float16 fault ([src/pramaan/run_eval.py](../src/pramaan/run_eval.py), `gate_decision`). val-T1-0011 repeated in both precisions, and that evidence is recorded in the file above.
- Verdict changes like val-T2-0080 are not corrected. Reported scores are float16 scores.

### Check after the full val run (done 17 Dec 2026)

The evaluation itself ran in vLLM float16. Its E0 answers to the same 5 items (`predictions/val/E0.jsonl` of the Kaggle val run) were compared with the float32 and float16 transformers answers above:

| Item | vLLM float16 vs float32 | Label in vLLM fp16 / transformers fp32 / transformers fp16 |
|---|---|---|
| val-T1-0000 | same text | same verdict block in all three |
| val-T2-0080 | different text, same verdict block | `within_limit` / `within_limit` / `not_allowed` |
| val-T3-0130 | same text | same verdict block in all three |
| val-T5-0160 | same text | same flags in all three |
| val-T1-0011 | same text | no readable verdict; all three repeat up to the 2,048-token limit |

On these 5 items the vLLM float16 run gave the same verdict as float32 every time. The changed label came from the transformers float16 run only. 5 items still give no rate for the whole benchmark.

### Decision rule for the float32 checks still open (written 17 Dec 2026, 11:57 IST, before they were run)

Three float16 answers repeat themselves and still need the float32 check described above. Their arms carry a † (fp32 check not run) on that split:

| Arm | Split | Item |
|---|---|---|
| S0 | val_v1 | val-T1-0000 |
| S0 | test_v1 | test-T3-1300 |
| E4 | test_v1 | test-T5-1600 |

- The checks are run once, on 17 Dec 2026, with `pramaan_gpu_checks.ipynb`. The test results were already known when this rule was written.
- The outcome is applied by the existing gate rule (`gate_decision`), with no exceptions.
- **If the item repeats in float32 too**, the † is lifted for that arm on that split.
- **If it does not repeat in float32**, that arm's float16 answers on that split are reported as unscored (`gate_failed`). Their float16 numbers are then shown only in a separate "not scored" table.
- E4's results on val_v1 and val_multi_v1 are not affected by either outcome.

### Outcome of the float32 checks (17 Dec 2026)

The checks were run once, on 17 Dec 2026, with `pramaan_gpu_checks.ipynb` (SHA-256 `1d2716eb20a379cc83af3f1be9357ea68916bb6f37e6a77cba4c3a289ae30e01`). **All three items repeat in float32 too**, and the float32 text is identical to the float16 text in all three. So the † is lifted for S0 (val_v1 and test_v1) and E4 (test_v1), as the rule written at 11:57 IST says (SHA-256 of this file at that time: `852d46456d620436a19ee04d63a8df9a8109f5cda581c34def416971f42c1cef`). No number changed.

| Arm | Split | Item | Repeats in float32 | Report | SHA-256 of the report |
|---|---|---|---|---|---|
| S0 | val_v1 | val-T1-0000 | yes | [S0.repeat-check.hf-float32.json](../results/gpu_checks/fp32_check/val/S0.repeat-check.hf-float32.json) | `2ae6c97c5c8ef58ecf83dd54860ec40ffec6dda419eadff4b5955dd965fee30f` |
| S0 | test_v1 | test-T3-1300 | yes | [S0.repeat-check.hf-float32.json](../results/gpu_checks/fp32_check/test/S0.repeat-check.hf-float32.json) | `312568dfb1cca4f7dee498efcfebfaa192fc24596a55039fa375bcf8c8682acf` |
| E4 | test_v1 | test-T5-1600 | yes | [E4.repeat-check.hf-float32.json](../results/gpu_checks/fp32_check/test/E4.repeat-check.hf-float32.json) | `b444eb56009b12f057ac19c03a7288bd7dac2a287e9aa57568491d958df8a123` |

## Gold labels can miss an ingredient whose name is spelled differently

The gold answers come from our name resolver ([src/pramaan/verifier.py](../src/pramaan/verifier.py)). It does not match every spelling variant of a rule table name. A case found during the hand check of Adaption's claims ([ADAPTION_FACT_CHECK.md](ADAPTION_FACT_CHECK.md), section 5, claim S48):

- The product list in training row seedx-01758 spells the ingredient `HYDROXYISOHEXYL-3-CYCLOHEXENE CARBOXALDEHYDE`.
- The rule table lists it as `HYDROXYISOHEXYL 3-CYCLOHEXENE CARBOXALDEHYDE`, rule EU-II-1380 (Annex II, prohibited).
- The resolver does not match the two, so the gold verdict has no flag for it. Adaption's explanation called it prohibited under Annex II, which is right.

That spelling occurs in 1 row of `seed_train_v1_meta.jsonl`, 1 row of `seed_train_v3_extra_meta.jsonl`, 0 rows of `val_v1.jsonl` and 0 rows of `val_multi_v1.jsonl` (counted with grep). test_v1 was not checked, because it is not opened before the approved test run. How many other spelling variants the resolver misses has not been measured.

## The verifier does not resolve Annex II exceptions from the product context

Some Annex II entries ban a substance "with the exception of" something. The verifier does not read the product context to rule such an exception out. It answers `check_scope` (asks the user to check), also where a product is clearly outside the exception.

**The case that showed it.** A face cream with hydroquinone, run on Kaggle on 17 Dec 2026. EU-II-1339 bans hydroquinone with the exception of entry 14 in Annex III, which is artificial nail systems. E5 answered `not_allowed`, which is right for a face cream. The verifier expected `check_scope`, so the claim was removed from the certified answer, and nothing next to the certified answer said that a prohibited ingredient was left open. The display now lists such claims under "Needs a check", with the exception. The verifier, the rule table and the gold answers are unchanged.

**How often it matters in our sets** (post-hoc, [results/posthoc/scope_exceptions.md](../results/posthoc/scope_exceptions.md)). On test_v1, 99 of 6,505 gold flags are `check_scope` because of such an exception: 76 for furocoumarines (EU-II-358) and 23 for petrolatum (EU-II-904). E5 said `not_allowed` for 59 of them. Accepting those would make 3 more of its 2,000 answers exact. E3 and E4 never did. For these two entries no label can show whether the exception applies, so `check_scope` is a fair answer there. Hydroquinone is in no gold answer.

**Future fix.** Resolve exception scopes from product type and context.
