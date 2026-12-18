# Pramaan: Proof-Backed Cosmetic Ingredient AI

Adaptive Intelligence Challenge (HackCulture) submission.

## The problem

Is this cosmetic's ingredient list allowed in the EU? The EU Cosmetics Regulation answers precisely: 2,385 annex
entries with product-type scopes, concentration limits and label duties. A model that answers fluently but cites a
rule that does not apply, or an ingredient that is not in the list, is worse than no answer, so we measure exactly
that (rule-ID consistency, hallucinated ingredients) next to answer accuracy.

## What we built

1. **A rule verifier from the legal text.** Annexes II to VI of Regulation (EC) No 1223/2009 parsed into 2,385 rules,
   plus the EU ingredient glossary of 30,418 names. Given an ingredient list and product type it computes the
   flags, rule IDs, verdicts, label declarations and unverifiable names, and it can certify any answer claim by claim.
2. **Rule-verified data adaptation.** 2,000 training rows built on real Open Beauty Facts ingredient lists were enhanced by
   Adaption, then every row was checked by the verifier: 79 kept, 1,921 repaired. French, Hindi and Telugu rows were
   added and certified the same way. E4's French, Hindi and Telugu questions come from an Adaption translate job: 2,804 of 2,804 are identical to Adaption's
   output. Certification kept 73 of Adaption's answers and repaired the other 2,731
   (`docs/ADAPTION_RUNS.md`).
3. **Small adapters.** LoRA adapters for Qwen3.5-4B trained by Adaption AutoScientist: E3 (certified English), E4
   (+ French, Hindi, Telugu) and E5 (certified rows with the rule rows in the prompt), compared against seed rows
   (S0), uncertified Adaption rows (E2) and three prompting baselines (E0, E0-3shot, E1). All five of our AutoScientist runs
   deliberately used one iteration with one fixed recipe (learning rate 1e-4, 2 epochs, LoRA rank 16 / alpha 32, Adaption's
   `all-linear` setting), so differences between the trained arms come from their data and not from tuning
   (`docs/ADAPTION_RUNS.md`). E4 has more rows (4,804 against 2,000), so it also trained for more steps.
4. **Certified Pramaan.** The adapter answers; the verifier removes every claim it cannot confirm.

## Results (test_v1: 2,000 held-back items, scored once)

| | Exact answer [95% CI] | Flag F1 | Hallucinated ingredients |
|---|---|---|---|
| Base model, zero-shot (E0) | 3.2% [2.5%, 4.0%] | 4.3% | 4.7% |
| Base model + 3 examples (E0-3shot) | 11.2% [9.8%, 12.8%] | 40.3% | 2.7% |
| Seed rows, no Adaption (S0) | 14.5% [13.0%, 16.2%] | 57.3% | 1.5% |
| Uncertified Adaption rows (E2) | 0.5% [0.2%, 0.9%] | 11.3% | 7.9% |
| Certified rows (E3) | 10.4% [9.1%, 11.9%] | 55.2% | 1.5% |
| Certified + multilingual (E4) | 15.5% [13.9%, 17.2%] | 63.3% | 1.4% |
| Certified + oracle rule rows (E5) | 24.8% [22.9%, 26.8%] | 76.8% | 0.6% |

The float32 repetition check passed for S0 and E4 (17 Dec 2026): the checked answers repeat themselves in float32 too, word for
word, so this is the models' own behaviour and not a float16 fault. Answers like that count as wrong (`docs/LIMITATIONS.md`).

- **Best model: E5**, trained and asked with the rule rows in the prompt. Against the untrained model with the same
  rule rows (E5 − E1): +13.5 pp [+11.9, +15.1] exact answer.
- Certified vs uncertified Adaption rows (E3 − E2): +9.8 pp [+8.5, +11.4]
  exact answer (paired bootstrap).
- What did not work: E3 does not beat the plain seed rows (E3 − S0: -4.1 pp
  [-5.5, -2.7]) or three worked examples in the prompt (E3 − E0-3shot:
  -0.9 pp [-2.6, +0.8]) on exact answers. Adding the French, Hindi and
  Telugu rows does not clearly beat the seed rows either (E4 − S0, post-hoc: +1.0 pp [-0.4, +2.3] exact answer), although
  it finds more of the right flags (flag F1 +6.0 pp [+4.7, +7.2]).
- Explanations are weak. We read 15 of them by hand (post-hoc): all 10 sampled failures of our automatic check were real
  errors, and a pass only means that no checkable error was found (the 5 sampled passes were wrong too).
- Exact answers ignore rule IDs. Counting only those that also cite the right rule (a secondary metric added after
  validation): E3 0.9%, E5 24.6%. Without rule rows in the prompt, the adapters rarely cite the right rule.
- On the 714 items that use rules held out of all training data, E3 answers 7.1% exactly.
- Certified Pramaan (model + verifier): exact answers go from 24.8% to 42.2% for E5 but from
  10.4% to 5.3% for E3, whose correct flags often cite a wrong rule and are removed. The verifier is the engine that computed the gold answers, so this shows what
  verification-gated output keeps, not independent accuracy.

**Other languages** (validation items in English, French, Hindi and Telugu, 753 in all). Exact answers:

| Arm | English | French | Hindi | Telugu |
|---|---|---|---|---|
| E0-3shot (untrained, 3 examples) | 11.5% | 12.4% | 10.9% | 12.1% |
| E3 (certified English rows) | 11.5% | 4.7% | 6.2% | 1.6% |
| E4 (+ certified fr / hi / te rows) | 15.5% | 15.3% | 14.5% | 12.6% |

E4 has the highest exact accuracy of the three in every language, and E3, trained in English only, drops in the other three. E4's lead
over E0-3shot is not a clear gain: +2.8 pp [-0.4, +6.0] over all 753 items (post-hoc). On consistency E4 is behind: it gives the
same verdict as its own English answer on 38.8% / 33.7% / 25.3% of the French / Hindi / Telugu items,
**below E0-3shot** (42.9% / 42.0% / 37.9%) and above E3 (16.5% / 14.0% / 7.9%).

E1 and E5 put rule rows into the prompt (oracle retrieval). Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only), and correctness on such labels is still unmeasured. Adaption AutoScientist's own best win rates were S0 0.5377, E2 0.6711, E3 0.2549, E4 0.2831
and E5 0.0284. AutoScientist's win rate is the share of head-to-head comparisons the adapted model wins against the base model on evaluations derived from the training dataset (Adaption docs, ["Interpreting results"](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/)); the judge is not documented. They are not our metrics, and they run opposite to our accuracy (`docs/ADAPTION_FINDINGS.md`).

## Known limitation of the verifier

**Annex II exceptions.** The verifier does not read the product context to rule out an Annex II exception. It answers
`check_scope` (asks the user to check) where a product is clearly outside the exception, for example hydroquinone in a
face cream: the ban excepts only artificial nail systems. Gold answers inherit this, so a model that says `not_allowed` is scored as
wrong. Post-hoc count on test_v1: 99 of 6,505 gold flags are such cases; E5 said `not_allowed` for 59 of them, and accepting those
would make 3 more of its 2,000 answers exact (E3 and E4: none). Future fix: resolve exception scopes from product type and context.

## A finding worth sharing

The training stack saved the adapters' tokenizer with transformers 5.13.0, whose pre-tokenizer splits words with
`\p{L}+`. transformers 5.18 and later load Qwen3.5 with `[\p{L}\p{M}]+`. Every Hindi and Telugu prompt in our
validation set is tokenized differently by the two (383 prompts per adapter), and no English or French one. Served
with today's default tokenizer, an adapter would see Indic input tokenized unlike its training data, silently. Our
evaluation encodes each adapter with its own training tokenizer and checks the token IDs vLLM actually used.

## Evidence

The results above are filled by `scripts/fill_results.py` from the Kaggle results files (SHA-256 of
results_test.json: `5f71a433b4196231b30b1cff5731a9a272c0957c89f672cd212a84439eee2ef4`). Numbers marked post-hoc come from `results/posthoc/`, the win rates from
Adaption's training records. The model card and dataset card have every arm, interval and split,
and `docs/LIMITATIONS.md` lists what was measured to go wrong (float16 on T4, gold spelling gaps).

Licences: code Apache 2.0; data ODbL-1.0, derived from Open Beauty Facts (© Open Beauty Facts contributors); adapters Apache 2.0 on top of
Qwen3.5-4B (`NOTICE`).

Scope: cosmetic regulatory information (EU Annexes II to VI) only. Not medical, legal or safety advice.

## Post-hoc, added after submission (v1.2, 18 Dec 2026)

The form was submitted on 17 Dec 2026. The text above is the version that this repository held on that day, and only this section was added later.

We added a curated list of 595 everyday and other-language names to public retrieval. On 300 hard-label products that were drawn after the list was first written, it raises the share of recognised ingredient names from 41.8% [37.3, 45.9] to 45.3% [40.4, 49.6]. This is coverage only. No evaluated arm used the list, no result above changed, and no chemist or translator has reviewed it. Correctness on such labels is still unmeasured.

We also ran an untrained Qwen3.5-9B, with the same rule rows and the same prompt as E1, on the 200 validation items only. Under the strict protocol it scored 7.5% [4.0, 11.5] exact answers. Across the three reading rules (strict, lenient and content), E5 gave 16.5 to 23.0 points more exact answers than this bigger model. Much of the gap between the bigger model and E1 is output format, as the parse audit in `results/baseline_large/analysis.md` shows. test_v1 was not used.
