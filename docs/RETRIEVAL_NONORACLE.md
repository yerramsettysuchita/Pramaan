# How much of the rule context would a simple, non-oracle retriever find?

Post-hoc check, added after the validation and test runs. CPU only. **No model was run with these rows**, so it says which rows would reach the prompt, not how accurate E5 would be with them.

E1 and E5 get rule rows in the prompt. Rule rows come from our deterministic name resolver, the same one that computed the gold answers, so retrieval recall on this benchmark is perfect by construction. It runs on any ingredient list, but its recall on real-world labels is not yet measured. Simple name matching, without that resolver, recovers 97.2% (val) and 96.6% (test) of the rule rows the gold answers need. The benchmark kept only lists the resolver could read at 70% or more. On 300 products that this rule left out, the resolver recognised 42.6% [39.6, 45.5] of the ingredient names (post-hoc, coverage only), and correctness on such labels is still unmeasured.

Here the resolver is replaced by the simplest alternative (`src/pramaan/retrieve_public.py`): split the list at commas, upper-case, and match each name exactly against the names printed in the public rule table. No glossary, synonyms, bracket or slash variants, and no combination or nano filters.

## Recall

| Set | Items | Rows of the gold answer found | Items with every such row | All gold context rows found |
|---|---|---|---|---|
| **val_v1** | 200 | 97.2% (808/831) | 94.0% (172/183) | 95.5% (875/916) |
| val_v1, T1 | 80 | 96.7% (354/366) | 94.1% (64/68) | 95.5% (386/404) |
| val_v1, T2 | 50 | 100.0% (52/52) | 100.0% (50/50) | 100.0% (54/54) |
| val_v1, T3 | 30 | 97.7% (217/222) | 90.0% (27/30) | 95.2% (238/250) |
| val_v1, T5 | 40 | 96.9% (185/191) | 88.6% (31/35) | 94.7% (197/208) |
| **test_v1** | 2,000 | 96.6% (9,982/10,333) | 89.9% (1,757/1,954) | 94.5% (11,187/11,843) |
| test_v1, T1 | 800 | 96.7% (4,904/5,073) | 87.5% (674/770) | 94.4% (5,459/5,782) |
| test_v1, T2 | 500 | 100.0% (571/571) | 100.0% (500/500) | 100.0% (584/584) |
| test_v1, T3 | 300 | 96.7% (2,073/2,143) | 86.4% (255/295) | 94.9% (2,409/2,539) |
| test_v1, T5 | 400 | 95.6% (2,434/2,546) | 84.3% (328/389) | 93.1% (2,735/2,938) |
| test_v1, items with a held-out rule | 714 | 95.8% (4,608/4,809) | 84.4% (591/700) | 93.2% (5,293/5,680) |

"Items with every such row" counts only items whose gold answer has at least one rule row.

## Why rows of the gold answer are missed

| Set | Reason | Rows |
|---|---|---|
| val_v1 | name is not in the rule table as written (bracket, slash, synonym or glossary name) | 23 |
| test_v1 | name is not in the rule table as written (bracket, slash, synonym or glossary name) | 351 |

Typical misses: `TITANIUM DIOXIDE (CI 77891)`, `CI 19140 / YELLOW 5`, `MENTHA PIPERITA (PEPPERMINT) OIL` (two names written as one, or a spelling the table does not print).

Extra rows the simple match brings in that the gold resolver does not (for example combination entries or nano-only entries):

| Set | Rows retrieved | Not among the gold context rows |
|---|---|---|
| val_v1 | 979 | 104 |
| test_v1 | 11,891 | 704 |

## Limits

- The gold rows themselves come from our resolver. A name neither method knows is not counted as a miss, so this is recall against our gold, not against the true set of rules for a real product.
- The two methods are not independent. The gold resolver's name index is built from the same `inci_names` column of the rule table that this retriever matches against. A high recall here mostly says that the resolver's extra matching steps matter for few rows, not that either method is right about a name.
- The benchmark's product pool kept only ingredient lists of which our resolver could resolve at least 70 % of the names (`scripts/build_bench.py`). Harder labels were left out before any of this was measured, so recall on real-world labels is likely lower and is still not measured. How many names the resolver recognises on such labels is in `results/posthoc/coverage_hard_labels.md`.

Reproduce: `python scripts/retrieval_recall.py`. Numbers: `docs/retrieval_nonoracle.json`.
