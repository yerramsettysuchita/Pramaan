# Coverage on harder real labels, with the curated synonym list

Post-hoc, added in v1.2 (18 Dec 2026), coverage only. It counts recognised names. It does not say whether any verdict is correct.

The list is `data/curation/synonyms_public_v1.json`. Only `pramaan.retrieve_public` reads it. The name resolver behind the gold answers is unchanged, so the numbers in `coverage_hard_labels.md` still hold for it. No chemist or translator has reviewed the list.

The list was written while looking at the unresolved names of the first sample. The fairer number is the second sample, 300 products that were drawn after the list was finished. A later review took ambiguous names out of the list. Nothing was added, and both samples were measured again.

| Sample | Ingredient names | Recognised before | Recognised after | Gain in points | `cannot_verify` before | `cannot_verify` after |
|---|---|---|---|---|---|---|
| The 300 products of the first measurement | 4,385 | 42.6% [39.6, 45.5] | 52.2% [49.6, 54.7] | +9.6 [7.6, 11.5] | 57.4% [54.5, 60.4] | 47.8% [45.3, 50.4] |
| 300 other products | 4,850 | 41.8% [37.3, 45.9] | 45.3% [40.4, 49.6] | +3.5 [2.6, 4.6] | 58.2% [54.1, 62.7] | 54.7% [50.4, 59.6] |

Names with at least one EU rule go from 12.0% [10.8, 13.5] to 12.6% [11.3, 14.1] on the second sample. The intervals resample products (1,000 resamples).

Written by `scripts/coverage_synonyms.py`. Product data © Open Beauty Facts contributors, ODbL 1.0.
