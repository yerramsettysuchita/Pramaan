# Analysis: val_multi (val_multi_v1.jsonl, 753 items, SHA-256 dad564baf50b249a…)

## Headline (95% bootstrap interval)

| Arm | exact_accuracy | flag_f1 | rule_consistency | hallucinated_rate | parse_rate |
|---|---|---|---|---|---|
| E0-3shot | 11.7% [9.4%, 14.2%] | 42.6% [40.4%, 44.8%] | 23.2% [21.3%, 25.2%] | 3.3% [2.5%, 4.1%] | 95.5% [94.0%, 96.8%] |
| E3 | 6.1% [4.5%, 7.8%] | 57.8% [55.5%, 59.9%] | 37.6% [35.1%, 40.4%] | 2.0% [1.4%, 2.6%] | 97.9% [96.8%, 98.8%] |
| E4 | 14.5% [12.1%, 17.1%] | 67.2% [65.1%, 69.2%] | 51.1% [48.5%, 53.8%] | 1.4% [0.9%, 1.9%] | 97.6% [96.4%, 98.5%] |
| E3_certified | 11.7% [9.4%, 14.1%] | 52.7% [50.2%, 55.4%] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 97.9% [96.8%, 98.8%] |
| E4_certified | 13.5% [11.2%, 16.2%] | 66.8% [64.4%, 69.2%] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 97.6% [96.4%, 98.5%] |

Certified rows: model answer filtered by the verifier (pramaan.verifier); the verifier is the gold engine, so this row shows what verification-gated output keeps, not independent accuracy.

## Paired differences

| Pair | exact_accuracy | flag_f1 | rule_consistency | hallucinated_rate | parse_rate |
|---|---|---|---|---|---|
| E3-E0-3shot | -5.6 pp [-8.0, -3.2] | +15.1 pp [+12.5, +17.8] | +14.4 pp [+12.2, +16.8] | -1.3 pp [-2.1, -0.5] | +2.4 pp [+0.7, +4.1] |
| E4-E3 | +8.4 pp [+6.0, +10.9] | +9.5 pp [+7.6, +11.4] | +13.5 pp [+11.4, +15.5] | -0.6 pp [-1.0, -0.1] | -0.3 pp [-1.6, +1.1] |
| E3_certified-E3 | +5.6 pp [+2.7, +8.5] | -5.0 pp [-7.4, -2.9] | +62.4 pp [+59.6, +64.8] | -2.0 pp [-2.6, -1.4] | +0.0 pp [+0.0, +0.0] |
| E4_certified-E4 | -0.9 pp [-4.4, +2.7] | -0.4 pp [-2.3, +1.5] | +48.9 pp [+46.1, +51.5] | -1.4 pp [-1.9, -0.9] | +0.0 pp [+0.0, +0.0] |

## Other pre-declared metrics (95% bootstrap interval)

flags_exact_accuracy: the flags match gold on (inci, verdict); label warnings and cannot_verify are ignored.

| Arm | flags_exact_accuracy | label_warning_f1 | cannot_verify_recall | explanation_pass_rate |
|---|---|---|---|---|
| E0-3shot | 17.1% [14.3%, 19.9%] | 69.6% [66.4%, 72.5%] | 11.8% [9.5%, 14.3%] | 29.6% [26.3%, 33.2%] |
| E3 | 18.1% [15.3%, 20.7%] | 82.1% [79.7%, 84.3%] | 43.5% [39.9%, 47.1%] | 37.4% [34.2%, 41.1%] |
| E4 | 27.2% [24.0%, 30.7%] | 88.1% [86.2%, 89.9%] | 36.1% [32.6%, 39.9%] | 38.5% [35.1%, 42.1%] |
| E3_certified | 22.2% [19.1%, 25.4%] | 90.0% [87.8%, 91.8%] | 43.5% [39.9%, 47.1%] | – |
| E4_certified | 30.3% [27.0%, 33.7%] | 92.8% [91.0%, 94.4%] | 36.1% [32.6%, 39.9%] | – |

## Secondary metric (not pre-declared; exact_accuracy stays primary)

cited_exact = exact AND every predicted flag's rule_id is one of the rule IDs of the item's gold flags (exact_accuracy matches flags on (inci, verdict) only).

| Arm | exact_accuracy | cited_exact |
|---|---|---|
| E0-3shot | 11.7% [9.4%, 14.2%] | 1.6% [0.7%, 2.5%] |
| E3 | 6.1% [4.5%, 7.8%] | 0.7% [0.1%, 1.3%] |
| E4 | 14.5% [12.1%, 17.1%] | 2.5% [1.5%, 3.9%] |
| E3_certified | 11.7% [9.4%, 14.1%] | 11.7% [9.4%, 14.1%] |
| E4_certified | 13.5% [11.2%, 16.2%] | 13.5% [11.2%, 16.2%] |

| Pair | cited_exact |
|---|---|
| E3-E0-3shot | -0.9 pp [-2.1, +0.1] |
| E4-E3 | +1.9 pp [+0.8, +3.1] |
| E3_certified-E3 | +11.0 pp [+8.9, +13.3] |
| E4_certified-E4 | +11.0 pp [+8.9, +13.3] |

## By task (exact accuracy / flag F1, n)

| Arm | T1 | T2 | T3 | T5 |
|---|---|---|---|---|
| E0-3shot | 3.2% / 46.8% (n=309) | 44.1% / 53.3% (n=177) | 0.0% / 32.1% (n=111) | 0.0% / 40.4% (n=156) |
| E3 | 1.9% / 61.2% (n=309) | 22.6% / 23.4% (n=177) | 0.0% / 63.2% (n=111) | 0.0% / 57.4% (n=156) |
| E4 | 10.0% / 70.3% (n=309) | 42.4% / 44.4% (n=177) | 2.7% / 69.9% (n=111) | 0.0% / 66.2% (n=156) |
| E3_certified | 23.0% / 56.3% (n=309) | 0.0% / 0.0% (n=177) | 8.1% / 55.9% (n=111) | 5.1% / 55.9% (n=156) |
| E4_certified | 26.2% / 70.3% (n=309) | 2.8% / 8.3% (n=177) | 9.0% / 68.6% (n=111) | 3.8% / 72.2% (n=156) |

## By rules (exact accuracy / flag F1, n)

| Arm | seen |
|---|---|
| E0-3shot | 11.7% / 42.6% (n=753) |
| E3 | 6.1% / 57.8% (n=753) |
| E4 | 14.5% / 67.2% (n=753) |
| E3_certified | 11.7% / 52.7% (n=753) |
| E4_certified | 13.5% / 66.8% (n=753) |

## By script (exact accuracy / flag F1, n)

| Arm | en+fr | hi+te |
|---|---|---|
| E0-3shot | 11.9% / 44.3% (n=370) | 11.5% / 41.0% (n=383) |
| E3 | 8.4% / 59.3% (n=370) | 3.9% / 56.2% (n=383) |
| E4 | 15.4% / 68.1% (n=370) | 13.6% / 66.3% (n=383) |
| E3_certified | 11.9% / 55.7% (n=370) | 11.5% / 49.7% (n=383) |
| E4_certified | 14.1% / 68.6% (n=370) | 13.1% / 65.1% (n=383) |

## By lang (exact accuracy / flag F1, n)

| Arm | en | fr | hi | te |
|---|---|---|---|---|
| E0-3shot | 11.5% / 44.6% (n=200) | 12.4% / 44.0% (n=170) | 10.9% / 41.3% (n=193) | 12.1% / 40.7% (n=190) |
| E3 | 11.5% / 58.6% (n=200) | 4.7% / 60.2% (n=170) | 6.2% / 57.0% (n=193) | 1.6% / 55.4% (n=190) |
| E4 | 15.5% / 67.3% (n=200) | 15.3% / 69.0% (n=170) | 14.5% / 66.7% (n=193) | 12.6% / 66.0% (n=190) |
| E3_certified | 13.5% / 55.9% (n=200) | 10.0% / 55.5% (n=170) | 13.0% / 54.0% (n=193) | 10.0% / 45.1% (n=190) |
| E4_certified | 14.5% / 67.5% (n=200) | 13.5% / 69.7% (n=170) | 14.5% / 64.8% (n=193) | 11.6% / 65.5% (n=190) |

## Cross-lingual consistency (same verdict as English / matches gold)

### en, fr

| Arm | en agree / gold | fr agree / gold | tokenizer drift texts |
|---|---|---|---|
| E0-3shot | – / 11.5% | 42.9% / 12.4% | 383 |
| E3 | – / 11.5% | 16.5% / 4.7% | 383 |
| E4 | – / 15.5% | 38.8% / 15.3% | 383 |

### hi, te (scripts with combining marks; tokenizer drift counted separately)

| Arm | hi agree / gold | te agree / gold | tokenizer drift texts |
|---|---|---|---|
| E0-3shot | 42.0% / 10.9% | 37.9% / 12.1% | 383 |
| E3 | 14.0% / 6.2% | 7.9% / 1.6% | 383 |
| E4 | 33.7% / 14.5% | 25.3% / 12.6% | 383 |

Tokenizer policy of the run: per-arm-v1 (drift texts: the training tokenizer and vLLM's default text tokenization differ; the run encoded with the training tokenizer).
