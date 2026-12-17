POST-HOC, not pre-declared; exact_accuracy on the full set stays primary

# Extra paired differences

## test_v1 (2,000 items)

Difference in percentage points [95% interval].

| Pair | exact_accuracy | flag_f1 | flags_exact_accuracy |
|---|---|---|---|
| E4 minus S0 † | +1.0 pp [-0.4, +2.3] | +6.0 pp [+4.7, +7.2] | +1.9 pp [+0.4, +3.6] |
| E4 minus E0-3shot † | +4.2 pp [+2.4, +5.9] | +22.9 pp [+21.5, +24.4] | +8.8 pp [+6.7, +10.8] |
| E5 minus E0-3shot | +13.6 pp [+11.9, +15.2] | +36.5 pp [+34.9, +37.8] | +32.1 pp [+29.8, +34.4] |

## val_multi_v1 (753 items)

Difference in percentage points [95% interval].

| Pair | exact_accuracy | flag_f1 | flags_exact_accuracy |
|---|---|---|---|
| E4 minus E0-3shot | +2.8 pp [-0.4, +6.0] | +24.6 pp [+22.2, +27.0] | +10.1 pp [+6.1, +14.2] |

Item bootstrap: 1,000 resamples, seed 2026, the function of scripts/analyse_results.py. The E5 pair compares a prompt that holds the oracle rule rows with one that does not.

† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong.
