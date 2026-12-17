POST-HOC, not pre-declared; exact_accuracy on the full set stays primary

# Items whose gold answer has no split / OCR artifact name (test_v1)

**1,361 of 2,000 items** are clean; 639 are removed because a gold cannot_verify name is an artifact by the rule in `scripts/audit_cannot_verify.py` (a mid-name period, known names run together, or a misspelling close to a known name).

| items | T1 | T2 | T3 | T5 |
|---|---|---|---|---|
| all | 800 | 500 | 300 | 400 |
| clean | 485 | 500 | 174 | 202 |

The subset is not a random sample: clean items have 13.4 ingredients on average, removed items 22.9. Compare arms within a column; do not compare the clean column with the full-set column as progress.

| Arm | exact_accuracy, clean [95%] | flag_f1, clean [95%] | exact_accuracy, full set (primary) | flag_f1, full set |
|---|---|---|---|---|
| E0 | 4.8% [3.7%, 6.0%] | 5.0% [4.2%, 5.8%] | 3.2% | 4.3% |
| E0-3shot | 16.5% [14.6%, 18.5%] | 41.0% [39.3%, 42.8%] | 11.2% | 40.3% |
| E1 | 16.7% [14.7%, 18.7%] | 24.7% [23.3%, 26.1%] | 11.3% | 22.3% |
| E3 | 15.2% [13.3%, 17.3%] | 55.5% [53.7%, 57.2%] | 10.4% | 55.2% |
| E2 | 0.8% [0.4%, 1.3%] | 11.5% [9.2%, 13.7%] | 0.5% | 11.3% |
| E5 | 35.3% [32.8%, 38.1%] | 77.1% [75.4%, 78.7%] | 24.8% | 76.8% |
| S0 † | 21.1% [19.0%, 23.3%] | 58.3% [56.3%, 60.0%] | 14.5% | 57.3% |
| E4 † | 22.6% [20.4%, 24.9%] | 64.7% [63.0%, 66.3%] | 15.5% | 63.3% |
| E3_certified | 7.3% [6.0%, 8.7%] | 47.1% [45.1%, 49.1%] | 5.3% | 49.4% |
| E4_certified † | 10.9% [9.2%, 12.7%] | 59.2% [57.3%, 61.1%] | 8.3% | 61.2% |
| E5_certified | 56.8% [54.2%, 59.4%] | 90.9% [90.0%, 91.7%] | 42.2% | 91.2% |

The rule also calls 4 of the deliberately invented T5 names artifacts (they resemble a known name); their items are removed too, as the rule was applied unchanged.

Certified rows: model answer filtered by the verifier (pramaan.verifier); the verifier is the gold engine, so this row shows what verification-gated output keeps, not independent accuracy.

† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong.
