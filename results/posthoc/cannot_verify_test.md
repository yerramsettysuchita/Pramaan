POST-HOC, not pre-declared; exact_accuracy on the full set stays primary

# cannot_verify on test_v1 (2,000 items)

Classes and rules: docstring of `scripts/audit_cannot_verify.py`, the same as in the validation audit. A false positive is a name the answer lists under cannot_verify that gold does not. Counts are names.

| false positives | E3 | E4 † | E5 |
|---|---|---|---|
| resolver knows: no rule | 2381 | 2034 | 2675 |
| resolver knows: has rule | 536 | 483 | 14 |
| gold split/OCR artifact | 43 | 43 | 60 |
| other: not an input name | 36 | 28 | 17 |
| other | 0 | 0 | 0 |
| **all** | 2996 | 2588 | 2766 |
| items with at least one | 903 | 908 | 879 |

## If cannot_verify alone were ignored

An exact miss flips when its flags and its label warnings are all right and only cannot_verify is wrong.

| | E3 | E4 † | E5 |
|---|---|---|---|
| exact answers | 208 | 310 | 496 |
| exact misses | 1,792 | 1,690 | 1,504 |
| misses that flip to correct | 58 | 116 | 316 |
| of these, only extra names (no missed name) | 27 | 65 | 136 |
| exact_accuracy (primary) | 10.4% | 15.5% | 24.8% |
| exact_accuracy with cannot_verify ignored | 13.3% | 21.3% | 40.6% |

## Examples

- **E3, resolver knows: no rule**: `test-T1-0004` HYDROGENATED STARCH HYDROLYSATE; `test-T1-0005` ETHYLHEXYLGLYCERIN; `test-T1-0005` GLYCERYL OLEATE
- **E3, resolver knows: has rule**: `test-T1-0004` CI 74160; `test-T1-0005` CARAMEL; `test-T1-0005` HEXAMETHYLINDANOPYRAN
- **E3, gold split/OCR artifact**: `test-T1-0015` C10-18, TRIGLYCERIDES; `test-T1-0052` FRUCTOSE; `test-T1-0112` CI 74260
- **E3, other: not an input name**: `test-T1-0066` M-AMINOPHENOL; `test-T1-0079` 737201 6; `test-T1-0160` ALOEBARBADENSIS LEAF JUICE
- **E4 †, resolver knows: no rule**: `test-T1-0001` POLYGLYCERYL-2 DIPOLYHYDROXYSTEARATE; `test-T1-0001` TRIMETHOXYCAPRYLYLSILANE; `test-T1-0003` CI 77891
- **E4 †, resolver knows: has rule**: `test-T1-0001` PEG-25 PABA; `test-T1-0003` CI 74260; `test-T1-0008` ZINC CITRATE
- **E4 †, gold split/OCR artifact**: `test-T1-0003` SODIUM LAURYL, SULFATE; `test-T1-0015` C10-18, TRIGLYCERIDES; `test-T1-0052` NON PARFUMÉE
- **E4 †, other: not an input name**: `test-T1-0012` ROS A CANINA FRUIT OIL; `test-T1-0151` 1165942 E; `test-T1-0199` ROSARUM OFFICINALIS LEAF EXTRACT
- **E5, resolver knows: no rule**: `test-T1-0000` POLOXAMINE 1307; `test-T1-0000` PPG-3 MYRISTYL ETHER; `test-T1-0004` HYDROGENATED STARCH HYDROLYSATE
- **E5, resolver knows: has rule**: `test-T1-0232` CI 19140; `test-T1-0232` CI 42090; `test-T1-0241` BUTYL METHOXYDIBENZOYLMETHANE
- **E5, gold split/OCR artifact**: `test-T1-0003` SODIUM LAURYL, SULFATE; `test-T1-0015` C10-18, TRIGLYCERIDES; `test-T1-0031` BETA-CARYOPHYLLENE
- **E5, other: not an input name**: `test-T1-0033` CALEDULA OFFICINALIS FLOWER; `test-T1-0066` M-AMINOPHENOL; `test-T1-0460` LURAMIDE MEA

† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong.
