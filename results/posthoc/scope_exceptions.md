POST-HOC, not pre-declared; exact_accuracy on the full set stays primary

# Annex II exceptions the verifier cannot rule out

The verifier does not read the product description to decide whether an Annex II exception applies. It answers check_scope for such an entry in every product, so gold does too, also where a product is clearly outside the exception (hydroquinone in a face cream; the exception is for artificial nail systems). An answer of not_allowed is then scored as wrong.

## val_v1 (200 items)

8 of 608 gold flags (205 of them check_scope) are check_scope because of an Annex II exception clause, in 8 items. Another 0 are check_scope because of an Annex II condition that is not an exception ("if they contain ...", "when used as a fragrance"); they are not counted below.

| | E3 | E4 | E5 |
|---|---|---|---|
| flags that say not_allowed where gold says check_scope (same ingredient and rule) | 0 | 0 | 2 |
| items with such a flag | 0 | 0 | 2 |
| exact answers | 23 | 30 | 61 |
| exact misses that become exact if those flags alone are accepted | 0 | 0 | 0 |
| not_allowed for the same ingredient under any rule ID | 0 | 0 | 2 |
| exact misses that become exact if these are accepted | 0 | 0 | 0 |
| exact_accuracy (primary) | 11.5% | 15.0% | 30.5% |
| exact_accuracy if accepted | 11.5% | 15.0% | 30.5% |

Most common rule IDs (10 at most):

| Rule | gold flags | E3: not_allowed | E4: not_allowed | E5: not_allowed |
|---|---|---|---|---|
| EU-II-358 | 5 | 0 | 0 | 2 |
| EU-II-904 | 3 | 0 | 0 | 0 |

## test_v1 (2,000 items)

99 of 6,505 gold flags (2,100 of them check_scope) are check_scope because of an Annex II exception clause, in 92 items. Another 4 are check_scope because of an Annex II condition that is not an exception ("if they contain ...", "when used as a fragrance"); they are not counted below.

| | E3 | E4 † | E5 |
|---|---|---|---|
| flags that say not_allowed where gold says check_scope (same ingredient and rule) | 0 | 0 | 59 |
| items with such a flag | 0 | 0 | 54 |
| exact answers | 208 | 310 | 496 |
| exact misses that become exact if those flags alone are accepted | 0 | 0 | 3 |
| not_allowed for the same ingredient under any rule ID | 0 | 0 | 59 |
| exact misses that become exact if these are accepted | 0 | 0 | 3 |
| exact_accuracy (primary) | 10.4% | 15.5% | 24.8% |
| exact_accuracy if accepted | 10.4% | 15.5% | 24.9% |

Most common rule IDs (10 at most):

| Rule | gold flags | E3: not_allowed | E4 †: not_allowed | E5: not_allowed |
|---|---|---|---|---|
| EU-II-358 | 76 | 0 | 0 | 54 |
| EU-II-904 | 23 | 0 | 0 | 5 |

## The exception texts

| Rule | Annex II entry |
|---|---|
| EU-II-358 | Furocoumarines (e.g. trioxysalen (INN), 8-methoxypsoralen, 5-methoxypsoralen) except for normal content in natural essences used. In sun protection and in bronzing products, furocoumarines shall be below 1 mg/kg |
| EU-II-904 | Petrolatum, except if the full refining history is known and it can be shown that the substance from which it is produced is not a carcinogen |

How to read this: exact_accuracy ignores rule IDs, so the any-rule rows are the full cost; E3 and E4 rarely cite the right rule. Whether a product really is outside an exception was not judged here, and for both entries above no label can show it (the content of natural essences; the refining history). The "if accepted" figures are therefore an upper bound on what resolving the exceptions could give, not a corrected score. Hydroquinone (EU-II-1339) is in no gold answer of either set. Scoring is unchanged.

† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong.
