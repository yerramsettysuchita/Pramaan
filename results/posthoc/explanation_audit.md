POST-HOC, not pre-declared; exact_accuracy on the full set stays primary

# Explanation checker audit (test_v1)

**Conclusion.** Genuinely wrong explanations, not a checker artifact: all 10 sampled E3 texts state a false legal fact, in each case at least the annex entry. The rate is not comparable between arms, though: the check only tests claims it can attribute (entry numbers, percentages next to a name, plain conclusions), so a vague text passes. All 5 sampled E0 passes are also wrong. Read a pass as "no checkable error found", not as "correct".

**Why E3 fails.** E3 passes on 1 of 500 T2 items. 389 of its 500 T2 answers cite EU-III-155, a rule for 4-tert-butyldihydrocinnamaldehyde that is gold for 2 T2 flags. The adapter learned the sentence pattern and fills the citation with a habitual entry number.

| Arm | T2 checked | T2 pass | failure types (items) | T2 answers citing EU-III-155 |
|---|---|---|---|---|
| E0 | 500 | 223 | conclusion 173, annex_entry 118, percentage 62, length 2 | 0 |
| E0-3shot | 499 | 25 | annex_entry 450, percentage 290, conclusion 156, length 7 | 0 |
| E1 | 485 | 439 | conclusion 32, percentage 18, length 3 | 2 |
| E3 | 500 | 1 | annex_entry 496, percentage 317, conclusion 67 | 389 |
| E2 | 133 | 17 | annex_entry 75, length 63, conclusion 26, percentage 20 | 0 |
| E5 | 500 | 473 | percentage 15, conclusion 13 | 2 |
| S0 † | 500 | 1 | annex_entry 498, percentage 319, conclusion 114 | 426 |
| E4 † | 500 | 6 | annex_entry 472, percentage 318, conclusion 35 | 263 |

† fp32 check not run: scored from the float16 answers; degenerate answers count as wrong.

## E3, T2, explanation_pass false (10 of 499)

### test-T2-0852

- Text: CHLOROXYLENOL is a restricted substance (Annex III/155) up to 0.5 % in leave-on products; this product's level exceeds it.
- Gold: CHLOROXYLENOL EU-V-26 over_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: CHLOROXYLENOL -> EU-V-26
- Reading: Wrong. The ingredient is in Annex V/26, not III/155. The 0.5 % limit and 'exceeds' are right.

### test-T2-0860

- Text: LITHIUM HYDROXIDE is a restricted substance (Annex III/15) up to 1.5 % in hair straighteners; this product's level exceeds it.
- Gold: LITHIUM HYDROXIDE EU-III-15b within_limit
- Failing condition: `annex_entry`: claim "Annex III/15", truth: LITHIUM HYDROXIDE -> EU-III-15b; `percentage`: claim "1.5 %", truth: LITHIUM HYDROXIDE (EU-III-15b): rule values 4.5; `conclusion`: claim "over", truth: LITHIUM HYDROXIDE: gold verdict within_limit
- Reading: Wrong. 1.5 % is not a limit of this rule (2 % general, 4.5 % professional use), and 2.25 % is within the professional limit. The entry is III/15b, the answer says III/15.

### test-T2-0914

- Text: FURFURAL is a restricted substance (Annex III/155) up to 0.001 % in leave-on products; this product's level is within it.
- Gold: FURFURAL EU-III-312 within_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: FURFURAL -> EU-III-312
- Reading: Wrong. The rule is III/312, not III/155. The 0.001 % limit and 'within' are right.

### test-T2-0963

- Text: CALCIUM SALICYLATE is a restricted substance (Annex III/155) up to 1.5 % in leave-on products; this product's level is within it.
- Gold: CALCIUM SALICYLATE EU-III-98 check_scope; CALCIUM SALICYLATE EU-V-3 over_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: CALCIUM SALICYLATE -> EU-III-98, EU-V-3; `percentage`: claim "1.5 %", truth: CALCIUM SALICYLATE (EU-III-98, EU-V-3): rule values 0.5, 2, 3
- Reading: Wrong. The rules are III/98 and V/3, not III/155, and 1.5 % is not a limit of either.

### test-T2-1057

- Text: DIMETHYL OXAZOLIDINE is a restricted substance (Annex III/155) up to 0.1 % in leave-on products; the concentration is within it, but the product scope must be checked.
- Gold: DIMETHYL OXAZOLIDINE EU-V-45 within_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: DIMETHYL OXAZOLIDINE -> EU-V-45
- Reading: Wrong. The rule is V/45, not III/155. The 0.1 % limit is right, the 'scope must be checked' is not.

### test-T2-1062

- Text: METHYLENE BIS-BENZOTRIAZOLYL TETRAMETHYLBUTYLPHENOL is a restricted substance (Annex III/155) up to 5 % in leave-on products; this product's level is within it.
- Gold: METHYLENE BIS-BENZOTRIAZOLYL TETRAMETHYLBUTYLPHENOL EU-VI-23 within_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: METHYLENE BIS-BENZOTRIAZOLYL TETRAMETHYLBUTYLPHENOL -> EU-VI-23
- Reading: Wrong. The rule is VI/23, not III/155, and the limit is 10 %, not 5 %. The check misses the second error: 5 % is the concentration in the question, which it accepts.

### test-T2-1131

- Text: 1-NAPHTHOL is a restricted substance (Annex III/155) up to 2 % in hair dye substance in oxidative hair dye products; this product's level exceeds it.
- Gold: 1-NAPHTHOL EU-III-16 over_limit; 1-NAPHTHOL EU-III-16#2 over_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: 1-NAPHTHOL -> EU-III-16, EU-III-16#2
- Reading: Wrong. The rules are III/16 and III/16#2, not III/155. The 2 % limit is that of III/16#2; the stricter 1 % is not mentioned.

### test-T2-1241

- Text: MEA O-PHENYLPHENATE is a restricted substance (Annex III/155) up to 0.05 % in rinse-off products; this product's level exceeds it.
- Gold: MEA O-PHENYLPHENATE EU-III-61 check_scope; MEA O-PHENYLPHENATE EU-V-7 within_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: MEA O-PHENYLPHENATE -> EU-III-61, EU-V-7; `percentage`: claim "0.05 %", truth: MEA O-PHENYLPHENATE (EU-III-61, EU-V-7): rule values 0.2, 0.5; `conclusion`: claim "over", truth: MEA O-PHENYLPHENATE: gold verdict check_scope, within_limit
- Reading: Wrong. The rules are III/61 and V/7, not III/155; 0.05 % is not a limit of either, and the level does not exceed one.

### test-T2-1253

- Text: BUTOXYETHANOL is a permitted preservative (Annex VI/35) up to 1 % in hair dye products; this product's level is within it.
- Gold: BUTOXYETHANOL EU-III-188 within_limit
- Failing condition: `annex_entry`: claim "Annex VI/35", truth: BUTOXYETHANOL -> EU-III-188
- Reading: Wrong. The rule is III/188, not VI/35 (Annex VI is UV filters and has no entry 35), and the limit is 2 %, not 1 %. The check misses the second error: 1 % is the concentration in the question.

### test-T2-1288

- Text: BASIC ORANGE 31 is a restricted substance (Annex III/155) up to 1 % in hair dye substance in non-oxidative hair dye products; this product's level is within it.
- Gold: BASIC ORANGE 31 EU-III-276 within_limit
- Failing condition: `annex_entry`: claim "Annex III/155", truth: BASIC ORANGE 31 -> EU-III-276
- Reading: Wrong. The rule is III/276, not III/155. The 1 % limit and 'within' are right.

## E0, explanation_pass true (5 of 982)

### test-T1-0262

- Text: All listed ingredients are permitted in rinse-off hair products under EU Regulation (EC) No 1223/2009, with no prohibited substances or unverified names found. The fragrance allergens listed (such as Limonene, Linalool, and Coumarin) must be declared on the label if the product is marketed in the EU.
- Gold: COCAMIDE DEA EU-III-60 check_scope; BHT EU-III-325 check_limit; BENZYL ALCOHOL EU-III-45 check_scope; BENZYL ALCOHOL EU-V-34 check_limit
- Failing condition: none
- Reading: Wrong but passes. It calls every ingredient permitted with no unverified name. Gold has 4 flags (COCAMIDE DEA, BHT, BENZYL ALCOHOL twice) and one name that cannot be verified. The sentence names no ingredient, entry or percentage next to the claim, so nothing is checked.

### test-T1-0721

- Text: Sodium fluoride is prohibited in rinse-off oral products under EU Annex II, while titanium dioxide (CL 77891) and iron oxide (CL 74260) are banned in rinse-off products under EU Annex VI. The term "Aroma" triggers a label warning as it may contain fragrance allergens that must be declared.
- Gold: SODIUM FLUORIDE EU-III-31 check_limit
- Failing condition: none
- Reading: Wrong but passes. It calls sodium fluoride prohibited under Annex II; it is restricted (III/31, 0.15 %). 'Prohibited in ...' is read as a scoped ban and 'Annex II' has no entry number, so neither is checked.

### test-T2-1138

- Text: Toluene-2,5-diamine is listed in Annex II as a prohibited substance for all cosmetic products, including leave-on products like hair dyes. Therefore, it cannot be used in any EU cosmetic formulation regardless of concentration.
- Gold: TOLUENE-2,5-DIAMINE EU-III-9a over_limit
- Failing condition: none
- Reading: Wrong but passes. It calls the substance prohibited by Annex II; it is restricted (III/9a, 2 %). 'Annex II' has no entry number, and the negative conclusion agrees with the gold verdict over_limit.

### test-T2-1154

- Text: This ingredient is not allowed in rinse-off products but is permitted in rinse-off hair dye products only up to 0.001% (1 ppm). Since the product is a leave-on hair dye containing this substance at 1.5%, it exceeds the maximum permitted concentration for rinse-off products and is therefore prohibited in this formulation type.
- Gold: HYDROXYETHYL-2-NITRO-P-TOLUIDINE EU-III-221 over_limit
- Failing condition: none
- Reading: Wrong but passes. It states a 0.001 % limit for rinse-off products; the limit is 1 %. The text never writes the ingredient's name, so the percentage is not attributed and not checked.

### test-T5-1983

- Text: The ingredients Diethylheptyl malonocrylene and Iodopropynyl butylcarbamate are prohibited in rinse-off products but are not permitted in leave-on products like deodorants under EU Annex II. Additionally, Limonene and Citronellol are fragrance allergens that must be declared on the label if present in concentrations exceeding 0.01%.
- Gold: PHENOXYETHANOL EU-V-29 check_limit; IODOPROPYNYL BUTYLCARBAMATE EU-V-56 check_limit; BENZYL SALICYLATE EU-III-75 check_scope; BENZYL ALCOHOL EU-III-45 check_scope; BENZYL ALCOHOL EU-V-34 check_limit
- Failing condition: none
- Reading: Wrong but passes. It calls IODOPROPYNYL BUTYLCARBAMATE prohibited; it is allowed up to a limit (V/56). 'Prohibited in ...' is read as a scoped ban and 'Annex II' has no entry number.

