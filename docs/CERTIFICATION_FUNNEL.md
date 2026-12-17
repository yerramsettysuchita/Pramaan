# Certification funnel: Adaption output → certified → training sets

**Seed v2 headline: of 4,000 Adaption output rows, 108 were kept, 3,643 repaired and 249 dropped.**

How each decision is made (`src/pramaan/certify_adapted.py`, no Adaption calls):
- **drop**: Adaption's rewritten prompt lost or changed the question (an ingredient missing or translated, a concentration or the product context missing). The row is not used.
- **verdict**: every certified row's verdict block is the verifier's gold answer, whatever Adaption wrote; Adaption's own block is only recorded (identical / changed / other schema / unparseable / missing).
- **keep**: Adaption's explanation passed every check (annex entries, percentages, conclusion, length); it is kept after the gold verdict.
- **repair**: the explanation failed a check, so **the completion is entirely ours: the verifier's gold verdict plus our template explanation** (`data/curation/explanation_templates_v1.json`). Nothing Adaption wrote in the completion survives; its rewritten prompt does.

Counts below are recomputed from `data/processed/` by `scripts/certification_funnel.py` (machine-readable copy: `docs/certification_funnel.json`).

## pilot_a50: pilot run, 50 English rows (not used for training)

Source: `data/processed/pilot_a50_certification.jsonl`.

| | en |
|---|---|
| Adaption output rows | 50 |
| → keep | 1 |
| → repair | 46 |
| → drop | 3 |

Pilot outputs are not in any training set: training prompts equal to a pilot prompt: s0_train 0, e2_train 0, e3_train 0, e4_train 0, e5_train 0. The same 50 seed rows were re-run in seed v2.

**Drop reasons (first reason per row)**: product context missing 2, ingredient missing 1

**Repair: failed check types (rows; a row can fail several)**: length 42, annex_entry 20, percentage 14, conclusion 2

**Adaption's own verdict block vs the gold verdict**: other_schema 23, missing 19, identical 6, unparseable 2

## seed v2: 1,000 seed rows x en / fr / hi / te

Source: `data/processed/full_v2_certification.jsonl`.

| | en | fr | hi | te |
|---|---|---|---|---|
| Adaption output rows | 1000 | 1000 | 1000 | 1000 |
| → keep | 35 | 17 | 27 | 29 |
| → repair | 912 | 844 | 951 | 936 |
| → drop | 53 | 139 | 22 | 35 |
| certified, excluded (T2 same ingredient + concentration as a test item) | 0 | 0 | 0 | 0 |
| used in s0_train | 947 | 0 | 0 | 0 |
| used in e2_train | 947 | 0 | 0 | 0 |
| used in e3_train | 947 | 0 | 0 | 0 |
| used in e4_train | 947 | 861 | 978 | 965 |
| used in e5_train | 947 | 0 | 0 | 0 |
| certified, not used (English task mix already full) | 0 | 0 | 0 | 0 |
| dropped rows used anywhere | 0 | 0 | 0 | 0 |

**Drop reasons (first reason per row)**

| | en | fr | hi | te |
|---|---|---|---|---|
| product context missing | 41 | 0 | 0 | 0 |
| ingredient missing | 12 | 0 | 0 | 0 |
| INCI name translated | 0 | 139 | 22 | 35 |

**Repair: failed check types (rows; a row can fail several)**

| | en | fr | hi | te |
|---|---|---|---|---|
| length | 873 | 840 | 943 | 930 |
| annex_entry | 414 | 225 | 61 | 29 |
| percentage | 274 | 245 | 191 | 151 |
| conclusion | 88 | 0 | 0 | 0 |
| regulation | 42 | 2 | 8 | 4 |
| missing | 0 | 0 | 4 | 4 |

**Adaption's own verdict block vs the gold verdict**

| | en | fr | hi | te |
|---|---|---|---|---|
| other_schema | 448 | 399 | 399 | 446 |
| missing | 270 | 351 | 312 | 360 |
| identical | 180 | 191 | 205 | 128 |
| unparseable | 81 | 40 | 68 | 59 |
| changed | 21 | 19 | 16 | 7 |

## seed v3-extra: 2,000 extra English seed rows

Source: `data/processed/full_v3x_certification.jsonl`.

| | en |
|---|---|
| Adaption output rows | 2000 |
| → keep | 66 |
| → repair | 1809 |
| → drop | 125 |
| certified, excluded (T2 same ingredient + concentration as a test item) | 2 |
| used in s0_train | 1053 |
| used in e2_train | 1053 |
| used in e3_train | 1053 |
| used in e4_train | 1053 |
| used in e5_train | 1053 |
| certified, not used (English task mix already full) | 820 |
| dropped rows used anywhere | 0 |

**Drop reasons (first reason per row)**

| | en |
|---|---|
| product context missing | 99 |
| ingredient missing | 26 |

**Repair: failed check types (rows; a row can fail several)**

| | en |
|---|---|
| length | 1709 |
| annex_entry | 809 |
| percentage | 561 |
| conclusion | 148 |
| regulation | 117 |
| missing | 6 |
| medical | 4 |

**Adaption's own verdict block vs the gold verdict**

| | en |
|---|---|
| other_schema | 881 |
| missing | 552 |
| identical | 351 |
| unparseable | 185 |
| changed | 31 |

## Training sets

| Set | Rows | Languages | Tasks | Source rows | Certification decision | Verdict = stored seed gold | Completion |
|---|---|---|---|---|---|---|---|
| `s0_train` | 2,000 | en 2,000 | T1 800, T2 500, T3 300, T5 400 | seed v2 947, seed v3-extra 1,053 | repair 1,921, keep 79 | 1,999 | original seed prompt; completion = verifier gold verdict + our English template explanation |
| `e2_train` | 2,000 | en 2,000 | T1 800, T2 500, T3 300, T5 400 | seed v2 947, seed v3-extra 1,053 | repair 1,921, keep 79 | 354 | Adaption's raw output, prompt and completion as generated (no certification) |
| `e3_train` | 2,000 | en 2,000 | T1 800, T2 500, T3 300, T5 400 | seed v2 947, seed v3-extra 1,053 | repair 1,921, keep 79 | 1,999 | Adaption's prompt; completion = verifier gold verdict + Adaption's explanation (keep) or our template explanation (repair) |
| `e4_train` | 4,804 | en 2,000, hi 978, te 965, fr 861 | T1 1,965, T2 1,124, T3 727, T5 988 | seed v2 3,751, seed v3-extra 1,053 | repair 4,652, keep 152 | 4,800 | e3_train + every certified fr / hi / te row, completions built the same way |
| `e5_train` | 2,000 | en 2,000 | T1 800, T2 500, T3 300, T5 400 | seed v2 947, seed v3-extra 1,053 | repair 1,921, keep 79 | 1,999 | e3_train rows with rule rows inserted before the question; completions identical to e3_train |

Verdict = stored seed gold: rows whose verdict block equals the gold stored in the seed meta file. Each set's other rows (1 in s0 / e3 / e5, 4 in e4: seed row `seed-00576`) carry the gold recomputed from the current rule table, which changed after the meta file was written; every training verdict equals the current verifier's gold (checked 17 Dec 2026). e2_train is uncertified Adaption output, so most of its verdicts differ from gold.
