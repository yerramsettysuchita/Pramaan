# Bigger model, same rules

Post-hoc, v1.2, validation only. 200 items of val_v1. Qwen3.5-9B is untrained and gets exactly the prompts of E1, with the same rule rows and the same decoding. 95% bootstrap intervals, paired over the same resampled items.

## Strict scoring, the protocol

The official scorer counts an answer that it cannot read as wrong.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 7.5% [4.0, 11.5] | 12.7% [9.1, 16.7] | 2.5% [0.4, 5.8] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -9.5 [-14.5, -5.0] | -11.6 [-17.1, -6.4] | -1.4 [-4.6, +1.8] |
| E5 minus Qwen3.5-9B, in points | +23.0 [+17.5, +29.0] | +69.3 [+64.2, +74.1] | -1.9 [-5.2, +0.2] |

## Lenient parser, a sensitivity analysis

This parser reads a bare JSON list in the verdict tags as the flags, with no label warnings and no names that cannot be verified. It accepts nothing else. The same parser was applied to all three models and the official scorer did the rest. It changed 79 answers of Qwen3.5-9B, 0 answers of E1, 0 answers of E5.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 9.0% [5.5, 13.0] | 23.7% [19.2, 29.3] | 1.3% [0.4, 2.6] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -8.0 [-13.0, -3.5] | -0.6 [-6.5, +5.7] | -2.6 [-5.2, -0.6] |
| E5 minus Qwen3.5-9B, in points | +21.5 [+16.0, +27.5] | +58.3 [+52.3, +64.2] | -0.8 [-2.0, +0.3] |

## Format set aside, a second sensitivity analysis

Post-hoc, and added after we had seen the two tables above. This parser reads the bare lists and also every complete object whose closing tag is missing or stands after the explanation. It was applied to all three models. It changed 114 answers of Qwen3.5-9B, 0 answers of E1, 0 answers of E5. The 12 broken objects and the answer that was cut off still count as wrong.

| Model | Exact answers | Flag F1 | Ingredients not in the list |
|---|---|---|---|
| E1, Qwen3.5-4B, untrained | 17.0% [12.0, 22.5] | 24.3% [20.6, 28.9] | 4.0% [2.2, 6.5] |
| Qwen3.5-9B, untrained | 14.0% [9.5, 19.0] | 28.5% [23.3, 34.3] | 1.6% [0.6, 2.8] |
| E5, Qwen3.5-4B with our adapter | 30.5% [24.5, 37.0] | 82.1% [78.5, 85.6] | 0.6% [0.2, 1.1] |
| Qwen3.5-9B minus E1, in points | -3.0 [-7.0, +1.0] | +4.2 [-1.4, +10.2] | -2.4 [-5.0, -0.6] |
| E5 minus Qwen3.5-9B, in points | +16.5 [+11.5, +22.0] | +53.5 [+47.7, +59.3] | -1.0 [-2.2, +0.0] |

## Parse audit

| Answers | Qwen3.5-9B | E1 | E5 |
|---|---|---|---|
| Parse status `invalid_json` | 126 | 0 | 1 |
| Parse status `ok` | 73 | 198 | 199 |
| Parse status `truncated` | 1 | 0 | 0 |
| Parse status `no_verdict` | 0 | 2 | 0 |

Every answer that cannot be read, by reason. The last column counts the answers of the bigger model that would be exact if their content were read.

| Reason | Qwen3.5-9B | E1 | E5 | Content exact |
|---|---|---|---|---|
| Bare list of flags instead of the object | 79 | 0 | 0 | 3 |
| Complete object, closing tag missing or after the explanation | 35 | 0 | 0 | 10 |
| Starts as a bare list, then goes on with the other keys or a second list | 12 | 0 | 0 | 0 |
| Cut off at the token limit | 1 | 0 | 0 | 0 |
| Other | 0 | 2 | 1 | 0 |

No answer is an object with missing keys. The item IDs of each group are in `analysis.json`.

## What it means

1. With the official scorer Qwen3.5-9B gives fewer exact answers than E1, and 127 of its 200 answers cannot be read because they do not keep the required format.
2. When a bare list is accepted, its flag F1 rises from 12.7% to 23.7% and is no longer clearly different from that of E1, and when the complete objects are read too, the gap in exact answers is not clear either, at -3.0 [-7.0, +1.0] points.
3. E5 leads clearly in exact answers and flag F1 in all three tables, so size without training did not replace its training on this prompt, but with the format set aside there is no evidence that the bigger model handles the rules less well than E1.

## Caveats

- Validation only. The test set was not used.
- One prompt, written for the 4B model and not tuned for the bigger one.
- Single run in float16, without a float32 comparison because the model does not fit in float32.
- 0 answers of the bigger model repeat themselves, so the repetition rule of the protocol changed nothing here.
- Only the strict table follows the protocol. The other two parsers were written after we had seen the answers of the bigger model.
- The rule rows come from the resolver that computed the gold answers, for all three models.
