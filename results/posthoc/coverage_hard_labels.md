# Coverage on harder real labels

POST-HOC, coverage only: this measures how many names the resolver recognises, not whether any verdict is correct.

We drew 300 products from Open Beauty Facts that the benchmark filter had left out because the resolver reads less than 70% of their names. None is in a benchmark or training set. Because of that rule the shares below are low by construction, and they do not describe an average label.

| Share of the 4,385 ingredient names | Value [95% interval] |
|---|---|
| Resolved to a known entry (INCI glossary or EU rule) | 42.6% [39.6, 45.5] |
| In the INCI glossary | 42.5% [39.5, 45.4] |
| With at least one EU rule | 11.0% [9.6, 12.3] |
| Left as `cannot_verify` | 57.4% [54.5, 60.4] |

The intervals resample products (1,000 resamples, seed 20261217).

## Why names stay unresolved

Simple written rules sort the names, and no person checked the sorting.

| Kind | Share of unresolved names | Rule |
|---|---|---|
| reading error | 7.1% | a digit inside a word, odd symbols, a stray letter or two names run together |
| other language | 23.4% | accented or non-Latin letters, or a common ingredient-list word of another language |
| label text | 8.1% | a percentage, a claim, an instruction or a footnote instead of a name |
| common English name | 8.6% | an everyday English word for the ingredient instead of its INCI name |
| unknown name | 52.8% | none of the other rules applies, so the name is unknown to the resolver |

## The 20 most common unresolved names

| Name as read from the label | Products | Kind |
|---|---|---|
| PURIFIED WATER | 16 | common English name |
| GLICERINA | 15 | other language |
| GLYCÉRINE | 13 | other language |
| EAU | 12 | other language |
| VITAMIN E | 10 | common English name |
| AGUA | 8 | other language |
| GLYCERINE | 8 | other language |
| SHEA BUTTER | 8 | common English name |
| ÁGUA | 7 | other language |
| ACIDO CITRICO | 6 | other language |
| FENOXIETANOL | 6 | other language |
| ACIDE CITRIQUE | 5 | other language |
| ACQUA | 5 | other language |
| ETHANOL | 5 | common English name |
| PROPYLÈNE GLYCOL | 5 | other language |
| SODIUM | 5 | unknown name |
| ÁCIDO ESTEÁRICO | 5 | other language |
| COCONUT OIL | 4 | common English name |
| FRAGANCIA | 4 | other language |
| JOJOBA OIL | 4 | common English name |

## How the sample was drawn

| Step | Products |
|---|---|
| products | 81,618 |
| with ingredient text | 24,581 |
| fewer than 5 names | 3,556 |
| broken brackets or overlong name | 2,691 |
| read at 70 percent or more | 15,995 |
| duplicate list | 33 |
| population | 2,306 |

Written by `scripts/coverage_hard_labels.py`. Product data © Open Beauty Facts contributors, ODbL 1.0.
