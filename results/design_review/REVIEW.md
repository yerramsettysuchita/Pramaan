# Design review, 17 December 2026

Scores run from 1 to 5. Two rounds were made. No number was written down in round 1, so only its faults are listed. The
scores below were given after round 2 by the same assistant that built the pages. No other person has scored them.

## Final scores

| Item | Model card (live) | Dataset card (live) | README (local) | Results notebook (local) | Try notebook (local) |
|---|---|---|---|---|---|
| 10-second story | 5 | 4 | 5 | 5 | 5 |
| Claim titles | 4 | 4 | 4 | 4 | 4 |
| Hierarchy and spacing | 4 | 4 | 4 | 4 | 4 |
| Figure quality | 4 | 4 | 4 | 4 | 4 |
| Honesty placement | 5 | 5 | 5 | 5 | 5 |
| Writing rules | 4 | 4 | 4 | 4 | 4 |
| Mobile readability | 4 | 4 | 4 | 4 | 4 |
| Consistency | 5 | 5 | 5 | 5 | 5 |

## Open points

- The results notebook was scored from its local HTML. The same notebook is now public as version 2. Logged out, its first
  screen looks the same, its 7 images load and its 6 folding sections are there. The rest of the live page was not viewed.
- Text inside the figures is small at 390 px, about 7.6 px for main labels and 5.8 px for source lines. The captions repeat
  the key numbers at full size.
- On a phone, Hugging Face puts its own side panel above both cards, and its data viewer above the dataset card.

## What round 2 changed

- Dataset card: the viewer opened on a GPU-check file with one row. It now opens on the rules table.
  A first fix also listed eight JSONL subsets that showed an error (consistency 3). They are no longer listed. The heading about the
  training sets now says that four of the five have the same mix of tasks.
- Results notebook: a Windows path no longer appears in an output. Tables scroll sideways on a phone. The page is at most
  960 px wide. "8 in 10" became the computed 75.2%. "Made the model worse" became "gave the fewest exact answers". Claims that
  no data file supports were removed.
- README: a long link no longer makes the page scroll sideways.
- All cards: the top row now links to the Try notebook.

## Screenshots

Each name exists at 1440 and 390 px as a full page, and as `_top` for the first screen.

- `model_card_live_{1440,390}.png`, logged out, 17:56
- `dataset_card_live_{1440,390}.png` and `dataset_viewer_live_{1440,390}.png`, logged out, after the viewer commit
- `readme_{1440,390}.png` and `notebook_{1440,390}.png`, rendered from the final local files
- `results_notebook_live_{1440,390}.png`, the public Kaggle page, logged out (Kaggle scrolls the notebook in its own frame)
- `try_notebook_local_{1440,390}.png`
- `model_card_local_*` and `dataset_card_local_*`, drafts from before the upload
