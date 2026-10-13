# Phase 11 — Week 1, Day 5: Ring + Decoy Data

**Goal:** Create and load the ring and three decoy groups (125 posts)
with synthetic authors and timestamps, plus ground truth, on top of
Day 4's 1,000 background posts.

## What was done
- `app/select_sources.py`: picked 4 source articles (150-400 words,
  not already in the background, seeded random_state=2024, no label
  filter). 1 draw, 0 re-draws. Saved to `data/synthetic_sources.csv`.
- Wrote 125 LLM-generated posts (ring 50, coincidental 20,
  busy_organic 30, heavy_poster 25) into `synthetic_data/*.txt`.
- `app/build_synthetic_csv.py`: validates each file (no blanks, exact
  count, no duplicates) and writes `synthetic_data/synthetic_texts.csv`.
- `app/synthetic.py`: added `make_group_timestamps()` and
  `make_group_authors()` with per-column seeds.
- `app/load_synthetic.py`: loads all groups into `raw_posts` and
  `post_ground_truth` in one transaction, with a ring-based re-run guard.

## Sources (WELFake rows)
| Group | Row | WELFake label | Topic |
|---|---|---|---|
| ring | 2164 | 0 (real) | London Zoo fire (Reuters) |
| coincidental | 197 | 1 | MSNBC clip / Ted Cruz |
| busy_organic | 68971 | 1 | Business Trump sign |
| heavy_poster | 37264 | 0 | Ingraham / DeVos protests |

## Design decisions
1. Ring source chosen without looking at the label, so the ring is
   defined by `group_name`, not by fake/real. Fake-fraction is a
   secondary check only.
2. Ring = 50 paraphrases across ~15 registers (dense core of close
   rewrites plus deliberate outliers). No dateline, no direct quotes.
3. Decoys are independent opinions/reactions, not paraphrases.
4. Synthetic accounts use the background's `user_NNNNN` format from a
   non-overlapping range (90001-93002).
5. Times shuffled before pairing with variants, so text order does not
   track time order.

## Measured results
Word counts (min / median / max): ring 21 / 54.5 / 110,
coincidental 14 / 49 / 87, busy_organic 7 / 51 / 92,
heavy_poster 8 / 50 / 102.

| Group | Posts | Authors | Window |
|---|---|---|---|
| ring | 50 | 8 (13/12/12/6/2/2/2/1) | 1:50:38 |
| coincidental | 20 | 20 | 29d 10h |
| busy_organic | 30 | 25 | 2:53:37 |
| heavy_poster | 25 | 2 (23 / 2) | 2:57:26 |

## Issues found and fixed
- Coincidental group first had a max of 58 words vs the ring's 110;
  lengthened three posts (max now 87).
- Several embellishments beyond the source text were caught in review
  and corrected (ring #23, #29, #45; busy_organic #13).

## Known limitations (for the write-up)
- Ring tested on one source article only.
- One LLM wrote all 125 posts. Style is shared across the four groups
  but still differs from human-written background; watch for one
  blended cluster in Week 2-3.
- Ring has no post under 21 words; decoys have posts of 7-14.
- Heavy-poster text refers to "all week" but all 25 posts sit in a
  3-hour window (internal inconsistency; the detector cannot see it).
- Ring authors are less uneven than designed (top account 26%, not
  ~37%) because of the one-post-each guarantee.
- Synthetic accounts post only within their group.
- Ring variant 13 goes slightly beyond the source (support appeal).
- Background timestamps are uniform (no daily rhythm). Optional
  improvement not done: the timing signal is relative to the batch
  average, so uniform background is the conservative case.

## Next
Week 2: Module B. Embed all 1,125 posts with all-MiniLM-L6-v2 into
`post_embeddings`, then check how the four groups sit in embedding
space before any clustering.