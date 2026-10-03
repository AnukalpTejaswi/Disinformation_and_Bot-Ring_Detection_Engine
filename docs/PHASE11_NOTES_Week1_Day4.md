# Phase 11 — Week 1, Day 4: Synthetic Metadata Design + Background Load

**Goal:** Design the synthetic author/timestamp data, ring and decoys
BEFORE generating anything, then build and load the background traffic.

## Key principle
The ring must be chosen by something the detector never sees. If
MiniLM + DBSCAN picked the ring posts, recall would be 100% by
construction and prove nothing (circular evaluation).

## Design decisions
1. **Background:** real WELFake posts, random 1,000-row sample
   (seeded). Authors Zipf-like, NOT one unique author per post
   (Phases 3-5 did that, so diversity was always 1.0 and hid false
   positives). Timestamps random across ~30 days (not evenly spaced,
   and not squeezed into the ring's window, which would erase the
   relative-density signal).
2. **Ring text:** ~50 LLM-reworded variants of one source article,
   generated ONCE offline into a committed CSV (no live API
   dependency).
3. **Style confound:** an LLM-written ring vs human-written background
   could be separated by writing style, not coordination. Mitigation:
   generate the decoys with the same LLM and style.
4. **Ring parameters (medium difficulty):** 50 posts, ~8 accounts with
   uneven usage, random gaps over ~2 hours.
5. **Decoys (each attacks one signal):**
   - Coincidental: ~20 posts, ~20 unique authors, 30 days
   - Busy-organic: ~30 posts, ~25 authors, within ~3 hours
   - Heavy poster: ~25 posts, 1-2 accounts, within ~3 hours
     (predicted false positive for classify_cluster(): high density
     + low diversity matches the swarm profile)
6. **Ground truth in a side table** (`PostGroundTruth`), never queried
   by detection code. Holds group_name and welfake_label. Also fixes
   the label-circularity problem: a ring built from label=1 posts
   would make "fake-fraction of flagged clusters" 100% by design.

## What was built
- `app/synthetic.py`: `make_background_authors()` (Zipf weights
  1/rank^s, own seed) and `make_background_timestamps()` (uniform
  random seconds over 30 days, different seed so the two columns
  aren't correlated).
- `app/test_synthetic.py`: prints author concentration and timing
  stats.
- `PostGroundTruth` model in `app/models.py` (post_id UNIQUE FK,
  group_name, welfake_label nullable). Added with init_db; create_all
  only adds new tables.
- `app/load_background.py`: reads WELFake path from
  DataSource.api_endpoint, random-samples 1,000 rows, cleans, assigns
  authors/timestamps, add_all + flush (to get ids) + ground-truth
  rows + single commit. Re-run guard if RawPosts is non-empty.

## Issue found and fixed
First run (s=1.1, pool of 600): one author wrote 21% of all posts.
Risk: that account lands in many innocent clusters and makes them
look low-diversity, so false positives would come from our generator,
not the detector. Fix: s=0.85 and a pool that scales with post count
(max(500, n_posts // 4)). Result: top author 8.5% (85/1000), 316
distinct authors out of 500.

## Results
- raw_posts: 1,000 rows. Labels: 525 fake / 475 real (52.5% fake vs
  ~51.4% in the full cleaned set; sampling variation).
- Timing: average gap 43.1 min, longest gap 5.0 h, busiest hour 5
  posts (random clumping, as designed).

## Known limitations / open items
- Ring is topic+paraphrase based, tested on one source article only.
- Background timestamps are uniform (no daily rhythm). Optional