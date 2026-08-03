# Phase 6 — Sandbox: Adaptive Eps for DBSCAN Noise Blind Spot (Part 1: Theory)

**Goal:** Fix the noise blind spot from Phase 5 — `quiet_small_group`
(3 posts, niche topic) was labeled as DBSCAN noise (-1) despite being a
real coordinated group, because a single global `eps` can't be both tight
enough to exclude Phase 2's lazy-bot/coincidental false positives and loose
enough to include naturally sparser-but-real small groups.

## What was covered (no code yet — concept groundwork)
- Confirmed the failure mode conceptually: noise labeling causes a false
  negative (real threat never reaches `classify_cluster()`), which is
  worse and less recoverable than a wrong-but-evaluated decision.
- Clarified k-distance: distance from a point to its k-th nearest
  neighbor (NOT distance to a centroid).
- Confirmed the standard elbow-plot method for choosing `eps` still only
  yields ONE global value for the entire dataset — it would not have
  saved `quiet_small_group`, since the problem is structural (two groups
  with genuinely different natural spread), not a mistuned constant.
- Identified the correct direction: adaptive/local `eps`, computed
  per-point or per-region, so naturally sparser real groups are judged
  against their own local density rather than a one-size-fits-all bar.

## Explicitly rejected (per Phase 2's own finding)
- Simply loosening the global `eps` — re-admits lazy-bot/coincidental
  posts Phase 2 already proved sit dangerously close to real bot posts.

## Next
- Implement an adaptive/local `eps` approach (e.g. per-point k-distance-
  based thresholding) in code.
- Test it against BOTH:
  1. `quiet_small_group` — should now cluster (fix the false negative).
  2. Phase 2's lazy-bot/coincidental posts — should still NOT cluster
     (must not reopen the false-positive door).
- Document outcome honestly, including if the fix only partially works.