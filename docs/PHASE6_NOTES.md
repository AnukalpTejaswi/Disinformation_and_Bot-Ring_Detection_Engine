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




---

# Phase 6 — Part 2: k-distance + Within-Group Similarity (Real Data)

**Goal:** Move from Part 1's theory to real numbers — compute k-distance
across all six groups (bot_swarm, lazy_bot, coincidental, normal,
normal_busy, quiet_small_group) to test whether adaptive/local eps is
actually viable, and whether it's safe against the false positives Phase 2
already ruled out.

## What was built
- `06_adaptive_eps_test.py` — reuses Phase 5's exact sentence set and
  index groups unchanged. Adds:
  - `compute_k_distances()` — k-distance (k=3, cosine) per point, using
    `NearestNeighbors(n_neighbors=k+1)` and reading column `k` (column 0
    is always self at distance 0).
  - Within-group `compute_avg_similarity()` check (reused verbatim from
    Phase 5) comparing `quiet_small_group` against a random same-sized
    `normal` sample.
  - Nearest-neighbor identity lookup (`neighbor_indices`, previously
    discarded) to see WHO each quiet_small_group point's real neighbors
    are, not just how far away they are.

## Key findings

1. **Initial hypothesis corrected by real data.** Predicted lazy_bot's
   k-distance would sit dangerously close to quiet_small_group's (both
   are DBSCAN noise). Actual results:

   | Group | mean k-dist | range |
   |---|---|---|
   | bot_swarm | 0.368 | 0.309–0.480 |
   | coincidental | 0.414 | 0.373–0.438 |
   | normal_busy | 0.435 | 0.403–0.451 |
   | lazy_bot | 0.523 | 0.444–0.603 |
   | quiet_small_group | 0.805 | 0.668–0.903 |
   | normal | 0.831 | 0.791–0.860 |

   lazy_bot is NOT the closest look-alike to quiet_small_group. The real
   look-alike is `normal` — genuinely unrelated posts have nearly
   identical k-distance to a real small coordinated group. **Raw
   k-distance alone cannot distinguish "real sparse group" from "random
   strangers."**

2. **Within-group avg similarity closes that gap.** Restricting
   `compute_avg_similarity()` to only quiet_small_group's own 3 indices
   (not the whole dataset) vs. a random 3-post `normal` sample:
   - quiet_small_group [26,27,28]: **0.4832**
   - random normal sample [21,16,20]: **0.2221**
   ~2.2x separation. Real coherence under varied phrasing is measurable
   even when no single pairwise score triggered DBSCAN's global `eps`.

3. **Mutual nearest-neighbor confirmation.** Using `neighbor_indices`
   (kept this time, discarded in the first draft): all three
   quiet_small_group posts rank each other as their #1 and #2 nearest
   neighbors out of the full 29-point dataset — outsiders only appear at
   rank #3. This is a second, independent signal agreeing with finding 2.

## Design decisions and reasoning
- Reused Phase 5's `compute_avg_similarity()` unchanged, applied to a
  narrower scope (within a candidate trio only, not a whole cluster) —
  same function, different input, isolating what changed.
- Kept `neighbor_indices` from `NearestNeighbors.kneighbors()` this time
  instead of discarding it (first draft only used the distance column) —
  needed to answer "who," not just "how far."

## Open, unresolved
1. The 0.483 vs 0.222 similarity gap was tested on a single
   `random.seed(42)` sample of `normal`. Not yet stress-tested across
   multiple samples/seeds to confirm the gap holds generally.
2. `find_candidate_groups()` — using mutual nearest-neighbor structure to
   propose candidate small groups from a real, large noise pool without
   brute-forcing all C(n,3) combinations — is designed conceptually
   (discussed, not coded) as the answer to the scaling problem: brute-force
   on even 500 noise points is ~20.7M trios, infeasible.
3. lazy_bot's k-distance (0.523) sits in an ambiguous middle zone between
   the tight clusters (~0.37–0.44) and the sparse groups (~0.80+). Not yet
   tested against the mutual-neighbor-candidate approach to confirm it
   still gets correctly excluded and doesn't become a false positive under
   this new method.

## Next
1. Build `find_candidate_groups()`: scan a noise pool for mutual
   nearest-neighbor trios/groups (using `neighbor_indices`), then run
   `compute_avg_similarity()` on each candidate to confirm/reject it —
   avoiding the combinatorial brute-force problem.
2. Stress-test the within-group similarity gap (finding 2) across
   multiple random `normal` samples/seeds, not just one.
3. Run lazy_bot through the same mutual-neighbor-candidate check to
   confirm Phase 2's false-positive exclusion still holds under this new
   method, not just under the original global-eps DBSCAN.
