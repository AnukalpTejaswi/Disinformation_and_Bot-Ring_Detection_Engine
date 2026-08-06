# Phase 7 — Sandbox: Candidate Group Detection via Mutual Nearest Neighbors

**Goal:** Turn Phase 6's manual, hand-checked finding — that
`quiet_small_group`'s 3 points mutually rank each other as top neighbors —
into a reusable, scalable pipeline that can scan a large noise pool for
candidate coordinated groups without brute-forcing every possible
combination of points (Phase 6 flagged brute-force on 500 noise points as
~20.7M trios, infeasible).

## What was built
- `07_candidate_groups_test.py`:
  - `find_mutual_pairs()` — given `neighbor_indices` (from
    `NearestNeighbors.kneighbors()`), finds point pairs that mutually
    rank each other in their own top-k neighbor list.
  - `find_candidate_groups()` — merges overlapping mutual pairs into
    connected groups using `networkx` graph connected-components (a
    mutual pair = an edge; transitively linked points collapse into one
    group), filtered by `min_group_size` to match the `min_samples=3`
    convention from DBSCAN.
  - `compute_avg_similarity()` — reused as-is from Phase 5/6, applied to
    a candidate group's indices instead of a DBSCAN cluster or a fixed
    trio.
  - `validate_candidate_groups()` — confirms a candidate group only if
    its within-group avg similarity beats a **random baseline by a
    ratio** (`min_similarity_ratio`, default 1.5x), where the baseline
    is averaged over several random same-sized draws from the noise
    pool (not a single seeded sample).

## Design decisions and reasoning
- **Mutual agreement, not one-directional nearest-neighbor.** If A picks
  B as a neighbor but B doesn't pick A back, B likely has closer
  "friends" elsewhere — a weaker signal. Mutual agreement is a cheap,
  stronger hint of a real tight group.
- **Connected-components merging, not just raw pairs.** Two pairs
  sharing a point (e.g. (1,2) and (2,3)) really describe one group, not
  two separate ones — verified by hand: pairs `{(1,2),(2,3),(5,6)}`
  correctly produced `[{1,2,3}]`, with `(5,6)` dropped as a group of
  size 2 (below `min_group_size=3`), even though it's a legitimate
  mutual pair on its own.
- **Relative similarity ratio, not a fixed threshold** — same discipline
  Phase 3/5 applied to density. Phase 6 showed the meaningful similarity
  signal was relative (0.4832 vs 0.2221, ~2.2x), not an absolute cutoff.
- **Baseline averaged over multiple random samples, not one seed.**
  Directly resolves Phase 6's open question #1 ("not yet stress-tested
  across multiple samples/seeds to confirm the gap holds generally").

## Verification (hand-reasoned, then code-confirmed)
Three ratio cases were worked through manually before running any code,
then matched exactly on execution:

| group_similarity | baseline_similarity | ratio | confirmed? (threshold 1.5) |
|---|---|---|---|
| 0.45 | 0.20 | 2.25 | Yes |
| 0.28 | 0.24 | 1.166 | No |
| 0.10 | 0.10 | 1.0 | No |

Toy connected-components check also confirmed: `find_candidate_groups()`
on pairs `{(1,2),(2,3),(5,6)}` with `min_group_size=3` returns exactly
`[{1, 2, 3}]`.

## Conclusion
The full candidate-detection pipeline
(`find_mutual_pairs → find_candidate_groups → validate_candidate_groups`)
is built and internally verified against hand-worked toy examples, but
**has not yet been run against real embeddings.** The logic is sound;
the real-data test is the open item.

## Open questions / not yet resolved
1. Not yet run against Phase 6's real dataset — need to confirm
   `quiet_small_group` reaches `confirmed=True` through this pipeline
   (closing the DBSCAN noise blind spot from Phase 5/6).
2. Not yet confirmed that `lazy_bot` is still correctly excluded
   (`confirmed=False`) under this new method, not just under the
   original global-eps DBSCAN (Phase 6 flagged lazy_bot's k-distance as
   sitting in an ambiguous middle zone — untested against this method).
3. `min_similarity_ratio=1.5` and `baseline_samples=5` are reasoned
   defaults, not yet tuned/validated against real distributions.

## Next
1. Load real embeddings + `neighbor_indices` from Phase 6's dataset and
   run the full pipeline end-to-end (not just the toy example).
2. Confirm `quiet_small_group` → `confirmed=True`.
3. Confirm `lazy_bot` → `confirmed=False` (still excluded).
4. If both hold, begin wiring this into Module D alongside
   `classify_cluster()` — deciding how DBSCAN's core clusters and this
   noise-pool candidate-recovery path both feed the same
   `ThreatClusters` decision.