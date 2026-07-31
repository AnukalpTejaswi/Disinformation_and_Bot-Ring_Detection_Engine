# Phase 3 — Sandbox: Coordination-Check Heuristic (Author + Timing)

**Goal:** Test whether a secondary heuristic — layered on top of DBSCAN's
cluster output — can distinguish a real bot swarm from a coincidental
cluster of unrelated people, using synthetic author IDs and timestamps.
This directly follows from Phase 2's conclusion: semantic clustering alone
is necessary but not sufficient, since a real swarm (label 0) and a
coincidental cluster (label 1) were structurally indistinguishable in
embedding space.

## What was built
- `03_swarm_detection_test.py` — extends `02_dbscan_test.py` with:
  - Synthetic author IDs (`user_000`...`user_021`, one per post) and
    timestamps, generated per sentence-group with different time windows:
    bot swarm = 12 min window, lazy bot/coincidental = ~3 days,
    normal = ~7 days. Metadata is keyed explicitly by sentence index
    (`index_to_metadata` dict) rather than relying on append order, to
    prevent silent misalignment if group definitions are reordered later.
  - `compute_cluster_density()` — posts per second within a cluster's
    time span, with a 1-second floor to avoid divide-by-zero (and to
    correctly treat identical timestamps as *maximum* suspicion rather
    than an error case).
  - `compute_author_diversity()` — distinct authors / total posts in a
    cluster.
  - Per-cluster reporting loop that groups DBSCAN's `labels` output by
    cluster ID (via `np.where`), skipping label `-1` (noise), since noise
    lumps together unrelated categories of missed/rejected points and has
    no coherent "cluster" to measure timing density for.

## Design decisions and reasoning
- **Timestamps are windowed, not identical**, for both bot and non-bot
  groups (small window for bots, large for everyone else) — a bot ring
  with perfectly identical timestamps would be an unrealistic strawman;
  real bot rings stagger posts somewhat to evade detection, so the
  heuristic needed to work against a moderately evasive adversary.
- **No fixed absolute density threshold** was hardcoded. Reasoning: an
  attacker could deliberately slow down posting to duck under any fixed
  number. Correct future direction (not yet implemented) is a *relative*
  check — comparing a cluster's density against other clusters/baseline
  in the same batch, not a magic constant.
- **Author diversity was deliberately held constant (~1.0) across all
  groups** in this test (one distinct author per post everywhere) so
  that the *only* signal separating swarm from coincidental cluster is
  time-density. This isolates and validates the timing signal on its
  own before combining it with author-based checks.
- **`min_samples=3` guarantees every real cluster (label ≥ 0) has ≥ 3
  points**, by DBSCAN's own definition — so the divide-by-zero floor is
  a defensive guard (for future `min_samples` changes, or for the
  legitimate case of 3+ posts landing at the exact same second) rather
  than something expected to trigger under current parameters.

## Results
Using the real Phase 2 cluster labels (label 0 = bot swarm posts
0,1,2,3,4,5,7; label 1 = coincidental posts 12-15; noise excluded):

| Cluster | Posts | Density (posts/sec) | Author diversity |
|---|---|---|---|
| 0 (bot swarm) | 7 | 0.0137 | 1.00 |
| 1 (coincidental) | 4 | ~0.0000 (≈300x+ lower) | 1.00 |

## Conclusion
**Time-density alone — with author diversity held constant — cleanly
separates the real bot swarm from the coincidental cluster**, unlike
Phase 1's pairwise cosine similarity (0.65 vs 0.60, dangerously close)
or Phase 2's DBSCAN cluster shape alone (structurally identical for
both groups). The separation here is orders of magnitude, not a close
call, which is a strong candidate signal for the "Coordinated Swarm"
flag in Module D — but this was tested with author diversity fixed at
1.0 for both groups; it has NOT yet been tested against a swarm that
uses few accounts to post many times (low diversity) vs. a coincidental
cluster with high diversity, which is a different and important
scenario the author-diversity metric was specifically built for but not
yet validated against.

## Next
Phase 4 — test the author-diversity signal specifically: simulate a bot
swarm using a small number of accounts (e.g. 2-3 accounts posting
repeatedly) vs. the current one-account-per-post assumption, and confirm
`compute_author_diversity()` correctly flags low-diversity clusters as
more suspicious. Also begin designing the *relative* (non-fixed-threshold)
density comparison flagged as unimplemented above, and consider how
`ClusterMembers.similarity_score` and the two new metrics combine into a
single "Coordinated Swarm" decision rule for Module D.
