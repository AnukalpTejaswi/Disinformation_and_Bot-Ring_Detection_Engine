# Phase 2 — Sandbox: DBSCAN Clustering Validation

**Goal:** Validate whether density-based clustering (DBSCAN) can catch
coordinated bot swarms in a way pairwise cosine similarity (Phase 1) could
not — and test whether it can distinguish real bot swarms from coincidental
agreement among unrelated people.

## What was built
- `02_dbscan_test.py` — encodes 22 synthetic sentences (8 clean bot posts,
  4 lazy/vague bot posts, 4 coincidental posts, 6 unrelated normal posts)
  into 384-dim embeddings, normalizes them, and runs DBSCAN with
  `eps=0.4`, `min_samples=3`, `metric='cosine'`.

## Parameter choices
- `eps=0.4` (cosine distance) chosen directly from Phase 1 evidence:
  the clean bot pair sat at distance 0.35 (should cluster), the lazy
  reworded pair sat at distance 0.71 (should not cluster directly).
- `min_samples=3` chosen because `min_samples=2` would let any single
  coincidental pair form a "cluster" on its own — collapsing DBSCAN back
  into simple pairwise matching, the exact failure mode Phase 1 proved
  insufficient.

## Results
| Category | Indices | Outcome |
|---|---|---|
| Clean bot posts | 0–7 | 7/8 clustered (label 0); index 6 came back as noise |
| Lazy bot posts | 8–11 | All noise (label -1) — did not bridge into the bot cluster |
| Coincidental posts | 12–15 | All clustered together (label 1) |
| Normal/unrelated posts | 16–21 | All noise (label -1), as expected |

## Key findings
1. **A real bot post can be missed.** Index 6 ("The official results do
   not reflect reality...") is genuine on-narrative bot content, but its
   phrasing wasn't close enough (similarity <0.6) to any other clean post
   to register as a neighbor under `eps=0.4`. DBSCAN correctly followed
   its own rules but still missed a true positive — a real limitation
   of relying on embedding geometry alone.
2. **Lazy/vague bot posts did not bridge into the swarm** at these
   parameters — they had no core-point neighbor within `eps=0.4`.
   A looser `eps` might recover them as border points, at the risk of
   also pulling in coincidental posts (untested tradeoff, noted below).
3. **Coincidental posts formed a fully legitimate DBSCAN cluster**
   (label 1), structurally indistinguishable from the real bot swarm
   (label 0). Their internal similarities (~0.56–0.73) comfortably
   satisfied both `eps` and `min_samples`.

## Conclusion
**DBSCAN successfully clusters coordinated bot swarms by meaning, but it
cannot distinguish a real bot swarm from a coincidental cluster of
unrelated people on the same topic — because that distinction depends on
author and timing metadata, which embeddings don't capture at all.**

This validates why the original schema (`RawPosts.external_author_id`,
`RawPosts.published_at`, `ClusterMembers.added_at`) includes author and
timing fields: semantic clustering alone is a necessary but not
sufficient signal. A "Coordinated Swarm" flag (Module D) must combine
DBSCAN cluster membership with a secondary check on author diversity
and post timing/velocity before it can safely distinguish label-0-type
swarms from label-1-type coincidences.

## Next
Phase 3 — sandbox test of a secondary coordination-check heuristic
(e.g. distinct-author-count and time-window density) layered on top of
DBSCAN cluster output, using synthetic author IDs and timestamps to
simulate the difference between a real swarm and a coincidental cluster.