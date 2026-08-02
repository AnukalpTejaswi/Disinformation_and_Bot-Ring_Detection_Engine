# Phase 5 — Sandbox: Combined "Coordinated Swarm" Decision Rule

**Goal:** Design and test a single decision function that combines density
(Phase 3), author diversity (Phase 4), and a new per-cluster similarity
signal into one "Coordinated Swarm" verdict — closing the gap Phase 4 left
open (no combination rule existed yet) and Phase 3 left explicitly
unimplemented (density used a hardcoded threshold, not a relative one).

## What was built
- `05_swarm_decision_test.py` — extends Phase 4's script with:
  - Two new synthetic clusters: `normal_busy` (4 posts, organic topic,
    high diversity) and `quiet_small_group` (3 posts, niche topic, low
    density), to round out the density/diversity grid beyond just
    swarm vs. coincidental.
  - `compute_relative_density()` — cluster density expressed as a ratio
    against the batch average, instead of a fixed posts/sec threshold.
  - `compute_avg_similarity()` — mean pairwise cosine similarity within
    a cluster, using the existing similarity matrix from Phase 1-4.
  - `classify_cluster()` — hybrid decision function: hard rules first
    (density + diversity only), weighted score for anything that doesn't
    match a hard rule.
  - `THRESHOLDS` dict — all tunable constants in one place, with comments
    noting which phase's data each default came from.

## Key findings

1. **A fixed density threshold would have been overfit to our synthetic
   pace**, exactly as Phase 3 warned. `compute_relative_density()` fixes
   this by comparing each cluster to the batch's own average, making the
   signal scale-invariant across quiet vs. viral platform activity.

2. **Not all synthetic clusters DBSCAN-clustered.** The new
   `quiet_small_group` (3 posts about radio restoration) came back as
   noise (`label=-1`), not its own cluster — unlike `normal_busy`, which
   clustered cleanly. With `min_samples=3` and exactly 3 points, there is
   zero slack: every pair must be within `eps=0.4`. The three radio
   sentences cover more varied sub-topics (finishing a project, asking
   for parts, describing a repair) than a single repeated claim or a
   single shared product reaction, so they didn't cluster. **This is an
   open, unresolved limitation** — not patched by loosening `eps`
   globally, since Phase 2 already showed that risks pulling in
   lazy-bot/coincidental posts that the current `eps` correctly excludes.
   We tested `classify_cluster()`'s logic against this scenario using
   hand-constructed input values instead of a real DBSCAN cluster (a
   deliberate choice — see "Design decisions" below).

3. **`avg_similarity` did NOT reliably separate real bot swarm from
   non-swarm clusters**, contrary to our prediction going in. Real
   cluster results: bot swarm = 0.630, coincidental (rent) = 0.644,
   normal-busy (phone) = 0.599. The coincidental cluster scored *higher*
   similarity than the actual swarm. This is the cluster-level
   confirmation of Phase 1's original pairwise finding (clean bot pair
   0.65 vs. coincidental pair 0.60, "dangerously close"). **Similarity
   was deliberately excluded from `classify_cluster()`'s hard rules** as
   a direct result — it was demoted to a minor (10% weight) contributor
   in the weighted-score tier only.

4. **The hybrid design (rules first, weighted score for the ambiguous
   middle) caught a real false negative during testing, not just in
   theory.** An early version of `classify_cluster()` scored a
   hand-constructed "fast, diverse accounts, but suspiciously uniform
   scripted text" case at 0.55 — below the 0.6 review threshold, so it
   silently passed. Root cause: the weighted sum let high diversity's
   contribution (which lowers suspicion) numerically outweigh high
   density and high similarity, because a plain weighted sum cannot
   express an interaction ("diversity should only earn trust if
   similarity is also low") — only addition, not conditional logic.
   Fixed by adding a third hard rule: `avg_similarity > 0.7` AND
   `relative_density > 2` → `"review"` (not `"swarm"` — similarity's
   unreliable gap, per finding 3, means it can raise a flag but shouldn't
   solely justify an auto-swarm verdict).

## Design decisions and reasoning
- **Confidence score + review tier, not a hard binary output.** A binary
  swarm/not-swarm forces a guess exactly where certainty is lowest. Tiers
  (`swarm` / `review` / `pass`) let ambiguous cases route to a human
  instead of being silently misclassified either direction.
- **All thresholds live in one `THRESHOLDS` dict, left tunable rather
  than treated as final.** Every default is annotated with which phase's
  synthetic data it came from, since none of them have been validated
  against real platform data yet.
- **Hard rules were only given to density and diversity**, the two
  signals with large, clean gaps in our real-cluster data (diversity:
  0.29 vs. 1.00; relative density: 2.89x vs. 0.00x/0.10x). Similarity's
  gap (0.630 vs. 0.644) was too small to trust as a hard rule — tested
  concretely by simulating a `similarity_high` hard rule against real
  numbers and confirming it would have ranked the coincidental cluster
  as more suspicious than the actual swarm.
- **Edge cases not producible by DBSCAN on our current synthetic
  sentences were tested by calling `classify_cluster()` directly with
  hand-picked (density, diversity, similarity) values**, rather than
  writing new sentences and hoping they'd cluster. This tests the
  decision *logic* in isolation from clustering behavior — a deliberate
  scope boundary, not an oversight.
- **A first-draft edge case was caught and corrected mid-phase:** an
  initial "low density, low diversity" test case used `diversity=0.33`,
  but the real `quiet_small_group` data (3 distinct authors, one post
  each) actually has diversity `1.0`. The case was relabeled as
  `quiet_small_group_actual (low density, HIGH diversity)`, and a
  separate, honestly-labeled `low_density_low_diversity_hypothetical`
  was added since no real data currently represents that quadrant.

## Results

| Cluster / case | Density (rel.) | Diversity | Similarity | Tier | Score |
|---|---|---|---|---|---|
| 0 — bot swarm (real) | 2.89x | 0.29 | 0.630 | swarm | 1.00 |
| 1 — coincidental (real) | 0.00x | 1.00 | 0.644 | pass | 0.00 |
| 2 — normal-busy (real) | 0.10x | 1.00 | 0.599 | pass | 0.00 |
| quiet_small_group_actual (hand) | 0.001x | 1.00 | 0.55 | pass | 0.00 |
| low_density_low_diversity (hypothetical) | 0.05x | 0.25 | 0.55 | pass | 0.40 |
| fast_diverse_scripted (hypothetical) | 3.5x | 0.95 | 0.80 | review | 0.75 |

## Conclusion
The combined decision rule correctly classifies every real cluster tested
and, after one iteration, correctly escalates the adversarial case it was
specifically designed to catch. But several honest gaps remain, listed
below rather than glossed over.

## Open questions / not yet resolved
1. **DBSCAN's failure to cluster `quiet_small_group`** is unresolved.
   Loosening `eps` was considered and rejected (risks re-admitting
   lazy-bot/coincidental posts per Phase 2's own finding) — a better fix
   (per-topic tuning? a different clustering approach for sparse/niche
   topics?) has not been designed yet.
2. **The low-density-low-diversity quadrant has no real test data** —
   only a hand-picked hypothetical. Its "pass" result (score 0.40) may be
   correct (small quiet groups genuinely are low-urgency) or may reveal
   the weighted score under-reacting to low diversity when density is
   also low. Not yet distinguishable without real or better-constructed
   synthetic data for this quadrant.
3. **All thresholds (`diversity_low/high`, `similarity_high`, the 0.6
   review cutoff, the 0.45/0.45/0.10 weights) are reasoned defaults from
   a small synthetic dataset**, not calibrated against real distributions.
4. **`ClusterMembers.similarity_score` (per-post, from the original
   schema) has not yet been reconciled with this phase's per-cluster
   `avg_similarity`** — they may serve different purposes (per-post
   audit trail vs. cluster-level decision input) but this hasn't been
   explicitly designed.

## Next
Phase 6 — two candidate directions:
1. Investigate the DBSCAN noise issue from finding 2: test whether a
   per-topic/adaptive `eps` or a different minimum-cluster strategy can
   recover genuine small/niche coordinated groups without re-admitting
   the false positives Phase 2 already ruled out.
2. Begin wiring `classify_cluster()` toward Module D's actual database
   schema — mapping tier/score output to `ThreatClusters.threat_level`
   and deciding what triggers a `ThreatClusters` row being created vs.
   just logged for review.
