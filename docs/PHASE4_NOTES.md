# Phase 4 — Sandbox: Author-Diversity Signal (Low-Diversity Swarm Test)

**Goal:** Test the author-diversity signal specifically, isolated the way
Phase 3 isolated timing — simulate a bot swarm using a small number of
accounts (as opposed to Phase 3's one-account-per-post assumption) and
confirm `compute_author_diversity()` correctly flags low-diversity
clusters as more suspicious than a high-diversity coincidental cluster.

## What was built
- `04_diversity_test.py` — extends `03_swarm_detection_test.py` with a
  fixed `BOT_ACCOUNT_POOL` of 3 accounts (`user_bot_A/B/C`). Only the
  `bot_swarm` group draws authors from this pool via `random.choice()`
  (with replacement, not round-robin); every other group (`lazy_bot`,
  `coincidental`, `normal`) keeps Phase 3's one-unique-author-per-post
  behavior unchanged. `compute_author_diversity()` itself was reused
  as-is from Phase 3 — no logic in the metric was touched.
- Added a per-cluster author-breakdown print (raw counts per account)
  alongside the existing density/diversity summary, so the distribution
  behind the ratio is visible, not just the final number.

## Design decisions and reasoning
- **`random.choice()` with replacement, not round-robin.** A perfectly
  even round-robin split (A,B,A,B,...) is an unrealistically clean
  pattern that would make the diversity signal look better than it
  would against a real, uneven bot ring where one account often does
  more of the posting than others. Random draw risks (and produces)
  an uneven split, which is a more honest test.
- **Only the `bot_swarm` group's author-generation logic changed.**
  Every other group kept Phase 3's `f"user_{idx:03d}"` (one unique
  author per post), isolating author diversity as the single variable
  under test — same discipline Phase 3 used to isolate timing.
- **`compute_author_diversity()` was not modified.** The goal was to
  validate the existing metric against a new scenario it was designed
  for, not to change the metric itself.

## Results
Real run output (`random.seed(42)`, 3-account pool):

| Cluster | Posts | Density (posts/sec) | Author diversity | Author breakdown |
|---|---|---|---|---|
| 0 (bot swarm) | 7 | 0.0123 | **0.29** | `user_bot_A: 4, user_bot_C: 3` |
| 1 (coincidental) | 4 | ~0.0000 | **1.00** | 4 distinct users, 1 post each |

## Key findings
1. **Diversity cleanly separated the two clusters** (0.29 vs 1.00) — a
   large, unambiguous gap, not a borderline call like Phase 1's cosine
   similarity (0.65 vs 0.60).
2. **The 3-account pool was not fully exercised.** `random.choice()`
   under `seed(42)` never drew `user_bot_B` across the 7 posts — the
   swarm cluster only actually used 2 of the 3 available accounts. This
   run therefore validated "2 accounts sharing 7 posts," not the full
   3-account scenario as designed. Not a bug — a reminder that a single
   seeded run of a small sample doesn't guarantee full coverage of the
   intended scenario, and should be named honestly rather than glossed
   over.
3. **Diversity alone cannot distinguish intent.** A low diversity score
   only says "few accounts responsible for many posts" — it cannot tell
   "a small bot ring" apart from "two real friends who happen to agree
   with each other." That distinction requires a second signal.
4. **Density (Phase 3) and diversity (Phase 4) told a consistent story
   on the same data**: the bot swarm scored high-density + low-diversity;
   the coincidental cluster scored low-density + high-diversity. Neither
   signal alone is proof, but agreement between the two is meaningfully
   stronger evidence than either alone.

## Conclusion
**The author-diversity metric works as intended in isolation** — it
correctly produced a large, unambiguous gap between a low-diversity bot
swarm and a high-diversity coincidental cluster, mirroring Phase 3's
clean separation on the timing signal. But diversity is still only a
*necessary*, not *sufficient*, signal on its own (same caveat Phase 2
raised about clustering, and Phase 3 raised about density) — it must be
combined with density before the "Coordinated Swarm" decision rule
(Module D) can be considered evidence-based. That combination has not
yet been built.

## Next
Phase 5 — two threads to pick up:
1. Test author diversity against the **messier, more realistic**
   scenario deferred today: a bot pool where the total number of
   accounts and the repetition pattern vary more (e.g. more accounts
   in the pool, uneven usage across a full re-run or multiple seeds) to
   confirm the 0.29-style separation holds beyond one lucky seed.
2. Begin designing the actual **combined "Coordinated Swarm" decision
   rule** for Module D: how `compute_cluster_density()`,
   `compute_author_diversity()`, and `ClusterMembers.similarity_score`
   combine into a single flag, and the *relative* (non-fixed-threshold)
   density comparison flagged as unimplemented since Phase 3.
