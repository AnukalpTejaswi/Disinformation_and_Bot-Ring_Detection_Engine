# Phase 1 — Sandbox: Semantic Similarity Validation

**Goal:** Validate the core assumption behind the Disinformation & Bot-Ring
Detection Engine — that semantic vector similarity can catch reworded
bot posts pushing the same narrative, where keyword matching would fail.

## What was built
- `01_vector_test.py` — loads `all-MiniLM-L6-v2`, encodes 9 test sentences
  into 384-dim embeddings, computes pairwise cosine similarity.

## Model choice
`all-MiniLM-L6-v2` chosen over larger models (e.g. `all-mpnet-base-v2`)
for two reasons relevant to a real-time system:
1. Fewer parameters (~22M vs ~110M) → faster encoding per post.
2. Smaller output vectors (384 vs 768 dims) → faster pgvector similarity
   search at scale, since every comparison is cheaper arithmetic.

## Key findings
| Pair | Description | Cosine Similarity |
|---|---|---|
| (3,4) | Clean bot pair — reworded election-fraud claim | **0.6457** |
| (5,6) | Coincidental pair — two strangers on gas prices | 0.6024 |
| (3,7) | Clean bot1 vs. lazy/vague reworded bot post | 0.2880 |
| (4,7) | Clean bot2 vs. lazy/vague reworded bot post | 0.4019 |

## Conclusion
Pairwise cosine similarity alone is **not sufficient** for detection:
- A genuine bot pair (0.65) and a purely coincidental pair (0.60) can be
  dangerously close in score — a naive fixed threshold risks false positives.
- A genuine bot post can score as low as 0.29–0.40 against its own
  narrative if poorly reworded — a naive fixed threshold risks false negatives.

**Implication:** Detection must rely on the *density* of many similar posts
across many accounts (DBSCAN clustering), not on any single pairwise score.
This directly motivates Module D (Clustering & Threat Logic) and justifies
why `eps` / `min_samples` in DBSCAN must be tuned empirically, not guessed.

## Next
Phase 2 — sandbox test of DBSCAN clustering on a larger synthetic dataset
mixing clean bot posts, lazy bot posts, coincidental posts, and normal posts.
