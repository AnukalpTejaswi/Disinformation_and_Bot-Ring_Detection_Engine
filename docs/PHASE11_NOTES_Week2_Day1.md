# Phase 11 — Week 2, Day 1: Embeddings + Geometry Check

**Goal:** Embed all 1,125 posts with all-MiniLM-L6-v2 into
post_embeddings and check how the four synthetic groups sit in
embedding space before any clustering.

## What was done
- `app/check_state.py`: confirmed 1,125 raw_posts / post_ground_truth,
  0 embeddings. Groups: ring 50, coincidental 20, busy_organic 30,
  heavy_poster 25, background 1000.
- `app/check_lengths.py`: token-length check against the 256-token cap.
- `app/encode_test.py`: 5-post test (shape, dtype, norms, similarity).
- `app/embed_all.py`: resumable batch embed (anti-join on
  post_embeddings), batch_size 64, normalized, model_version
  "all-MiniLM-L6-v2/seq256/norm".
- `app/check_embeddings.py`: in-database verification.
- `app/check_geometry.py`: group-vs-group mean similarity and
  nearest-neighbor purity.

## Results
Truncation (tokens, cap 256): background median 507, max 8103, 77.9%
truncated. All four synthetic groups 0% truncated (max 148).

Embedding: 1,125 vectors in 35.7 s (31.7 ms/post), CPU, batch 64,
encoding only (excludes DB write). DB checks: count 1125, dims 384,
one model_version, norms 0.99999991-1.00000013.

Mean cosine similarity (diagonal = within group):
| | ring | coinc. | busy | heavy | backgr. |
|---|---|---|---|---|---|
| ring | 0.770 | 0.060 | 0.114 | 0.063 | 0.048 |
| coincidental | 0.060 | 0.333 | 0.152 | 0.171 | 0.127 |
| busy_organic | 0.114 | 0.152 | 0.304 | 0.182 | 0.110 |
| heavy_poster | 0.063 | 0.171 | 0.182 | 0.378 | 0.125 |
| background | 0.048 | 0.127 | 0.110 | 0.125 | 0.171 |

5-NN same-group purity: ring 1.00, coincidental 0.76,
busy_organic 0.88, heavy_poster 0.93.

## Decisions
1. Keep the 256-token default. A lower cap would truncate ring posts
   (max 148 tokens). Recorded in model_version. Raw text is untouched,
   so re-embedding is cheap (~36 s).
2. Embed in one batch, resumable via anti-join.

## Findings
1. Ring is tight (0.770 within) and isolated (0.048-0.114 to others).
2. Decoys are far looser (0.30-0.38 within) but form recognizable
   neighborhoods (purity 0.76-0.93).
3. Mild style blend: decoy-decoy similarity (0.15-0.18) exceeds
   decoy-background (0.11-0.13). Mild, since background-background is
   0.171. Ring is not part of the blend.
4. Phase 2's eps=0.4 (similarity > 0.6) likely clusters the ring only.
   Decoy mean distances are 0.62-0.70, so the decoys that test
   classify_cluster() may be labeled noise.

## Known limitations (for the write-up)
- 77.9% of background articles are encoded from their opening 256
  tokens only; synthetic posts are encoded whole.
- Ring built from one source article; its isolation is partly topic.
- One-LLM style blend among decoys (mild).
- 31.7 ms/post is encoding only, on CPU.

## Next
1. eps / min_samples sweep for DBSCAN on real embeddings: which groups
   cluster, cluster purity, and whether decoys merge at looser eps.
2. Module C: pgvector HNSW index and cosine-distance KNN queries, with
   timings logged to performance_metrics.