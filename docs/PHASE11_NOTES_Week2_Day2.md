# Phase 11 - Week 2, Day 2: DBSCAN Sweep + pgvector KNN Benchmark

**Goal:** Choose DBSCAN parameters on real embeddings (1,125 posts) and
compare exact vs HNSW cosine search.

## What was run
- `app/dbscan_sweep.py`: eps 0.20-0.70, min_samples 3/4/5 (results/dbscan_sweep.csv)
- `app/knn_benchmark.py`: 100 queries, k=5

## DBSCAN findings (recall / purity of each group's main cluster)
| eps, min | clusters | ring | coinc. | busy | heavy | background clustered |
|---|---|---|---|---|---|---|
| 0.40, 4 | 23 | 1.00/1.00 | 0.00 | 0.17/1.00 | 0.32/1.00 | 34% |
| 0.45, 4 | 11 | 1.00/1.00 | 0.20/1.00 | 0.43/1.00 | 0.48/1.00 | 53% |
| 0.50, 4 | 8 | 1.00/1.00 | 0.70/0.02 | 0.83/0.03 | 0.92/0.03 | 71% |
| 0.60, 4 | 2 | 1.00/0.05 | 1.00/0.02 | 1.00/0.03 | 1.00/0.02 | 92% |

1. The ring is fully recovered in a pure cluster from eps 0.25 to 0.50.
2. At eps 0.50 the decoys merge into a large mixed cluster; at 0.60 the
   ring is swallowed too.
3. Earlier prediction (eps 0.4 clusters the ring only) was wrong: busy and
   heavy partly cluster, and about a third of the background does.

## Decision: eps=0.45, min_samples=4
Each of the four groups has a pure main cluster, so all can reach
classify_cluster(). Caveats:
- Narrow window: at min_samples=3 the coincidental group already merges
  into background, and at eps 0.50 the decoys do.
- Only part of each decoy is clustered (coinc. 4/20, busy 13/30,
  heavy 12/25). The coincidental test is weak.
- Chosen using ground truth, so this is tuning on the evaluation data.
- Over half the background is clustered; classify_cluster() must pass
  those clusters. Their sizes have not been inspected.

## KNN benchmark
| Method | median ms | p95 ms |
|---|---|---|
| exact | 0.92 | 1.95 |
| HNSW (m=16, ef_construction=64) | 1.02 | 1.52 |

recall@5 = 0.994, index build 0.55 s. No clear speed gain at 1,125
vectors (single run). Retest at larger sizes. IVFFlat not compared.

## Next
Detection pipeline: DBSCAN at the settings above, then classify_cluster().
