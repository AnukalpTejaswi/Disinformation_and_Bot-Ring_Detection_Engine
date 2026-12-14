"""Week 2 (Module C): exact vs HNSW cosine KNN, timed and logged.

Run from the repo root:  python -m app.knn_benchmark
"""
import time

import numpy as np
from sqlalchemy import text

from app.database import engine

K = 5
N_QUERIES = 100
INDEX_NAME = "ix_post_embeddings_hnsw"

# <=> is pgvector's cosine DISTANCE (1 - cosine similarity).
KNN_SQL = text("""
    SELECT post_id FROM post_embeddings
    ORDER BY embedding <=> CAST(:q AS vector)
    LIMIT :k
""")


def run_queries(conn, queries):
    """Run every query; return (list of id sets, list of times in ms)."""
    results, times = [], []
    for q in queries:
        start = time.perf_counter()
        ids = conn.execute(KNN_SQL, {"q": q, "k": K}).scalars().all()
        times.append((time.perf_counter() - start) * 1000)
        results.append(set(ids))
    return results, times


def log_metrics(conn, query_type, times, total):
    conn.execute(text("""
        INSERT INTO performance_metrics
            (query_type, execution_time_ms, total_vectors_searched)
        VALUES (:t, :ms, :n)
    """), [{"t": query_type, "ms": round(ms, 3), "n": total} for ms in times])


def main():
    with engine.begin() as conn:
        total = conn.execute(text("SELECT count(*) FROM post_embeddings")).scalar()
        if total == 0:
            raise SystemExit("No embeddings found. Run app.embed_all first.")
        all_q = conn.execute(text(
            "SELECT embedding::text FROM post_embeddings ORDER BY post_id"
        )).scalars().all()
        rng = np.random.default_rng(42)
        picks = rng.choice(len(all_q), size=min(N_QUERIES, len(all_q)), replace=False)
        queries = [all_q[i] for i in picks]

        # 1. Exact search: without the index PostgreSQL compares every row.
        conn.execute(text(f"DROP INDEX IF EXISTS {INDEX_NAME}"))
        run_queries(conn, queries[:10])  # warm-up, not recorded
        exact, exact_ms = run_queries(conn, queries)

        # 2. Build the approximate index, using the cosine operator class.
        start = time.perf_counter()
        conn.execute(text(f"""
            CREATE INDEX {INDEX_NAME} ON post_embeddings
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """))
        build_s = time.perf_counter() - start

        # On a small table the planner may skip the index, so discourage that.
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(conn.execute(
            text("EXPLAIN " + KNN_SQL.text), {"q": queries[0], "k": K}
        ).scalars().all())
        if INDEX_NAME not in plan:
            raise SystemExit("HNSW index was not used:\n" + plan)
        run_queries(conn, queries[:10])
        approx, approx_ms = run_queries(conn, queries)

        log_metrics(conn, "knn_exact", exact_ms, total)
        log_metrics(conn, "knn_hnsw", approx_ms, total)

    # Recall: share of the true top-K that the approximate index also found.
    recall = np.mean([len(a & e) / len(e) for a, e in zip(approx, exact)])
    print(f"vectors={total} queries={len(queries)} k={K}")
    for name, ms in (("exact", exact_ms), ("hnsw", approx_ms)):
        print(f"{name:5s} median={np.median(ms):.2f} ms  p95={np.percentile(ms, 95):.2f} ms")
    print(f"recall@{K}={recall:.3f}  index build={build_s:.2f} s")


if __name__ == "__main__":
    main()
