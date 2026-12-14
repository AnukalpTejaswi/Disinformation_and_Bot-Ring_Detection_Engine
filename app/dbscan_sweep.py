"""Week 2: sweep DBSCAN eps / min_samples over the stored embeddings.

Run from the repo root:  python -m app.dbscan_sweep
"""
import csv
import json
import os
from collections import Counter

import numpy as np
from sklearn.cluster import DBSCAN
from sqlalchemy import text

from app.database import engine

EPS_VALUES = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
MIN_SAMPLES_VALUES = [3, 4, 5]
GROUPS = ["ring", "coincidental", "busy_organic", "heavy_poster", "background"]


def load_data():
    """Return (matrix of shape (n, 384), group names in the same order)."""
    sql = text("""
        SELECT e.embedding::text, g.group_name
        FROM post_embeddings e
        JOIN post_ground_truth g ON g.post_id = e.post_id
        ORDER BY e.post_id
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql).fetchall()
    X = np.array([json.loads(r[0]) for r in rows], dtype=np.float32)
    return X, np.array([r[1] for r in rows])


def evaluate(labels, groups):
    """Score one clustering. Ground truth is used here only, never to cluster."""
    result = {
        "clusters": len(set(labels.tolist()) - {-1}),
        "noise": int((labels == -1).sum()),
    }
    for name in GROUPS:
        own = labels[groups == name]
        clustered = own[own != -1]
        if name == "background" or len(clustered) == 0:
            # background: share clustered at all. Others: nothing clustered.
            result[f"{name}_recall"] = round(len(clustered) / max(len(own), 1), 2)
            result[f"{name}_purity"] = ""
            continue
        main_label, count = Counter(clustered.tolist()).most_common(1)[0]
        result[f"{name}_recall"] = round(count / len(own), 2)
        result[f"{name}_purity"] = round(count / int((labels == main_label).sum()), 2)
    return result


def main():
    X, groups = load_data()
    if len(X) == 0:
        raise SystemExit("No embeddings found. Run app.embed_all first.")
    print(f"Loaded {X.shape[0]} vectors of {X.shape[1]} dims")

    rows = []
    for min_samples in MIN_SAMPLES_VALUES:
        for eps in EPS_VALUES:
            labels = DBSCAN(eps=eps, min_samples=min_samples,
                            metric="cosine").fit_predict(X)
            row = {"eps": eps, "min_samples": min_samples, **evaluate(labels, groups)}
            rows.append(row)
            print(f"eps={eps:.2f} min={min_samples} clusters={row['clusters']:3d} "
                  f"noise={row['noise']:4d} | " + " ".join(
                      f"{g[:5]}={row[g + '_recall']}/{row[g + '_purity'] or '-'}"
                      for g in GROUPS))

    os.makedirs("results", exist_ok=True)
    with open("results/dbscan_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved results/dbscan_sweep.csv")


if __name__ == "__main__":
    main()
