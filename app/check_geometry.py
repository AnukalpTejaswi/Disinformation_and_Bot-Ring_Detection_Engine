import numpy as np
from sqlalchemy import select
from app.database import SessionLocal
from app.models import PostEmbedding, PostGroundTruth

with SessionLocal() as db:
    rows = db.execute(
        select(PostEmbedding.post_id, PostEmbedding.embedding, PostGroundTruth.group_name)
        .join(PostGroundTruth, PostGroundTruth.post_id == PostEmbedding.post_id)
        .order_by(PostEmbedding.post_id)
    ).all()

X = np.vstack([np.asarray(r.embedding) for r in rows])   # shape (1125, 384)
groups = np.array([r.group_name for r in rows])
names = ["ring", "coincidental", "busy_organic", "heavy_poster", "background"]
print("X shape:", X.shape)

def mean_sim(A, B, same):
    S = A @ B.T                      # all cosine similarities (vectors are unit length)
    if same:                         # within one group: ignore each post vs itself
        iu = np.triu_indices(len(A), k=1)
        return S[iu].mean()
    return S.mean()

print("\nMean cosine similarity (diagonal = within-group)")
print(" " * 14 + "".join(f"{n[:12]:>14s}" for n in names))
for a in names:
    A = X[groups == a]
    row = [mean_sim(A, X[groups == b], a == b) for b in names]
    print(f"{a:>14s}" + "".join(f"{v:14.3f}" for v in row))

K = 5
S = X @ X.T
np.fill_diagonal(S, -1)              # a post must not be its own neighbor
nn = np.argsort(-S, axis=1)[:, :K]   # indices of the K most similar posts per row

print(f"\nOf each synthetic post's {K} nearest neighbors, share in the same group:")
for g in names[:4]:
    idx = np.where(groups == g)[0]
    purity = np.mean([(groups[nn[i]] == g).mean() for i in idx])
    print(f"{g:>14s}: {purity:.2f}")