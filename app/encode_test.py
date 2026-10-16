import numpy as np
from sqlalchemy import select
from sentence_transformers import SentenceTransformer
from app.database import SessionLocal
from app.models import RawPost, PostGroundTruth

model = SentenceTransformer("all-MiniLM-L6-v2")

with SessionLocal() as db:
    rows = db.execute(
        select(RawPost.id, RawPost.cleaned_content, PostGroundTruth.group_name)
        .join(PostGroundTruth, PostGroundTruth.post_id == RawPost.id)
        .order_by(RawPost.id)
    ).all()

# Pick a small, mixed sample: 2 ring, 2 background, 1 heavy_poster
want = {"ring": 2, "background": 2, "heavy_poster": 1}
picked = []
for r in rows:
    if want.get(r.group_name, 0) > 0:
        picked.append(r)
        want[r.group_name] -= 1

texts = [r.cleaned_content for r in picked]
labels = [f"{r.group_name[:6]}-{r.id}" for r in picked]

emb = model.encode(texts, normalize_embeddings=True)

print("shape:", emb.shape)
print("dtype:", emb.dtype)
print("norms:", np.linalg.norm(emb, axis=1).round(4))

sim = emb @ emb.T
print("\ncosine similarity matrix")
print("          " + "  ".join(f"{l:>14s}" for l in labels))
for l, row in zip(labels, sim):
    print(f"{l:>10s}" + "  ".join(f"{v:14.3f}" for v in row))