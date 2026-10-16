import numpy as np
from sqlalchemy import select
from sentence_transformers import SentenceTransformer
from app.database import SessionLocal
from app.models import RawPost, PostGroundTruth

model = SentenceTransformer("all-MiniLM-L6-v2")
print("max_seq_length:", model.max_seq_length)

with SessionLocal() as db:
    rows = db.execute(
        select(RawPost.id, RawPost.cleaned_content, PostGroundTruth.group_name)
        .join(PostGroundTruth, PostGroundTruth.post_id == RawPost.id)
    ).all()

texts = [r.cleaned_content for r in rows]
groups = np.array([r.group_name for r in rows])

ids = model.tokenizer(texts, truncation=False)["input_ids"]
lengths = np.array([len(x) for x in ids])

for g in sorted(set(groups)):
    L = lengths[groups == g]
    over = (L > model.max_seq_length).mean() * 100
    print(f"{g:15s} n={len(L):4d} median={np.median(L):6.0f} "
          f"max={L.max():6d} truncated={over:5.1f}%")