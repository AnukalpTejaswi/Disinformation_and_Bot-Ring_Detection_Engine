import time
from sqlalchemy import select
from sentence_transformers import SentenceTransformer
from app.database import SessionLocal
from app.models import RawPost, PostEmbedding

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_VERSION = "all-MiniLM-L6-v2/seq256/norm"
BATCH_SIZE = 64

with SessionLocal() as db:
    # Only posts with no row in post_embeddings yet
    rows = db.execute(
        select(RawPost.id, RawPost.cleaned_content)
        .outerjoin(PostEmbedding, PostEmbedding.post_id == RawPost.id)
        .where(PostEmbedding.id.is_(None))
        .order_by(RawPost.id)
    ).all()

    print(f"Posts to embed: {len(rows)}")
    if not rows:
        raise SystemExit("Nothing to do.")

    texts = [r.cleaned_content for r in rows]

    model = SentenceTransformer(MODEL_NAME)

    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    elapsed = time.perf_counter() - t0

    print(f"Encoded {len(texts)} posts in {elapsed:.1f}s "
          f"({elapsed / len(texts) * 1000:.1f} ms/post)")
    print("shape:", embeddings.shape)

    objects = [
        PostEmbedding(
            post_id=row.id,
            embedding=vec,
            model_version=MODEL_VERSION,
        )
        for row, vec in zip(rows, embeddings)
    ]
    db.add_all(objects)
    db.commit()
    print(f"Stored {len(objects)} embeddings.")