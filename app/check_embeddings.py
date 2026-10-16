from sqlalchemy import text
from app.database import SessionLocal

with SessionLocal() as db:
    print(db.execute(text("SELECT COUNT(*) FROM post_embeddings")).scalar())
    print(db.execute(text("SELECT DISTINCT vector_dims(embedding) FROM post_embeddings")).all())
    print(db.execute(text("SELECT DISTINCT model_version FROM post_embeddings")).all())
    print(db.execute(text(
        "SELECT MIN(vector_norm(embedding)), MAX(vector_norm(embedding)) FROM post_embeddings"
    )).all())