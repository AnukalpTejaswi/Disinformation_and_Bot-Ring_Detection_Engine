from sqlalchemy import func, select
from app.database import SessionLocal  # use your sessionmaker's actual name if different
from app.models import RawPost, PostGroundTruth, PostEmbedding

with SessionLocal() as db:
    for model in (RawPost, PostGroundTruth, PostEmbedding):
        n = db.scalar(select(func.count()).select_from(model))
        print(f"{model.__tablename__}: {n}")

    print("\nPosts per group:")
    rows = db.execute(
        select(PostGroundTruth.group_name, func.count())
        .group_by(PostGroundTruth.group_name)
    ).all()
    for name, n in rows:
        print(f"  {name}: {n}")