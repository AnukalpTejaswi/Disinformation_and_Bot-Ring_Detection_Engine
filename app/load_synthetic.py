import pandas as pd
import random
from sqlalchemy import func

from app.cleaning import clean_text
from app.database import SessionLocal
from app.models import DataSource, PostGroundTruth, RawPost
from app.synthetic import SEEDS, make_group_authors, make_group_timestamps

HOUR = 3600
df = pd.read_csv("synthetic_data/synthetic_texts.csv")

db = SessionLocal()

if db.query(PostGroundTruth).filter(PostGroundTruth.group_name == "ring").count() > 0:
    raise SystemExit("ring already loaded, refusing to load twice")

span_start, span_end = db.query(
    func.min(RawPost.published_at), func.max(RawPost.published_at)
).one()
source_id = (
    db.query(DataSource.id)
    .filter(DataSource.platform_name == "WELFake_Replay")
    .scalar()
)
SPAN = int((span_end - span_start).total_seconds())


def ids(start, count):
    return [f"user_{start + i}" for i in range(count)]

ring_weights = [1 / r for r in range(1, 9)]
plans = {
    "ring": dict(
        window=2 * HOUR, time_seed="ring_time",
        authors=make_group_authors(50, ids(90001, 8), ring_weights, SEEDS["ring_author"]),
    ),
    "coincidental": dict(
        window=SPAN, time_seed="coin_time",
        authors=make_group_authors(20, ids(91001, 20), [1] * 20, SEEDS["coin_author"]),
    ),
    "busy_organic": dict(
        window=3 * HOUR, time_seed="busy_time",
        authors=make_group_authors(30, ids(92001, 25), [1] * 25, SEEDS["busy_author"]),
    ),
    "heavy_poster": dict(
        window=3 * HOUR, time_seed="heavy_time",
        authors=["user_93002" if v in (20, 23) else "user_93001" for v in range(1, 26)],
    ),
}

posts, truths = [], []
for group, plan in plans.items():
    sub = df[df.group_name == group].sort_values("variant_id")
    times = make_group_timestamps(
        len(sub), plan["window"], span_start, span_end, SEEDS[plan["time_seed"]]
    )
    random.Random(SEEDS[plan["time_seed"]] + 1).shuffle(times)
    for text, author, ts in zip(sub["text"], plan["authors"], times):
        posts.append(RawPost(
            source_id=source_id,
            external_author_id=author,
            raw_content=text,
            cleaned_content=clean_text(text),
            published_at=ts,
        ))
        truths.append(group)

db.add_all(posts)
db.flush()
for post, group in zip(posts, truths):
    db.add(PostGroundTruth(post_id=post.id, group_name=group, welfake_label=None))
db.commit()
db.close()
print(f"loaded {len(posts)} posts")