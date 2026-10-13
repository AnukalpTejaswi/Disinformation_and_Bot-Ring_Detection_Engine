from collections import Counter

from sqlalchemy import func

from app.database import SessionLocal
from app.models import RawPost
from app.synthetic import SEEDS, make_group_authors, make_group_timestamps

db = SessionLocal()
span_start, span_end = db.query(
    func.min(RawPost.published_at), func.max(RawPost.published_at)
).one()
db.close()
print("background span:", span_start, "->", span_end)

HOUR = 3600
SPAN = int((span_end - span_start).total_seconds())
plans = [("ring", 50, 2 * HOUR, "ring_time"),
         ("coincidental", 20, SPAN, "coin_time"),
         ("busy_organic", 30, 3 * HOUR, "busy_time"),
         ("heavy_poster", 25, 3 * HOUR, "heavy_time")]

for name, n, window, seed_key in plans:
    ts = make_group_timestamps(n, window, span_start, span_end, SEEDS[seed_key])
    print(f"{name:13s} {ts[0]} -> {ts[-1]}  (span {ts[-1] - ts[0]})")

ring_accounts = [f"r{i}" for i in range(1, 9)]
ring_weights = [1 / rank for rank in range(1, 9)]
ring_authors = make_group_authors(50, ring_accounts, ring_weights, SEEDS["ring_author"])
print("ring authors:", sorted(Counter(ring_authors).items()))

busy_accounts = [f"b{i}" for i in range(25)]
busy_authors = make_group_authors(30, busy_accounts, [1] * 25, SEEDS["busy_author"])
print("busy distinct authors:", len(set(busy_authors)))