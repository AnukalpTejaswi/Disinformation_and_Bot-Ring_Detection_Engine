from collections import Counter
from datetime import datetime
from app.synthetic import make_background_authors, make_background_timestamps

for s in (1.1, 0.85):
    authors = make_background_authors(1000, s=s)
    top_author, top_count = Counter(authors).most_common(1)[0]
    print(f"s={s}: {len(set(authors))} distinct authors, "
          f"top author {top_author} wrote {top_count / 10:.1f}% of posts")

t = sorted(make_background_timestamps(1000, datetime(2026, 9, 1)))
gaps = [(b - a).total_seconds() for a, b in zip(t, t[1:])]
print("average gap (min):", sum(gaps) / len(gaps) / 60)
print("longest gap (hours):", max(gaps) / 3600)

hours = Counter(int((x - t[0]).total_seconds() // 3600) for x in t)
print("busiest hour:", max(hours.values()), "posts")