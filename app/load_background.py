from datetime import datetime

import pandas as pd

from app.cleaning import clean_text
from app.database import SessionLocal
from app.models import DataSource, RawPost, PostGroundTruth
from app.synthetic import make_background_authors, make_background_timestamps

N_ROWS = 1000
SEED = 42
START = datetime(2026, 9, 1)


def load_welfake(csv_path, n_rows, seed):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Unnamed: 0"])
    df = df.dropna(subset=["text"])
    return df.sample(n=n_rows, random_state=seed).reset_index(drop=True)


def main():
    db = SessionLocal()
    try:
        if db.query(RawPost).count() > 0:
            print("RawPosts is not empty, refusing to load again.")
            return

        source = db.query(DataSource).filter_by(platform_name="WELFake_Replay").one()
        df = load_welfake(source.api_endpoint, N_ROWS, SEED)

        authors = make_background_authors(len(df))
        times = make_background_timestamps(len(df), START)

        posts = []
        for i, row in df.iterrows():
            posts.append(RawPost(
                source_id=source.id,
                external_author_id=authors[i],
                raw_content=row["text"],
                cleaned_content=clean_text(row["text"]),
                post_url=None,
                published_at=times[i],
            ))
        db.add_all(posts)
        db.flush()

        truths = [
            PostGroundTruth(
                post_id=posts[i].id,
                group_name="background",
                welfake_label=int(df.loc[i, "label"]),
            )
            for i in range(len(posts))
        ]
        db.add_all(truths)
        db.commit()
        print(f"Loaded {len(posts)} background posts.")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()