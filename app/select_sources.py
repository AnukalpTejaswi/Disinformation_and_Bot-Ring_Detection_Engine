import pandas as pd

from app.cleaning import clean_text
from app.database import SessionLocal   
from app.models import DataSource, RawPost

db = SessionLocal()
csv_path = (
    db.query(DataSource.api_endpoint)
    .filter(DataSource.platform_name == "WELFake_Replay")
    .scalar()
)
already_loaded = {row[0] for row in db.query(RawPost.raw_content).all()}
db.close()

df = pd.read_csv(csv_path).drop(columns=["Unnamed: 0"]).dropna(subset=["text"])
df["cleaned"] = df["text"].apply(clean_text)
df["n_words"] = df["cleaned"].str.split().str.len()

eligible = df[
    (df["n_words"] >= 150)
    & (df["n_words"] <= 400)
    & (~df["text"].isin(already_loaded))
]
print(f"Eligible articles: {len(eligible)}")

picked = eligible.sample(n=4, random_state=2024)
picked["group_name"] = ["ring", "coincidental", "busy_organic", "heavy_poster"]

out = picked[["group_name", "label", "title", "cleaned", "n_words"]]
out = out.rename(columns={"label": "welfake_label", "cleaned": "text"})
out.index.name = "welfake_row"
out.to_csv("data/synthetic_sources.csv")

for row_id, r in out.iterrows():
    print(f"\n=== {r.group_name} | row {row_id} | label={r.welfake_label} | {r.n_words} words ===")
    print(r.title)
    print(r.text[:600], "...")