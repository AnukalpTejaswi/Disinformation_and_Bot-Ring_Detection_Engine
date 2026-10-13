from pathlib import Path

import pandas as pd

FOLDER = Path("synthetic_data")
EXPECTED_COUNTS = {
    "ring": 50,
    "coincidental": 20,
    "busy_organic": 30,
    "heavy_poster": 25,
}

rows = []
for group, expected in EXPECTED_COUNTS.items():
    path = FOLDER / f"{group}.txt"
    if not path.exists():
        print(f"[skip] {group}: {path} not found yet")
        continue

    lines = path.read_text(encoding="utf-8-sig").splitlines()

    blank = [i + 1 for i, line in enumerate(lines) if not line.strip()]
    if blank:
        raise ValueError(f"{group}: blank lines at line numbers {blank}")
    if len(lines) != expected:
        raise ValueError(f"{group}: expected {expected} lines, found {len(lines)}")
    if len(set(lines)) != len(lines):
        raise ValueError(f"{group}: duplicate variants found")

    for variant_id, text in enumerate(lines, start=1):
        rows.append(
            {"group_name": group, "variant_id": variant_id, "text": text.strip()}
        )
    print(f"[ok]   {group}: {len(lines)} variants")

df = pd.DataFrame(rows)
df["n_words"] = df["text"].str.split().str.len()
df.drop(columns="n_words").to_csv(FOLDER / "synthetic_texts.csv", index=False)

print()
print(df.groupby("group_name")["n_words"].describe()[["count", "min", "50%", "max"]])