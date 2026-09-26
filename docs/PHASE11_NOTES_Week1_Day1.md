# Phase 11 — Week 1, Day 1: WELFake Dataset Validation

**Goal:** Confirm the WELFake CSV (downloaded per PHASE11_PLAN.md) loads
cleanly and matches its documented shape/columns *before* building any
ingestion code around it — per PHASE11_PLAN.md's Week 1 Step 1.

## What was done
- Repo reorganized ahead of real-system work: `01-09_*.py` moved into
  `sandbox/`, `data/` created and added to `.gitignore` (dataset not
  committed — too large, and reproducible from the Kaggle link), root
  `README.md` written with setup + dataset instructions.
- Loaded `data/raw/WELFake_Dataset.csv` with `pandas` and inspected shape,
  columns, and sample rows.

## Findings

1. **Filename mismatch caught early.** The actual extracted file is
   `WELFake_Dataset.csv`, not `WELFake.csv` as originally assumed in the
   plan/README — fixed by checking the real filename on disk rather than
   guessing from the Kaggle page. README and code both now use the
   correct name.

2. **Shape: (72134, 4)** — row count matches Kaggle's documented
   ~72,134 exactly, confirming the CSV parsed without silent corruption
   (no broken row boundaries from unescaped commas, etc.).

3. **Extra column found and explained.** Columns were
   `['Unnamed: 0', 'title', 'text', 'label']` — one more than the
   3 documented (`title`, `text`, `label`). `Unnamed: 0` contained
   sequential integers matching row position — a leftover pandas index
   column from however the CSV was originally exported (likely
   `to_csv()` without `index=False`). Dropped via
   `df.drop(columns=["Unnamed: 0"])`.

4. **Missing values found asymmetrically.**
   - `title`: has `NaN`s (e.g. row 1) — **kept**, since `title` is not
     used anywhere in the embedding/clustering pipeline (Module B only
     consumes `text`).
   - `text`: 39 rows had missing values — **dropped** via
     `df.dropna(subset=["text"])`, since a missing `text` field can't be
     embedded at all and 39/72,134 (~0.05%) is negligible data loss.
   - Final shape after cleaning: **(72095, 3)**.

5. **Label polarity confirmed via source docs, not assumed.**
   `label`: **0 = real, 1 = fake** (confirmed against the original
   WELFake dataset description/paper — this is the reverse of the
   intuitive guess that `1 = fake`, so worth having explicitly checked).
   Post-cleaning counts: 37,067 fake / 35,028 real — consistent with
   the dataset's official 37,106/35,028 split (small difference from the
   39 dropped rows).

## Design decision: how `label` will be used
`label` is **not** an input to DBSCAN or to `classify_cluster()` (Phase 5)
— the detection pipeline stays unsupervised, exactly as validated in
Phases 1–5. `label` will instead be used **after** clustering, as an
external validation signal: checking what fraction of posts inside a
cluster flagged as a "swarm" are actually labeled fake. High fake-fraction
in flagged clusters = supporting evidence the pipeline is finding real
disinformation patterns, not just generic topical density.

## Environment notes
- `pandas` was not yet installed in the venv — installed via
  `pip install pandas` (pulled in `numpy`, `python-dateutil`, `six`,
  `tzdata` as dependencies). `requirements.txt` should be regenerated
  (`pip freeze > requirements.txt`) to capture this.

## Next
Week 1, Step 2 (per PHASE11_PLAN.md): set up PostgreSQL locally, install
and enable the `pgvector` extension, then scaffold a minimal FastAPI app
(`app/main.py` with a `/health` route) before creating the real database
schema.
