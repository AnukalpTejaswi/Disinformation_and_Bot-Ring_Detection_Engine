# Disinformation & Bot-Ring Detection Engine

A final year project that detects coordinated, AI-rewritten disinformation
campaigns by matching **meaning**, not keywords — using semantic vector
embeddings, density-based clustering, and author/timing heuristics to flag
synchronized bot swarms that evade traditional text-matching filters.

## Problem

Legacy moderation systems catch copy-pasted spam but fail against bot
networks that use LLMs to reword the same narrative in many different ways.
This project shifts detection from keyword-matching to semantic
vector-matching, so posts that *mean* the same thing get flagged even when
no two posts share a sentence.

## How it works (high level)

1. **Ingest** text from a data source (see Dataset below).
2. **Embed** each post into a 384-dimensional vector using
   `all-MiniLM-L6-v2` (Sentence-Transformers).
3. **Cluster** embeddings with DBSCAN (cosine distance) to group posts that
   are semantically similar.
4. **Classify** each cluster using a combined density + author-diversity +
   similarity decision rule (`classify_cluster()`) to separate real
   coordinated bot swarms from coincidental agreement among unrelated
   people.
5. **Store & surface** confirmed swarms in PostgreSQL (with `pgvector`) and
   display them on a dashboard.

The detection logic above was validated in a series of sandbox experiments
before any of the real system was built — see `docs/PHASE1_NOTES.md`
through `docs/PHASE10_NOTES.md` for the full reasoning, findings, and
design decisions behind each piece (why DBSCAN over pairwise similarity,
why relative density over fixed thresholds, why author diversity alone
isn't sufficient, etc.).

## Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI (Python) |
| Database | PostgreSQL + `pgvector` |
| ML / NLP | Sentence-Transformers (`all-MiniLM-L6-v2`), scikit-learn (DBSCAN) |
| Frontend | React.js + Tailwind CSS, D3.js/Vis.js for graph visualization |
| Task queue | Celery + Redis |
| Auth | JWT |

Full architecture, schema, and module breakdown: see
`docs/Final_Year_Project_Giode.docx` and `docs/PHASE11_PLAN.md`.

## Repo structure

```
├── app/          # the real system (FastAPI, DB models, pipeline) — in progress
├── sandbox/      # standalone validation scripts (Phases 1-10, not part of the live app)
├── docs/         # phase notes, execution plan, and original project doc
├── data/         # gitignored — see Dataset section below
└── requirements.txt
```

## Dataset

This project uses the Kaggle **"Fake News Classification" (WELFake)**
dataset (~72,134 rows; columns: `title`, `text`, `label`).

The dataset is **not included in this repo** (too large for git, and
easily re-downloadable). To set it up locally:

1. Download it from:
   https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
2. Place the extracted CSV at:
   ```
   data/raw/WELFake.csv
   ```
   (create the `data/raw/` folder if it doesn't exist — it's gitignored,
   so it won't already be there after cloning)

Author IDs and timestamps are **not** present in the raw dataset and are
synthetically generated at ingestion time (see `docs/PHASE11_PLAN.md` for
why, and `docs/PHASE3_NOTES.md`/`PHASE4_NOTES.md` for how this approach was
validated on synthetic data first).

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd Disinformation_&_Bot-Ring_Detection_Engine

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset (see Dataset section above) and place it at
#    data/raw/WELFake.csv
```

## Project notes

Detailed phase-by-phase reasoning, experiments, and findings live in
`docs/`:
- `PHASE1_NOTES.md` – `PHASE10_NOTES.md`: sandbox validation of the
  detection logic (semantic similarity, clustering, swarm decision rule)
- `PHASE11_PLAN.md`: execution plan for building the real system