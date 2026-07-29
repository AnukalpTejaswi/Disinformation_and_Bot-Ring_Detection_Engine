# Disinformation & Bot-Ring Detection Engine

A system for detecting coordinated, AI-driven bot networks that reword
the same disinformation narrative to evade traditional keyword-based
content moderation. Instead of matching exact text, this engine converts
posts into semantic vector embeddings and looks for dense clusters of
mathematically similar content across many accounts — catching
coordination even when no two posts share a single word.

## Problem
Legacy moderation relies on keyword/phrase matching. LLM-powered bot
rings can reword identical claims with completely different vocabulary,
slipping past these filters while pushing the same narrative at scale.

## Approach
1. Ingest text from live sources (Reddit/News APIs, datasets).
2. Convert each post into a 384-dim embedding (`all-MiniLM-L6-v2`).
3. Store embeddings in PostgreSQL + `pgvector`.
4. Use cosine similarity + DBSCAN clustering to detect dense groups of
   near-duplicate narratives — a signal of coordinated (not organic) activity.
5. Visualize flagged clusters on an interactive threat dashboard.

## Tech Stack
Python, FastAPI, PostgreSQL (pgvector), Sentence-Transformers,
scikit-learn (DBSCAN), Celery + Redis, React + D3.js/Vis.js.

## Project Structure
```
/docs/          - phase notes, findings, and design decisions (ADR-style)
01_vector_test.py  - Phase 1 sandbox: embedding + cosine similarity validation
```

## Progress Log
- **Phase 1 (complete):** Validated that semantic similarity separates
  reworded bot narratives from unrelated posts, and identified the
  limits of pairwise similarity alone. See `/docs/PHASE1_NOTES.md`.
- **Phase 2 (in progress):** DBSCAN clustering sandbox test.

## Status
Currently in the pre-build validation/sandbox stage (see Progress Log).
Full system build (FastAPI + PostgreSQL infrastructure) begins after
Phase 2 clustering assumptions are validated.
