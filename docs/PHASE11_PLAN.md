# Phase 11+ Execution Plan — Transition from Sandbox Validation to Real System

**Context for a new chat:** Phases 1-10 (see PHASE1-10_NOTES.md) validated
Module D's detection logic in isolation using synthetic sentences and,
in Phase 10, real `all-MiniLM-L6-v2` embeddings for the first time. That
validation work is DONE — Phase 11 onward builds the actual system
described in the original project doc (FastAPI + PostgreSQL/pgvector +
Celery/Redis + React), no more standalone sandbox test scripts.

## Timeline constraint (why this plan is lean)
Deadline: mid-November. ~8 weeks, ~6 hrs/week = ~48-51 total hours left
for Modules A-E, integration, benchmarking, AND write-up. Scope has been
deliberately cut from the original 16-week doc — see decisions below.

## Key decisions already made (do not re-litigate these in the new chat)
1. **Data source: Kaggle "Fake News Classification" (WELFake)**, not a
   live API. Reddit's public API now requires an approval process
   (policy change, Nov 2025) incompatible with the timeline — confirmed
   via web search, not assumption.
   Link: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
   Columns: title, text, label (real/fake). ~72,134 rows.
2. **No real author_id/timestamp in the dataset** — these will be
   synthetically generated, same discipline as Phases 3-4's controlled
   synthetic metadata, just applied to real text at scale instead of 29
   hand-written sentences.
3. **"Real-time" will be simulated, not live**: the static CSV gets
   replayed into Celery/Redis at a controlled rate (e.g. one batch every
   few seconds), so the ingestion/queueing architecture is genuinely
   real — only the text's origin is static. This is standard practice
   for demoing streaming systems without a live data source.
4. **Candidate-group recovery pipeline (Phases 6-10) is NOT going into
   the live system for v1.** It stays as documented, validated research
   in the write-up (a legitimate scope cut, not a hidden gap) —
   `classify_cluster()` (Phase 5) using density + diversity + similarity
   is the core Module D decision logic that DOES get wired in.
5. **Full Celery/Redis async queue and full JWT auth polish are
   "if time allows,"** not core path — a working synchronous or
   lightly-async pipeline that demonstrably works beats a
   half-finished fully-async one, given the hour budget.

## 8-week skeleton (rough — refine week-by-week as we go)

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Module A/C skeleton | FastAPI app running, PostgreSQL + pgvector extension active, real schema (Users, DataSources, RawPosts, PostEmbeddings, ThreatClusters, ClusterMembers, PerformanceMetrics) created from the original doc's spec |
| 2-3 | Module A + B | Script to load WELFake CSV, clean text, assign synthetic author_id/published_at, replay into a queue at controlled rate; embedding endpoint using the validated `all-MiniLM-L6-v2` pipeline, store into `PostEmbeddings` |
| 4-5 | Module C + D | DBSCAN over stored embeddings via pgvector similarity search; wire in Phase 5's `classify_cluster()` (density + diversity + similarity → swarm/review/pass) as the live decision path; write confirmed swarms to `ThreatClusters`/`ClusterMembers` |
| 6 | Module E | Minimal working dashboard — a table/list view of flagged clusters at minimum; D3/Vis.js graph view only if time allows |
| 7 | Integration + benchmarking | End-to-end run, log query times into `PerformanceMetrics`, fix integration bugs |
| 8 (mid-Nov) | Write-up + defense prep | Compile findings from Phases 1-11, architecture diagrams, benchmark results |

## Immediate next steps for the new chat (Phase 11, Week 1)
1. Confirm the WELFake CSV downloaded correctly (column names, row count,
   any encoding issues — check before building around it).
2. Set up PostgreSQL locally + install/enable the `pgvector` extension.
3. Scaffold a minimal FastAPI app (`main.py`, a `/health` route to
   confirm it runs).
4. Create the real database schema (SQLAlchemy models or raw SQL,
   student's preference) matching the original doc's table spec exactly.
5. THEN move to the WELFake ingestion + cleaning script (Module A).

## Carry-over facts the new chat should know
- Python venv already set up locally (Windows) with `sentence-transformers`
  and `torch` installed and working.
- Student is a beginner learning by doing — same mentoring rules apply:
  explain before/after each code chunk, one check-for-understanding
  question at a time, no large unexplained code dumps, examples for new
  concepts, help close out each session with updated PHASE_NOTES.md +
  git commands.
- All Phase 1-10 findings (embedding conflates topic/style, fixed
  thresholds don't generalize, relative ratios > fixed cutoffs, baseline
  contamination bug found and fixed) should inform Module D's real
  implementation, not be re-derived from scratch.
