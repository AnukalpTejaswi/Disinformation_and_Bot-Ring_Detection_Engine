# Phase 11 — Week 1, Day 2: pgvector Install, FastAPI Skeleton, Real Schema

**Goal:** Get PostgreSQL 18 + pgvector working locally, scaffold a minimal
FastAPI app, and create the real 7-table database schema from the original
project doc using SQLAlchemy — completing PHASE11_PLAN.md's Week 1 steps
2-4, before any WELFake ingestion code is written.

## What was done

### 1. pgvector installation (PostgreSQL 18, Windows)
- PostgreSQL 18.1 was already installed (EDB Windows installer, MSVC build).
- pgvector has no Windows package-manager install for PG18 — required
  compiling from source via Visual Studio Build Tools 2022 + `nmake`.
- Installed "Desktop development with C++" workload only (Build Tools,
  not full Visual Studio IDE) to keep the install lightweight.
- Non-default VS install location (`D:\Projects\Visual Studio`, due to
  low space on C:) meant the default "x64 Native Tools Command Prompt"
  shortcut failed (`vcvarsall.bat` not found — shortcut hardcodes the
  default C:\ path). Fixed by locating the real `vcvarsall.bat` path via
  "Copy as path" in File Explorer and calling it directly:
  `"D:\Projects\Visual Studio\VC\Auxiliary\Build\vcvarsall.bat" x64`
- Environment setup (`vcvarsall.bat`) and PATH changes (Git, once
  installed) are per-terminal-session only — do not persist across
  windows. Every new terminal needs `vcvarsall.bat x64` re-run before
  compiling.
- `nmake /F Makefile.win install` initially failed with "Access is
  denied" copying into `C:\Program Files\PostgreSQL\18\lib` — fixed by
  re-running from an Administrator-elevated terminal (`Program Files`
  is a protected system folder).
- `%TEMP%` resolved to a different path under the elevated admin
  terminal than under the normal user terminal (different security
  context) — fixed by `cd`-ing to the known absolute path instead of
  relying on `%TEMP%`.
- Final compile + install succeeded cleanly: `vector.dll`, `vector.control`,
  37 versioned upgrade SQL scripts, and header files all copied
  correctly into the PostgreSQL 18 install directories.

### 2. Database setup
- Created a **dedicated** database, `disinfo_db`, rather than using the
  default `postgres` database — keeps this project isolated from
  PostgreSQL's own internal database and any other projects on the
  same server.
- Confirmed `CREATE EXTENSION vector;` must be run **per-database**, not
  once server-wide — installing the extension's files (`nmake install`)
  only makes it *available* on the server; each database must opt in
  individually. Verified active in `disinfo_db` via
  `SELECT * FROM pg_extension WHERE extname='vector';` (version 0.8.2).

### 3. FastAPI skeleton
- Reused the existing project `venv` (already has `sentence-transformers`/
  `torch` from earlier sandbox phases) rather than creating a new
  environment, since the embedding pipeline will eventually be called
  from within FastAPI itself.
- Installed `fastapi` + `uvicorn`. Built `app/main.py` with a single
  `GET /health` route returning `{"status": "ok"}`.
- Ran via `uvicorn app.main:app --reload`; confirmed `200 OK` on
  `/health` (plus expected, harmless `404`s on `/` and `/favicon.ico`,
  which no route was ever defined for).

### 4. SQLAlchemy connection setup
- Installed `sqlalchemy`, `psycopg2-binary` (PostgreSQL driver), and the
  `pgvector` Python package (provides a `Vector` column type for
  SQLAlchemy models).
- Built `app/database.py`: `create_engine`, `sessionmaker`, and
  `declarative_base()` (`Base`), following the standard SQLAlchemy setup
  pattern.
- Moved the real DB credentials out of source code into a git-ignored
  `.env` file, with a committed `.env.example` template so a new
  collaborator knows the required shape without exposing the real
  password. Added `.env` to `.gitignore`.

### 5. Full schema built (`app/models.py`)
All 7 tables from the original project doc's schema spec were built as
SQLAlchemy model classes:
`User`, `DataSource`, `RawPost`, `PostEmbedding`, `ThreatCluster`,
`ClusterMember`, `PerformanceMetric`.

Key type choices:
- `UUID(as_uuid=True)` + `default=uuid.uuid4` for security-facing IDs
  (`Users.id`, `ThreatClusters.id`) — prevents ID-enumeration attacks
  and avoids leaking system scale (e.g. total user count) the way
  sequential integers would. `DataSources.id` stays a plain
  auto-incrementing `Integer` since it's an internal reference list
  never exposed to external users/URLs.
- `BigInteger` (not `Integer`) for high-volume tables (`RawPosts`,
  `ClusterMembers`, `PerformanceMetrics`) — WELFake alone is 72k+ rows.
- Native Python `enum.Enum` (inheriting `str`) mapped via SQLAlchemy's
  `Enum` type, for all constrained fields (`role`, `status`,
  `threat_level`).
- `pgvector.sqlalchemy.Vector(384)` for `PostEmbeddings.embedding` —
  the payoff of installing the pgvector Python package; lets
  SQLAlchemy models and later pgvector similarity queries integrate
  directly instead of raw SQL.
- `Numeric` (not `Float`) for `similarity_score` and
  `execution_time_ms` — avoids floating-point rounding error in numbers
  that will feed directly into the research paper's benchmark tables.
- `server_default=func.now()` (not Python-side `datetime.now()`) for
  every timestamp column — ensures one authoritative clock (PostgreSQL
  itself) stamps every row, regardless of which process/machine
  inserted it. Matters specifically because future Celery workers will
  write concurrently, and Phase 3's swarm-detection timing signal
  depends on timestamps being trustworthy and comparable across
  sources — inconsistent app-side clocks would silently corrupt that
  signal.
- Explicit `ForeignKey`s enforce referential integrity across
  `RawPosts` → `DataSources`, `PostEmbeddings` → `RawPosts`,
  `ClusterMembers` → `ThreatClusters` + `RawPosts` — PostgreSQL itself
  now rejects any insert referencing a non-existent row, rather than
  allowing silent orphaned references that could corrupt
  `classify_cluster()`'s downstream calculations.

### 6. Schema creation + verification
- Created `app/init_db.py` (`Base.metadata.create_all(bind=engine)`) to
  materialize all 7 tables in `disinfo_db`.

## Issue found and fixed: SQLAlchemy 2.1 default driver change
- `python -m app.init_db` initially failed with
  `ModuleNotFoundError: No module named 'psycopg'`, despite
  `psycopg2-binary` being correctly installed and verified via
  `pip show`.
- Root cause: **SQLAlchemy 2.1 changed its default PostgreSQL driver
  from `psycopg2` to `psycopg` (v3)** for plain `postgresql://` URLs —
  the first default-driver change in SQLAlchemy's history. A fresh
  `pip install sqlalchemy` pulled in 2.1, which silently expected the
  newer `psycopg` package instead of the `psycopg2-binary` that was
  actually installed.
- Fixed by making the driver explicit in `.env` rather than relying on
  an implicit default that just changed:
  `DATABASE_URL=postgresql+psycopg2://postgres:****@localhost:5432/disinfo_db`
- `python -m app.init_db` then completed successfully: "Tables created
  successfully."

## Next
Week 1, Step 5 (per PHASE11_PLAN.md): begin the WELFake ingestion +
cleaning script (Module A) — loading the validated CSV from Day 1 into
`RawPosts`, generating synthetic `external_author_id`/`published_at`
per PHASE11_PLAN's documented decision (no real author/timing data
exists in the WELFake dataset).