# Phase 11 — Week 1, Day 3: DataSources Seed, UNIQUE Constraint, Text Cleaner

**Goal:** Start Module A: seed the parent table for RawPosts and build a
cleaning function that turns raw_content into cleaned_content.

## What was done
- `app/seed_data_sources.py`: idempotent seed (checks for an existing
  row first) inserting one DataSource, `WELFake_Replay`, with the CSV
  path in `api_endpoint`.
- Added `unique=True` to `DataSource.platform_name`. `create_all()`
  skips existing tables, so the schema was reset with a temporary
  `reset_db.py` (drop_all + create_all). This was safe only because all
  tables were empty. Verified with a throwaway test: a duplicate insert
  raised IntegrityError wrapping `UniqueViolation`.
- `app/cleaning.py`: `clean_text()` handles HTML entities, CDATA blocks,
  bare CDATA openers, `<script>`/`<style>` blocks, tags, URLs, and
  whitespace.

## Key concepts learned
- FK violation (`ForeignKeyViolation`) vs unique violation
  (`UniqueViolation`): both surface as SQLAlchemy `IntegrityError`; the
  inner `e.orig` tells them apart.
- A Python-side "exists?" check is a courtesy; only a DB constraint is
  safe against concurrent inserts. API should catch IntegrityError,
  rollback, and return 409.
- Alembic = migration tool for changing an existing schema without
  dropping data. Not adopted (time budget); dropping was cheap now and
  expensive once RawPosts is populated.

## Design decisions
1. **No stop-word removal.** Removing "not" flips a claim's meaning
   ("election was not stolen" -> "election stolen"), which is fatal for
   narrative detection. Capitalization and punctuation are also kept
   (style signal; Phase 10 showed embeddings already conflate style).
2. **Measure before adding rules.** Counts on 72,095 rows: URLs 4,529
   (~6.3%), tags 204, `&gt;` 96, `&amp;` 24, `&lt;` 3, `&nbsp;` 1,
   CDATA 140, `<script` 2.
3. **No "unescape until stable" loop.** Double-encoding is negligible
   (`&amp;` in only 24 posts). The specific double-encoding regex check
   was not run.
4. **Pattern order: large/specific before small/generic** (whole CDATA
   block -> bare opener -> script/style -> tags -> URLs -> whitespace).
   Swapping block and opener leaves the JS body and `]]>` behind.
5. **Replace removals with a space, not ""**, so words never glue.
6. `TAG_PATTERN` changed to `<[^<>]+>` to stop greedy overruns.

## Issue found and fixed
First cleaner left `CDATA` in 64 of 140 posts. Cause: unclosed openers
(`// < ![CDATA[ // < ![CDATA[ ...`) with no `]]>`, so the block pattern
never matched. Fix: allow spacing in the opener and add a bare-opener
pattern. Re-check: `CDATA left: 0`.

## Known limitations (for the write-up)
- JavaScript body following an unclosed opener remains in ~64 posts
  (~0.09%). No safe rule found for where the code ends.
- Source-data quirks not caused by the cleaner: words glued together
  (`thatthey`) and missing apostrophes (`doesn t`).
- `raw_content` is preserved, so cleaner bugs can be fixed by re-running.

## Next
1. Design synthetic `external_author_id` and `published_at` (which posts
   form the bot ring, how realistic, without cheating the evaluation).
2. Bulk-load ~1,000 rows into RawPosts, then scale up.