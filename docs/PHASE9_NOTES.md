# Phase 9 — Sandbox: Baseline-Floor Fix for validate_candidate_groups

**Goal:** Fix the concrete bug Phase 8 flagged but did not implement — the
relative-ratio validation in `validate_candidate_groups()` can be fooled by
a near-zero `baseline_sim`, letting `lazy_bot` incorrectly confirm as a
candidate group (`ratio=5.97`) when it should stay excluded per Phase 2's
original finding.

## Environment constraint (carried over from Phase 8, unchanged)
This sandbox still cannot reach `huggingface.co`, so `all-MiniLM-L6-v2`
could not be run here either. Today's work was therefore split:
1. Fix + verify the logic bug here, against Phase 8's existing TF-IDF numbers.
2. Re-running with real sentence-transformer embeddings is deferred to
   outside this sandbox (action item below) — same split Phase 8 proposed.

## What was built
- `09_baseline_floor_fix.py` — copy of `08_candidate_groups_real_test.py`
  with one function changed: `validate_candidate_groups()` now accepts a
  `baseline_floor` parameter (default `0.05`). The floor is applied only
  at the point of division (`max(baseline_sim_raw, baseline_floor)`), not
  to `group_sim` and not as an outright rejection of low-baseline groups.
  `baseline_sim_raw` (unclamped) is still reported alongside a
  `baseline_floor_applied` flag, so the clamp's effect stays visible
  rather than silently hidden inside the ratio.
- No changes to `find_mutual_pairs`, `find_candidate_groups`,
  `compute_avg_similarity`, or the dataset/noise-pool setup — isolating
  the one thing under test, same discipline as every prior phase.

## Design decision: floor, not rejection
A low `baseline_sim` can happen legitimately (a large, genuinely diverse
noise pool has low average similarity by nature) — rejecting on that alone
would throw away real signal. The actual problem is narrower: a *small*
denominator makes the *ratio* unstable, not the small baseline itself.
Clamping the denominator keeps every group's ratio comparable while
preventing a noise-level baseline from producing an artificially large
ratio — analogous to why "1 cent to 6 cents" shouldn't be reported as a
trustworthy 500% change.

## Results (same TF-IDF+SVD data as Phase 8, for direct comparison)

| Candidate group | Phase 8 ratio | Phase 8 confirmed | Phase 9 ratio | Phase 9 confirmed |
|---|---|---|---|---|
| A — normal + quiet_small_group (6 pts) | 3.47 | True | 1.596 | True |
| B — lazy_bot + normal (4 pts) | 5.97 | **True (wrong)** | 1.424 | **False (correct)** |

## Key findings
1. **The fix resolved the exact bug it was built for.** `lazy_bot`'s
   inflated ratio (5.97, driven by a baseline of ~0.0119) drops to 1.424
   once the baseline is floored at 0.05 — correctly falling below
   `min_ratio=1.5` and flipping to `confirmed=False`, matching Phase
   2/6/7's standing prediction.
2. **Group A's confirmation survived, but got noticeably less confident.**
   Its ratio dropped from 3.47 to 1.596 — still above threshold, but now
   sitting close to the 1.5 cutoff rather than comfortably above it. Not a
   bug: the floor (0.05 vs. raw 0.023) is doing real clamping work here
   too, it just didn't flip the verdict this time. Flagged honestly since
   this makes group A's result more threshold-sensitive than Phase 8's
   number implied.
3. **The underlying embedding-quality problem from Phase 8 is untouched.**
   `quiet_small_group` still doesn't isolate as its own clean 3-point
   group under TF-IDF — it merges with `normal` into group A. The floor
   fixed ratio *instability*, not weak semantic signal. These are
   different problems and this phase only addressed the first.
4. **`baseline_floor=0.05` is a reasoned starting point, not a calibrated
   constant** — chosen by eyeballing Phase 8's raw baseline values
   (~0.01–0.02, clearly noise-level) against Group A's healthier baseline
   (~0.02–0.03 range too, notably). Same "tunable, not final" status as
   every threshold since Phase 5's `THRESHOLDS` dict.

## Open questions / not yet resolved
1. **Real-embedding re-run still hasn't happened.** This was Phase 8's
   top open item and remains Phase 9's top open item — TF-IDF numbers
   can validate pipeline *logic* (as they did today) but cannot validate
   Phase 6/7's original semantic predictions.
2. **Group A's ratio (1.596) is now close enough to the 1.5 threshold**
   that it's worth specifically re-checking under real embeddings — a
   confirmation that only barely clears the bar is a different confidence
   level than Phase 8's original 3.47 suggested.
3. `baseline_floor=0.05` has not been tested against a wider range of
   pool sizes/compositions — only against this one 13-point noise pool.

## Next
Phase 9 (continued) — outside this sandbox:
1. Swap the TF-IDF+SVD block in `09_baseline_floor_fix.py` for real
   `SentenceTransformer("all-MiniLM-L6-v2")` embeddings (same model as
   Phase 1) and re-run the full pipeline unchanged.
2. Confirm `quiet_small_group` → `confirmed=True` (recovers the DBSCAN
   false negative from Phase 5/6) under real embeddings.
3. Confirm `lazy_bot` → `confirmed=False` holds under real embeddings too
   — now checking whether real embeddings *and* the floor fix agree, not
   just the floor fix alone.
4. If both hold, close out Phase 7/8/9's open items and begin wiring
   `find_candidate_groups()` + `classify_cluster()` (Phase 5) into a
   single Module D decision path, as originally planned for "after"
   Phase 9.
   