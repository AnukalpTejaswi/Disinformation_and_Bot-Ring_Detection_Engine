# Phase 8 — Sandbox: Candidate-Group Pipeline End-to-End (Real Numbers)

**Goal:** Run Phase 7's candidate-recovery pipeline
(`find_mutual_pairs -> find_candidate_groups -> validate_candidate_groups`),
previously verified only against hand-worked toy pairs, against a real
noise pool for the first time — and check Phase 7's two open predictions:
`quiet_small_group` should confirm (recover the DBSCAN false negative from
Phase 5/6), `lazy_bot` should not (must not reopen the false-positive door
Phase 2 closed).

## Environment constraint (important, not a workaround)
This sandbox environment cannot reach `huggingface.co`, so
`all-MiniLM-L6-v2` could not be downloaded here. **TF-IDF + TruncatedSVD
(20 components)** was used as a stand-in embedding purely to exercise the
pipeline's *logic* against real computed numbers instead of hand-picked
ones. This is explicitly not the same semantic space as Phases 1–6 —
re-run `08_candidate_groups_real_test.py` locally with the real
sentence-transformers model before trusting these specific numbers for
the write-up.

## What was built
- `08_candidate_groups_real_test.py` — reconstructs the same 6-group,
  29-point structure used since Phase 6 (bot_swarm 8, lazy_bot 4,
  coincidental 4, normal 6, normal_busy 4, quiet_small_group 3).
  Restricts k-NN (k=3, cosine) to the **13-point noise pool**
  (lazy_bot + normal + quiet_small_group) only — mirroring the real
  production case of scanning what DBSCAN left as `label=-1`, not the
  full dataset.

## Results
| Candidate group | Members | group_sim | baseline_sim | ratio | confirmed |
|---|---|---|---|---|---|
| A | 3× normal + 3× quiet_small_group | 0.0798 | 0.0230 | 3.47 | **True** |
| B | 3× lazy_bot + 1× normal | 0.0712 | 0.0119 | 5.97 | **True** |

## Key findings
1. **Pipeline mechanics are validated end-to-end against real numbers.**
   `find_mutual_pairs`, connected-component merging, and the relative
   similarity-ratio check all ran correctly on computed (non-toy) data —
   this was today's actual scope, separate from whether the *predictions*
   held.
2. **Prediction did NOT hold with TF-IDF embeddings**, and the reason
   points at embedding quality, not pipeline logic:
   - TF-IDF only captures shared vocabulary, not paraphrased meaning, so
     unrelated `normal` posts got pulled into both candidate groups —
     `quiet_small_group` never isolated cleanly as its own 3-point group
     the way it did in Phase 6 with real sentence-transformer embeddings.
   - `lazy_bot` incorrectly confirmed (`ratio=5.97`), which Phase 6/7
     specifically predicted should NOT happen.
3. **The ratio metric is unstable near a zero baseline.** `baseline_sim`
   values here (~0.01–0.02) are tiny because TF-IDF/SVD vectors for
   unrelated sentences are close to orthogonal in this low-dimensional
   space — small absolute differences in `group_sim` produce large,
   overconfident ratios. Phase 6/7's real baseline (~0.22) was large
   enough to make the ratio trustworthy; this run's near-zero baseline
   was not.
4. **Concrete fix identified for `validate_candidate_groups`:** add a
   floor on `baseline_sim` (or a minimum absolute `group_sim`) before
   trusting the ratio, so a noisy near-zero denominator can't inflate an
   unsupported "confirmed" verdict. Not yet implemented — noted as the
   next action item.

## Design decisions and reasoning
- **Noise pool restricted to lazy_bot + normal + quiet_small_group**,
  excluding bot_swarm/coincidental/normal_busy (already clustered by
  DBSCAN per Phase 2/5) — matches the realistic production scenario
  where candidate-recovery only ever sees DBSCAN's leftovers.
- **TF-IDF chosen as the stand-in, not skipped entirely**, because
  testing pipeline mechanics against *some* real numbers is more honest
  than re-verifying toy pairs a second time — the tradeoff (weaker
  semantic signal) was accepted deliberately and is reported as a
  limitation, not hidden.

## Conclusion
The candidate-recovery pipeline is mechanically sound and now tested
against computed embeddings for the first time, but this run surfaced a
real, previously undocumented weakness: **the relative-ratio validation
step can be fooled by a near-zero baseline**, and **result quality is
bottlenecked by embedding quality**, not just algorithm design. Both are
genuine findings, not failures of the session.

## Open questions / not yet resolved
1. Re-run with the real `all-MiniLM-L6-v2` model (outside this sandbox)
   to confirm Phase 6/7's original predictions hold with production-grade
   embeddings, isolating today's TF-IDF-specific noise from the pipeline
   itself.
2. Add a baseline-similarity floor (or minimum absolute `group_sim`) to
   `validate_candidate_groups` to guard against the near-zero-denominator
   instability found here.
3. `min_similarity_ratio=1.5` and `baseline_samples` (used 20 here vs.
   Phase 7's default of 5) still not tuned/validated against real
   distributions — today used a higher sample count as a partial
   mitigation, not a fix, for baseline noise.

## Next
Phase 9 — re-run this exact script with the real sentence-transformers
model once outside this sandboxed environment; if `quiet_small_group`
confirms and `lazy_bot` does not under real embeddings, close out Phase
7/8's open items and begin wiring `find_candidate_groups` +
`classify_cluster()` together into a single Module D decision path.