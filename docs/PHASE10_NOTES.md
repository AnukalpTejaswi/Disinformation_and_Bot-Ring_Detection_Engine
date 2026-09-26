# Phase 10 — Real Embeddings: First Run of the Full Pipeline on `all-MiniLM-L6-v2`

**Goal:** Close out the item every phase since Phase 8 had deferred — re-run
the candidate-group pipeline (`find_mutual_pairs -> find_candidate_groups ->
validate_candidate_groups`, with Phase 9's baseline-floor fix) using the
real `SentenceTransformer("all-MiniLM-L6-v2")` model instead of the Phase
8/9 TF-IDF+SVD stand-in, and check whether Phase 6/7's original predictions
(`quiet_small_group` confirms, `lazy_bot` does not) hold.

## Environment setup (new this phase)
Local Windows environment, outside the sandbox that blocked huggingface.co
access in Phases 8-9:
- `python -m venv venv` — isolated environment so dependencies don't
  collide with other projects and the setup is reproducible.
- `pip install sentence-transformers` (pulled in `torch` 2.13.0
  automatically as a dependency).
- Swapped the `TfidfVectorizer` + `TruncatedSVD` embedding block for
  `SentenceTransformer("all-MiniLM-L6-v2").encode(all_sentences)`,
  followed by the same `normalize()` call as before — isolating embedding
  quality as the only changed variable, nothing downstream touched.
- Output shape changed from TF-IDF's `(29, 20)` to `(29, 384)` — 384 is
  architecturally fixed by the model, and matches the `VECTOR(384)`
  column defined in the original schema back in Phase 1.

## Results

| Candidate group | Members | group_sim | baseline_sim_raw | ratio | confirmed |
|---|---|---|---|---|---|
| A | lazy_bot[0,1,2,3] + normal[9] | 0.3143 | 0.1178 | 2.668 | **True** |
| B | normal[4,5,6,8] + quiet_small_group[10,11,12] | 0.1525 | 0.1351 | 1.128 | **False** |

**Both of Phase 6/7's standing predictions were reversed:**
- `lazy_bot` confirmed as a candidate group (should have been excluded).
- `quiet_small_group` did NOT isolate as its own group — it merged with 4
  `normal` posts and failed to confirm (should have recovered as the
  DBSCAN false negative from Phase 5/6).

This is not a repeat of Phase 8's baseline-instability bug: `lazy_bot`'s
`baseline_sim_raw` here (0.1178) is nowhere near the near-zero values
(~0.01-0.02) that caused Phase 8's inflated ratios. Phase 9's floor fix is
not the issue — this is a genuine, structural result from real semantic
embeddings.

## Root cause (sentence-level inspection)

The four `lazy_bot` sentences are topically narrow (all about the election)
AND share a near-identical hedging template ("felt off," "seems kind of
shady," "seemed weird," "not really legit somehow") — real embeddings
weight this stylistic/structural repetition heavily, on top of topic, so
four differently-worded-but-identically-vague sentences cluster tightly.

The three `quiet_small_group` sentences share a topic (vintage radios) but
differ in grammatical mood and sub-focus (a statement, a direct question,
a different statement about a different part of the repair) — real
topical coherence to a human reader, but more structurally varied than
`lazy_bot`'s repeated template, so they embed farther apart and pull in
`normal` posts as nearer neighbors instead.

**Key finding: sentence embeddings conflate topic similarity with
stylistic/structural similarity.** This is the inverse of Phase 1's
original finding (a genuine bot post can score low if poorly reworded) —
here, vague, low-information, template-repeated bot text scores
*suspiciously high* precisely because it's repetitive, which is nearly
the opposite of the "smart, AI-diversified, evasive bot" threat model the
whole project is built around.

## Conclusion
The real-embedding run was mechanically successful (pipeline logic,
mutual-pair detection, connected-components merging, and the floor-fixed
ratio check all executed correctly against real computed numbers), but it
surfaced a genuine flaw in the *synthetic test data*, not the pipeline
itself: the `lazy_bot` group was inadvertently designed as "one template
restated four ways" rather than "four independently vague evasions,"
which made it behave like a tight cluster instead of the loose, borderline
case it was meant to simulate.

## Open questions / not yet resolved
1. **Test data needs revision.** The `lazy_bot` sentences should be
   rewritten to hedge on different aspects (count, timing, source,
   legitimacy) independently, rather than sharing one hedge template, so
   the group actually tests "genuinely vague bot content" instead of
   "one template with synonym substitution."
2. **Whether this style/topic conflation is specific to `all-MiniLM-L6-v2`
   or a general property of sentence-embedding models** has not been
   investigated — relevant to Module D, since a real bot ring reusing one
   script would score *more* suspicious for a related-but-distinct
   reason (shared boilerplate) than the narrative-similarity story the
   project is built on.
3. Once test data is fixed, Phase 6/7/9's original predictions need to be
   re-checked under real embeddings again — this run does not yet confirm
   or refute the pipeline's real-world viability, only that the current
   synthetic `lazy_bot` group doesn't test what it was meant to.

## Next
Phase 11:
1. Rewrite `lazy_bot`'s 4 sentences to hedge on independently different
   aspects, breaking the shared-template artifact found this phase.
2. Re-run the full real-embedding pipeline against the corrected data and
   check whether `quiet_small_group` now isolates and `lazy_bot` now
   correctly fails to confirm.
3. If predictions hold, close out the Phase 6-11 arc and begin wiring
   `find_candidate_groups()` + `classify_cluster()` (Phase 5) together
   into a single Module D decision path — the integration step every
   phase since Phase 7 has been building toward.
