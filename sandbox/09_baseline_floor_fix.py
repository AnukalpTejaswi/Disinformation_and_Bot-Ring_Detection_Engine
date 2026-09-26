import numpy as np
import networkx as nx
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# 1. Synthetic dataset — same group structure as Phase 6/7 (29 points total)
# ---------------------------------------------------------------------------

bot_swarm = [
    "The election results were manipulated by corrupt officials overnight.",
    "Officials secretly altered the vote count while everyone was asleep.",
    "Corrupt election officials changed the ballots during the night shift.",
    "Vote tampering occurred overnight due to officials acting corruptly.",
    "During the night, dishonest officials rigged the final vote tally.",
    "The overnight vote count was fraudulently changed by corrupt staff.",
    "The official results do not reflect reality; officials rigged it overnight.",
    "Corrupt officials tampered with ballots while the nation slept.",
]

lazy_bot = [
    "Something felt off about how the votes were counted, honestly.",
    "I heard the election numbers changed and it seems kind of shady.",
    "Not sure but the vote stuff at night seemed weird to people.",
    "People are saying the results were not really legit somehow.",
]

coincidental = [
    "Gas prices are insane right now, my wallet can't keep up.",
    "I can't believe how much I paid to fill up my tank today.",
    "Gas prices keep climbing and it's honestly getting ridiculous.",
    "Filling up the car costs way more than it did last year.",
]

normal = [
    "My cat knocked a plant off the windowsill again this morning.",
    "Finally finished reading that mystery novel I started in June.",
    "The farmers market had amazing peaches this weekend.",
    "Traffic on the highway was lighter than usual today.",
    "I tried a new pasta recipe and it turned out great.",
    "Our team won the trivia night at the local pub.",
]

normal_busy = [
    "The new phone update fixed the battery drain issue for me.",
    "My phone's camera quality really improved after the last update.",
    "Battery life on my phone got so much better since updating.",
    "The latest software update made my phone noticeably faster.",
]

quiet_small_group = [
    "Finally got the old tube radio's tuning capacitor replaced tonight.",
    "Does anyone know where to find a replacement dial cord for a 1950s radio?",
    "Spent the weekend re-capping a vintage radio chassis, sounds great now.",
]

groups = {
    "bot_swarm": bot_swarm,
    "lazy_bot": lazy_bot,
    "coincidental": coincidental,
    "normal": normal,
    "normal_busy": normal_busy,
    "quiet_small_group": quiet_small_group,
}

all_sentences = []
index_to_group = {}
for name, sents in groups.items():
    for s in sents:
        index_to_group[len(all_sentences)] = name
        all_sentences.append(s)

print(f"Total sentences: {len(all_sentences)}")
for name, sents in groups.items():
    print(f"  {name}: {len(sents)}")

# ---------------------------------------------------------------------------
# 2. Encode + build the "noise pool" — the 13 points DBSCAN would NOT have
#    put in a clean cluster: lazy_bot (4) + normal (6) + quiet_small_group (3).
#    bot_swarm, coincidental, normal_busy all clustered cleanly per Phase 2/5,
#    so a real pipeline would already have handled them — the noise pool is
#    what's left over for candidate-group recovery to scan.
# ---------------------------------------------------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")
raw_embeddings = model.encode(all_sentences)
embeddings = normalize(raw_embeddings)  # unit-length rows -> cosine sim = dot product

noise_pool_indices = [i for i, g in index_to_group.items()
                       if g in ("lazy_bot", "normal", "quiet_small_group")]
noise_embeddings = embeddings[noise_pool_indices]

print(f"\nNoise pool size: {len(noise_pool_indices)}")

# ---------------------------------------------------------------------------
# 3. k-NN within the noise pool only (k=3, cosine distance).
#    We restrict to the noise pool -- not the full 29 points -- because in
#    production you'd be scanning "what DBSCAN couldn't place" in isolation;
#    letting bot_swarm/coincidental/normal_busy "steal" neighbor votes here
#    would defeat the point of a noise-pool-specific recovery pass.
# ---------------------------------------------------------------------------

k = 3
nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")  # +1: col 0 is self
nn.fit(noise_embeddings)
distances, neighbor_idx_local = nn.kneighbors(noise_embeddings)
# neighbor_idx_local[i] = indices (into noise_pool_indices) of i's k nearest
# neighbors, INCLUDING itself at position 0 -> drop column 0.
neighbor_idx_local = neighbor_idx_local[:, 1:]

print("\nWithin-noise-pool k-nearest-neighbor lookup (local indices):")
for local_i, orig_i in enumerate(noise_pool_indices):
    group = index_to_group[orig_i]
    neighbors_groups = [index_to_group[noise_pool_indices[j]] for j in neighbor_idx_local[local_i]]
    print(f"  [{local_i}] ({group}): neighbors -> {neighbors_groups}")

# ---------------------------------------------------------------------------
# 4. find_mutual_pairs — A and B are a "mutual pair" if B appears in A's
#    top-k neighbor list AND A appears in B's top-k neighbor list.
#    This is a stricter, more local signal than raw similarity: it asks
#    "are we each other's type," not "are we similar to anything."
# ---------------------------------------------------------------------------

def find_mutual_pairs(neighbor_idx):
    """neighbor_idx[i] = array of i's top-k neighbor indices (local space)."""
    pairs = set()
    n = len(neighbor_idx)
    for i in range(n):
        for j in neighbor_idx[i]:
            j = int(j)
            if i in neighbor_idx[j]:  # mutual check
                pairs.add(tuple(sorted((i, j))))
    return pairs


mutual_pairs = find_mutual_pairs(neighbor_idx_local)
print(f"\nMutual pairs found (local indices): {sorted(mutual_pairs)}")
for a, b in sorted(mutual_pairs):
    ga = index_to_group[noise_pool_indices[a]]
    gb = index_to_group[noise_pool_indices[b]]
    print(f"  ({a},{b}) = ({ga}, {gb})")


# ---------------------------------------------------------------------------
# 5. find_candidate_groups — merge overlapping mutual pairs into connected
#    components. Two pairs sharing a point describe ONE group, not two
#    separate ones (Phase 7's toy check: {(1,2),(2,3),(5,6)} -> [{1,2,3}]).
# ---------------------------------------------------------------------------

def find_candidate_groups(pairs, min_group_size=3):
    g = nx.Graph()
    g.add_edges_from(pairs)
    groups = [set(c) for c in nx.connected_components(g) if len(c) >= min_group_size]
    return groups


candidate_groups = find_candidate_groups(mutual_pairs, min_group_size=3)
print(f"\nCandidate groups (size >= 3): {candidate_groups}")
for grp in candidate_groups:
    grp_names = [index_to_group[noise_pool_indices[i]] for i in grp]
    print(f"  {grp} -> {grp_names}")

# ---------------------------------------------------------------------------
# 6. compute_avg_similarity — mean pairwise cosine similarity within a set
#    of (local) indices. Since embeddings are unit-normalized, cosine sim
#    is just the dot product.
# ---------------------------------------------------------------------------

def compute_avg_similarity(indices, emb):
    idx = list(indices)
    if len(idx) < 2:
        return 0.0
    sims = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            sims.append(float(np.dot(emb[idx[a]], emb[idx[b]])))
    return float(np.mean(sims))


# ---------------------------------------------------------------------------
# 7. validate_candidate_groups — confirm a group only if its internal
#    similarity beats a RANDOM baseline (drawn from the same noise pool,
#    same size, averaged over several draws) by a ratio -- not a fixed
#    absolute cutoff. Same "relative, not fixed threshold" discipline
#    Phase 3/5 used for density.
#
#    FIX (this phase): the baseline is now drawn only from points OUTSIDE
#    the candidate group. Previously it sampled from the whole pool,
#    including the group's own members -- for a group of size g out of a
#    pool of size n, the expected number of the group's own points leaking
#    into its own "random" baseline was g*g/n (e.g. ~3.8 of 7 members for
#    a 7-point group in a 13-point pool), which quietly pulled group_sim
#    and baseline_sim toward each other and made real groups look weaker
#    than they are.
# ---------------------------------------------------------------------------

def validate_candidate_groups(groups, emb, pool_size, min_ratio=1.5, baseline_samples=20,
                               seed=42, baseline_floor=0.05):
    """
    baseline_floor: minimum value baseline_sim is allowed to contribute to the
    ratio calculation. Phase 8 found baseline_sim values as low as ~0.01-0.02
    (TF-IDF/SVD near-orthogonality) produced ratios like 5.97 off of a
    group_sim of only 0.0712 -- a weak absolute signal made to look strong
    purely because the denominator was noise-level small. Clamping the
    denominator (not the group_sim, and not rejecting the group outright)
    keeps every group comparable while preventing that specific inflation.
    Default 0.05 is a reasoned starting point from Phase 8's numbers, not a
    calibrated constant -- same "tunable, not final" status as every other
    threshold since Phase 5's THRESHOLDS dict.
    """
    rng = np.random.default_rng(seed)
    results = []
    for grp in groups:
        grp = list(grp)
        group_sim = compute_avg_similarity(grp, emb)

        # Exclude the group's own members from the baseline pool -- a
        # "random" comparison that can include the actual group isn't random.
        available = [i for i in range(pool_size) if i not in grp]

        baseline_sims = []
        for _ in range(baseline_samples):
            if len(available) >= len(grp):
                random_idx = rng.choice(available, size=len(grp), replace=False)
            else:
                # Group is more than half the pool -- can't draw a same-size
                # clean sample without replacement from what's left. Fall
                # back to sampling with replacement rather than silently
                # reusing group members again.
                random_idx = rng.choice(available, size=len(grp), replace=True)
            baseline_sims.append(compute_avg_similarity(random_idx, emb))
        baseline_sim_raw = float(np.mean(baseline_sims))

        # Floor applied only at the point of division -- we still report the
        # RAW baseline_sim below so the clamp's effect stays visible, not hidden.
        baseline_sim_for_ratio = max(baseline_sim_raw, baseline_floor)
        ratio = group_sim / baseline_sim_for_ratio
        floored = baseline_sim_raw < baseline_floor
        confirmed = ratio >= min_ratio
        results.append({
            "group": grp,
            "group_similarity": round(group_sim, 4),
            "baseline_similarity_raw": round(baseline_sim_raw, 4),
            "baseline_floor_applied": floored,
            "ratio": round(ratio, 3),
            "confirmed": confirmed,
        })
    return results


validation = validate_candidate_groups(candidate_groups, noise_embeddings, len(noise_pool_indices))

print("\n--- Validation results ---")
for r in validation:
    grp_names = [index_to_group[noise_pool_indices[i]] for i in r["group"]]
    floor_note = " [FLOOR APPLIED]" if r["baseline_floor_applied"] else ""
    print(f"  group={r['group']} ({grp_names})")
    print(f"    group_sim={r['group_similarity']}  baseline_sim_raw={r['baseline_similarity_raw']}{floor_note}")
    print(f"    ratio={r['ratio']}  confirmed={r['confirmed']}")