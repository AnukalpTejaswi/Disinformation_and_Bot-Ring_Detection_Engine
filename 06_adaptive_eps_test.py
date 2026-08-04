from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    # clean bot posts (0-7)
    "Multiple sources confirm the recent election results were manipulated through systemic ballot tampering.",
    "Evidence is mounting that the election outcome was falsified via coordinated ballot fraud.",
    "Independent analysts have found proof the vote count was rigged through fraudulent ballot practices.",
    "Reports indicate the election was compromised by widespread and deliberate ballot manipulation.",
    "New data reveals the vote tallying process was corrupted through organized fraud schemes.",
    "Investigators uncovered clear signs that ballots were altered to change the true election outcome.",
    "The official results do not reflect reality due to large-scale, coordinated voter fraud.",
    "Documentation shows the election was undermined by a deliberate scheme to falsify ballots.",

    # lazy bot posts (8-11)
    "Something is definitely wrong with how the votes were counted this year.",
    "I don't trust the election results, feels like something shady happened.",
    "People are saying the voting numbers don't add up, kind of sus honestly.",
    "The whole election thing seems off, not sure it was legit.",

    # coincidental posts (12-15)
    "Rent in my city has gotten completely out of control this year, it's insane.",
    "Can't believe how much rent has gone up, barely affording my apartment now.",
    "Landlords keep raising rent every few months, it's becoming unlivable here.",
    "My rent increased again, this housing market is out of hand.",

    # normal posts (16-21)
    "Just made a really good pasta with garlic and chili flakes tonight.",
    "The weather has been unusually sunny for this time of year.",
    "Watched a great documentary about deep sea creatures last night.",
    "My dog learned a new trick today, so proud of him.",
    "Finally finished reading that mystery novel I started last month.",
    "Went for a long bike ride along the river this morning.",

    # normal-busy posts (22-25)
    "Just got my hands on the new phone, camera is a big upgrade",
    "The new phone's battery life is way better than I expected",
    "Reviewers are saying the new phone's screen is the best yet",
    "Picked up the new phone today, still deciding if it's worth it",

    # quiet small group posts (26-28)
    "Finally finished restoring the old radio, sounds great now",
    "Anyone know where to find replacement tubes for a 1960s radio?",
    "Got the radio working after replacing the capacitor",
]

embeddings = model.encode(sentences)
normalized_embeddings = normalize(embeddings, axis=1)


def compute_k_distances(embeddings, k=3, metric='cosine'):
    """
    For every point in `embeddings`, find the distance to its k-th nearest
    neighbor (matches DBSCAN's min_samples=3, and uses cosine distance to
    stay comparable to the eps=0.4 already tuned in Phase 2/3).

    n_neighbors=k+1 and reading column k (not k-1): NearestNeighbors always
    returns the point itself as its own closest "neighbor" at distance 0
    (column 0). So column k is the k-th REAL neighbor, and to get a column
    index k we must request at least k+1 neighbors total.

    Returns:
        distances_col_k: array shape (n_samples,) — the k-th distance per point
        neighbor_indices: array shape (n_samples, k+1) — WHICH points are
            nearest (including self in column 0). This is the piece we
            skipped before — needed to find WHO a point's real neighbors
            are, not just how far away they are.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(embeddings)
    distances, neighbor_indices = nn.kneighbors(embeddings)
    return distances[:, k], neighbor_indices


k_distances, neighbor_indices = compute_k_distances(normalized_embeddings, k=3, metric='cosine')

groups = {
    "bot_swarm":         range(0, 8),
    "lazy_bot":          range(8, 12),
    "coincidental":       range(12, 16),
    "normal":            range(16, 22),
    "normal_busy":       range(22, 26),
    "quiet_small_group": range(26, 29),
}

print("--- k-distance (k=3, cosine) by group ---")
for group_name, indices in groups.items():
    vals = [k_distances[i] for i in indices]
    print(f"\n{group_name}:")
    for i in indices:
        print(f"  [{i:2d}] k_dist={k_distances[i]:.4f}  {sentences[i][:55]}")
    print(f"  -> mean={np.mean(vals):.4f}  min={np.min(vals):.4f}  max={np.max(vals):.4f}")


# ============================================================
# Within-group avg similarity: quiet_small_group vs. a random
# same-sized sample from `normal`, reusing Phase 5's
# compute_avg_similarity() UNCHANGED — no logic touched here.
# ============================================================
import random as _random

def compute_avg_similarity(cluster_indices, similarity_matrix):
    """Reused as-is from Phase 5. Mean pairwise cosine similarity among
    posts in a group, excluding self-similarity (always 1.0)."""
    pairs = []
    for i in range(len(cluster_indices)):
        for j in range(i + 1, len(cluster_indices)):
            idx_i, idx_j = cluster_indices[i], cluster_indices[j]
            pairs.append(similarity_matrix[idx_i][idx_j].item())
    return sum(pairs) / len(pairs)


similarities = util.cos_sim(embeddings, embeddings)

quiet_indices = list(groups["quiet_small_group"])  # [26, 27, 28]

_random.seed(42)  # reproducibility, same convention as Phase 4/5
normal_sample = _random.sample(list(groups["normal"]), 3)

quiet_avg_sim = compute_avg_similarity(quiet_indices, similarities)
normal_avg_sim = compute_avg_similarity(normal_sample, similarities)

print("--- Within-group avg pairwise similarity (real coordination check) ---")
print(f"quiet_small_group {quiet_indices}: avg_similarity={quiet_avg_sim:.4f}")
print(f"random normal sample {normal_sample}: avg_similarity={normal_avg_sim:.4f}")

print("\n--- Who are quiet_small_group's real nearest neighbors? ---")
for i in groups["quiet_small_group"]:
    real_neighbor_idxs = neighbor_indices[i][1:]  # skip column 0 (self)
    print(f"\nPoint [{i}]  {sentences[i][:55]}")
    for rank, n_idx in enumerate(real_neighbor_idxs, start=1):
        print(f"  neighbor #{rank}: [{n_idx}]  {sentences[n_idx][:55]}")