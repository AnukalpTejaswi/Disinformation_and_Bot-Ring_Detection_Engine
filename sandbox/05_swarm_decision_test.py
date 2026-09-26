"""
Phase 5 — Sandbox: Combined "Coordinated Swarm" Decision Rule

Builds on Phase 3 (density) and Phase 4 (diversity) by:
1. Adding two new synthetic clusters (normal-busy, quiet-small) so we have
   a 4-cluster batch spanning all four quadrants of the density/diversity grid.
2. Computing density RELATIVE to the batch average, instead of a fixed
   threshold (per Phase 3's own unimplemented "Next" item).
3. (Next steps, not yet built) avg_similarity per cluster, and a hybrid
   rules-then-score classify_cluster() function.

NOTE: This file currently only contains the pieces we've discussed so far.
We will keep extending it step by step.
"""

from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import normalize
from sklearn.cluster import DBSCAN
from datetime import datetime, timedelta
import numpy as np
import random

# Load the pre-trained model (same as Phase 1-4). Downloads ~80MB on first run.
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

    # NEW — normal-busy posts (22-25): organic buzz around a real topic,
    # different wording per post, high diversity expected
    "Just got my hands on the new phone, camera is a big upgrade",
    "The new phone's battery life is way better than I expected",
    "Reviewers are saying the new phone's screen is the best yet",
    "Picked up the new phone today, still deciding if it's worth it",

    # NEW — quiet small group posts (26-28): slow, niche, low density expected
    "Finally finished restoring the old radio, sounds great now",
    "Anyone know where to find replacement tubes for a 1960s radio?",
    "Got the radio working after replacing the capacitor",
]

random.seed(42)  # reproducibility - same random numbers every time

embeddings = model.encode(sentences)
normalized_embeddings = normalize(embeddings, axis=1)

dbscan = DBSCAN(eps=0.4, min_samples=3, metric='cosine')
labels = dbscan.fit_predict(normalized_embeddings)

similarities = util.cos_sim(embeddings, embeddings)

for i, (sentence, label) in enumerate(zip(sentences, labels)):
    print(f"[{i:2d}] label={label:2d}  {sentence[:60]}")

# ---------------------------------------------------------------------------
# Metadata: old groups (0-21) use Phase 3/4's random-offset method, unchanged.
# New groups (22-28) use the fixed offsets we already hand-verified.
# ---------------------------------------------------------------------------

base_time = datetime(2006, 2, 25, 12, 0, 0)  # same arbitrary base as Phase 3/4

groups = {
    "bot_swarm":     {"indices": range(0, 8),   "window_minutes": 12},
    "lazy_bot":      {"indices": range(8, 12),  "window_minutes": 4320},   # ~3 days
    "coincidental":  {"indices": range(12, 16), "window_minutes": 4320},   # ~3 days
    "normal":        {"indices": range(16, 22), "window_minutes": 10080},  # ~7 days
}

BOT_ACCOUNT_POOL = ["user_bot_A", "user_bot_B", "user_bot_C"]  # Phase 4

index_to_metadata = {}
for group_name, config in groups.items():
    for idx in config["indices"]:
        offset_minutes = random.uniform(0, config["window_minutes"])
        if group_name == "bot_swarm":
            author = random.choice(BOT_ACCOUNT_POOL)
        else:
            author = f"user_{idx:03d}"
        index_to_metadata[idx] = {
            "author": author,
            "timestamp": base_time + timedelta(minutes=offset_minutes),
            "group": group_name,
        }

# New groups (22-28): fixed offsets in SECONDS, matching what we already
# computed density for by hand.
new_groups_metadata = {
    22: {"author": "user_022", "time_offset_sec": 0},
    23: {"author": "user_023", "time_offset_sec": 1800},
    24: {"author": "user_024", "time_offset_sec": 5400},
    25: {"author": "user_025", "time_offset_sec": 9000},
    26: {"author": "user_026", "time_offset_sec": 0},
    27: {"author": "user_027", "time_offset_sec": 604800},
    28: {"author": "user_028", "time_offset_sec": 1209600},
}
for idx, meta in new_groups_metadata.items():
    group_name = "normal_busy" if idx <= 25 else "quiet_small_group"
    index_to_metadata[idx] = {
        "author": meta["author"],
        "timestamp": base_time + timedelta(seconds=meta["time_offset_sec"]),
        "group": group_name,
    }

# read back out in strict index order - no ambiguity possible
authors = [index_to_metadata[i]["author"] for i in range(len(sentences))]
timestamps = [index_to_metadata[i]["timestamp"] for i in range(len(sentences))]


# ============================================================
# SECTION 1: Tunable thresholds
# ============================================================
# Defaults are starting points based on our Phase 1-4 findings, NOT fixed
# truth. Calibrate these against real platform data later.
THRESHOLDS = {
    "diversity_low": 0.3,       # Phase 4: swarm cluster scored 0.29
    "diversity_high": 0.8,      # comfortably above coincidental cluster (1.00)
    "similarity_low": 0.5,      # below Phase 1's clean bot pair (0.65)
    "similarity_high": 0.7,     # above every real cluster measured (0.599-0.644),
                                 # below the fast_diverse_scripted target case (0.80)
    # density_high intentionally NOT here as a fixed number — we use
    # compute_relative_density() instead (see Section 3).
}


# ============================================================
# SECTION 2: Relative density function
# ============================================================
def compute_relative_density(cluster_density, all_cluster_densities):
    """
    cluster_density: float, this cluster's posts/sec
        (computed the same way as Phase 3's compute_cluster_density)
    all_cluster_densities: list of float, one density per cluster in the
        SAME batch (same moment in time), used as the baseline pace.

    Returns: cluster_density / average density across the batch.
        1.0  = exactly average pace for this batch right now
        3.0  = 3x faster than the batch's average cluster
    This is scale-invariant: it works whether the whole platform is having
    a quiet day or a viral day, because it always compares a cluster to
    its own moment, not to a fixed number.
    """
    avg_density = sum(all_cluster_densities) / len(all_cluster_densities)
    if avg_density == 0:
        return 0.0  # whole batch inactive; no meaningful comparison possible
    return cluster_density / avg_density


# ============================================================
# SECTION 3: Density & diversity functions (reused as-is from Phase 3/4)
# ============================================================
MIN_TIME_SPAN_SECONDS = 1  # floor to avoid divide-by-zero; yields max density instead of crashing


def compute_cluster_density(cluster_timestamps):
    """
    Posts per second within a cluster's time span.
    time_span=0 (all identical timestamps) is floored to 1 second,
    which produces the maximum density rather than crashing.
    """
    n_posts = len(cluster_timestamps)
    time_span_seconds = (max(cluster_timestamps) - min(cluster_timestamps)).total_seconds()
    time_span_seconds = max(time_span_seconds, MIN_TIME_SPAN_SECONDS)
    return n_posts / time_span_seconds


def compute_author_diversity(cluster_authors):
    """
    Ratio of distinct authors to total posts in the cluster.
    1.0 = every post from a different account. Closer to 0 = few accounts
    flooding the cluster with repeated posts.
    """
    return len(set(cluster_authors)) / len(cluster_authors)


def compute_avg_similarity(cluster_indices, similarity_matrix):
    """
    Mean pairwise cosine similarity among posts in a cluster.
    Excludes self-similarity (a post compared to itself is always 1.0),
    which would artificially inflate the average and tells us nothing
    about how similar posts are to EACH OTHER.
    """
    pairs = []
    for i in range(len(cluster_indices)):
        for j in range(i + 1, len(cluster_indices)):
            idx_i, idx_j = cluster_indices[i], cluster_indices[j]
            pairs.append(similarity_matrix[idx_i][idx_j].item())
    return sum(pairs) / len(pairs)


def classify_cluster(relative_density, diversity, avg_similarity, thresholds):
    """
    Hybrid decision rule: hard rules for confident cases (density+diversity
    only, since Phase 5 showed avg_similarity has no reliable gap between
    swarm/non-swarm clusters), weighted score for everything else.

    Returns: (tier, confidence_score)
        tier: "swarm", "review", or "pass"
        confidence_score: 0.0-1.0, only meaningful for "review" tier
    """
    # --- Hard rule 1: confident swarm ---
    if diversity < thresholds["diversity_low"] and relative_density > 2:
        return "swarm", 1.0

    # --- Hard rule 2: confident pass ---
    if diversity > thresholds["diversity_high"] and relative_density < 0.5:
        return "pass", 0.0

    # --- Hard rule 3: fast + suspiciously uniform text, regardless of
    # diversity. Returns "review" not "swarm" — avg_similarity alone has
    # already been shown (Phase 5 real-cluster run: 0.630 vs 0.644) to be
    # too unreliable a gap to justify an auto-swarm verdict on its own.
    if avg_similarity > thresholds["similarity_high"] and relative_density > 2:
        return "review", 0.75

    # --- No hard rule fired: weighted score for the ambiguous middle ---
    # Density and diversity still dominate; similarity is a minor nudge only.
    density_component = min(relative_density / 3, 1.0)      # normalize, cap at 1.0
    diversity_component = 1 - diversity                      # low diversity = more suspicious
    similarity_component = avg_similarity                    # weak signal, small weight

    score = (0.45 * density_component) + (0.45 * diversity_component) + (0.10 * similarity_component)

    if score > 0.6:
        return "review", score
    return "pass", score


# ============================================================
# SECTION 4: Run — group by DBSCAN label, compute all signals per cluster
# ============================================================
unique_labels = sorted(set(labels))

# First pass: compute raw density/diversity for every real cluster (skip noise).
# We need ALL of them collected before we can compute relative density,
# since relative density depends on the batch average across clusters.
cluster_data = {}
for label in unique_labels:
    if label == -1:
        continue  # noise is not a coherent cluster

    cluster_indices = np.where(labels == label)[0]
    cluster_timestamps = [timestamps[i] for i in cluster_indices]
    cluster_authors = [authors[i] for i in cluster_indices]

    cluster_data[label] = {
        "indices": cluster_indices,
        "density": compute_cluster_density(cluster_timestamps),
        "diversity": compute_author_diversity(cluster_authors),
        "avg_similarity": compute_avg_similarity(cluster_indices, similarities),
    }

all_densities = [c["density"] for c in cluster_data.values()]

# Second pass: now that we have every cluster's density, compute relative
# density for each one against that shared batch average.
print("\n--- Per-cluster swarm metrics (Phase 5) ---")
for label, data in cluster_data.items():
    rel_density = compute_relative_density(data["density"], all_densities)
    tier, score = classify_cluster(rel_density, data["diversity"], data["avg_similarity"], THRESHOLDS)
    print(f"Cluster {label}: {len(data['indices'])} posts | "
          f"density={data['density']:.6f} posts/sec | "
          f"relative_density={rel_density:.2f}x batch avg | "
          f"author_diversity={data['diversity']:.2f} | "
          f"avg_similarity={data['avg_similarity']:.3f} | "
          f"tier={tier} (score={score:.2f})")

# ============================================================
# SECTION 5: Hand-constructed edge cases (not from real DBSCAN clusters —
# see our earlier discussion: this tests classify_cluster()'s LOGIC, not
# DBSCAN's ability to find these patterns in real text)
# ============================================================
print("\n--- Hand-constructed edge cases ---")

edge_cases = {
    # Our ACTUAL quiet-small-group data (radio posts): low density, but
    # diversity is really 1.0 (3 distinct authors, one post each) — NOT
    # low diversity. Correcting an error from our first draft here: we'd
    # assumed this quadrant was "low density, low diversity" without
    # checking that our own sentence data has one author per post.
    "quiet_small_group_actual (low density, HIGH diversity)": {
        "relative_density": 0.001,
        "diversity": 1.0,
        "avg_similarity": 0.55,
    },
    # A genuine hypothetical for the quadrant we originally intended to
    # test (low density AND low diversity) — e.g. 1-2 accounts quietly
    # posting the same thing a few times, no real data behind this yet.
    "low_density_low_diversity_hypothetical": {
        "relative_density": 0.05,
        "diversity": 0.25,
        "avg_similarity": 0.55,
    },
    # The tricky case from earlier: fast, diverse accounts, but suspiciously
    # uniform scripted text
    "fast_diverse_scripted (high density, high diversity, high similarity)": {
        "relative_density": 3.5,
        "diversity": 0.95,
        "avg_similarity": 0.80,
    },
}

for name, signals in edge_cases.items():
    tier, score = classify_cluster(
        signals["relative_density"], signals["diversity"], signals["avg_similarity"], THRESHOLDS
    )
    print(f"{name}: tier={tier} (score={score:.2f})")