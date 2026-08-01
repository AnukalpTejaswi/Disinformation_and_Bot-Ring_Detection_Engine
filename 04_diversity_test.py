from sentence_transformers import SentenceTransformer, util
from sklearn.preprocessing import normalize
from sklearn.cluster import DBSCAN
from datetime import datetime, timedelta
import numpy as np
import random

# Load the pre-trained model. It will download the model weights (~80MB) from HuggingFace's servers during the first run.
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
    "Went for a long bike ride along the river this morning."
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
# Phase 3: synthetic author + timestamp metadata
# ---------------------------------------------------------------------------

base_time = datetime(2006, 2, 25, 12, 0, 0)  # Arbitrary base time for demonstration

# index ranges matching the sentence groups
groups = {
    "bot_swarm":     {"indices": range(0, 8),   "window_minutes": 12},
    "lazy_bot":      {"indices": range(8, 12),  "window_minutes": 4320},   # ~3 days
    "coincidental":  {"indices": range(12, 16), "window_minutes": 4320},   # ~3 days
    "normal":        {"indices": range(16, 22), "window_minutes": 10080},  # ~7 days
}

# Phase 4: only 3 accounts total exist to post all 8 bot_swarm messages.
BOT_ACCOUNT_POOL = ["user_bot_A", "user_bot_B", "user_bot_C"]

# key by index explicitly instead of relying on append order
index_to_metadata = {}
for group_name, config in groups.items():
    for idx in config["indices"]:
        offset_minutes = random.uniform(0, config["window_minutes"])

        if group_name == "bot_swarm":
            author = random.choice(BOT_ACCOUNT_POOL)  # few accounts, drawn repeatedly -> low diversity
        else:
            author = f"user_{idx:03d}"  # unchanged: one unique author per post

        index_to_metadata[idx] = {
            "author": author,
            "timestamp": base_time + timedelta(minutes=offset_minutes),
            "group": group_name,
        }

# read back out in strict index order - no ambiguity possible
authors = [index_to_metadata[i]["author"] for i in range(len(sentences))]
timestamps = [index_to_metadata[i]["timestamp"] for i in range(len(sentences))]

print(embeddings.shape)
print(similarities)

# ---------------------------------------------------------------------------
# Phase 3: per-cluster time-density scoring
# ---------------------------------------------------------------------------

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


# group post indices by DBSCAN cluster label, skipping noise (-1)
unique_labels = sorted(set(labels))
print("\n--- Per-cluster swarm metrics ---")
for label in unique_labels:
    if label == -1:
        continue  # noise is not a coherent cluster - density is meaningless here

    cluster_indices = np.where(labels == label)[0]
    cluster_timestamps = [timestamps[i] for i in cluster_indices]
    cluster_authors = [authors[i] for i in cluster_indices]

    density = compute_cluster_density(cluster_timestamps)
    diversity = compute_author_diversity(cluster_authors)

    print(f"Cluster {label}: {len(cluster_indices)} posts | "
          f"density={density:.4f} posts/sec | "
          f"author_diversity={diversity:.2f}")

    # show the raw per-author split - diversity alone hides whether
    # this is a balanced spread or one account doing most of the posting
    author_counts = {}
    for a in cluster_authors:
        author_counts[a] = author_counts.get(a, 0) + 1
    print(f"    author breakdown: {author_counts}")
