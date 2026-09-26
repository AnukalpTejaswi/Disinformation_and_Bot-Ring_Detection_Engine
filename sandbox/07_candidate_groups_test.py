import networkx as nx
import numpy as np


def find_mutual_pairs(neighbor_indices, k=2):
    mutual_pairs = set()
    n_points = neighbor_indices.shape[0]

    for i in range(n_points):
        i_neighbors = set(neighbor_indices[i, 1:k + 1])
        for j in i_neighbors:
            j_neighbors = set(neighbor_indices[j, 1:k + 1])
            if i in j_neighbors:
                pair = tuple(sorted((i, j)))
                mutual_pairs.add(pair)

    return mutual_pairs


def find_candidate_groups(mutual_pairs, min_group_size=3):
    graph = nx.Graph()
    graph.add_edges_from(mutual_pairs)

    groups = [
        set(component)
        for component in nx.connected_components(graph)
        if len(component) >= min_group_size
    ]
    return groups


def compute_avg_similarity(embeddings, indices):
    idx = list(indices)
    group_embeds = embeddings[idx]
    sim_matrix = group_embeds @ group_embeds.T

    n = len(idx)
    total = sim_matrix.sum() - n
    pair_count = n * (n - 1)
    return total / pair_count


def validate_candidate_groups(candidate_groups, embeddings, noise_pool,
                                baseline_samples=5, min_similarity_ratio=1.5,
                                seed=None):
    rng = np.random.default_rng(seed)
    results = []

    for group in candidate_groups:
        group_sim = compute_avg_similarity(embeddings, group)

        remaining_pool = [p for p in noise_pool if p not in group]
        baseline_scores = []
        for _ in range(baseline_samples):
            sample = rng.choice(remaining_pool, size=len(group), replace=False)
            baseline_scores.append(compute_avg_similarity(embeddings, sample))
        baseline_avg = np.mean(baseline_scores)

        ratio = group_sim / baseline_avg if baseline_avg > 0 else float("inf")
        results.append({
            "group": group,
            "group_similarity": group_sim,
            "baseline_similarity": baseline_avg,
            "ratio": ratio,
            "confirmed": ratio >= min_similarity_ratio
        })

    return results


if __name__ == "__main__":
    toy_pairs = {(1, 2), (2, 3), (5, 6)}
    result = find_candidate_groups(toy_pairs, min_group_size=3)
    print("Candidate groups:", result)
    print("Ratio checks:", 0.45 / 0.20, 0.28 / 0.24, 0.10 / 0.10)