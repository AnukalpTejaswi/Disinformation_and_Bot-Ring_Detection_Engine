import numpy as np
from datetime import timedelta


def make_background_authors(n_posts, n_authors=None, s=0.85, seed=42):
    if n_authors is None:
        n_authors = max(500, n_posts // 4)
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_authors + 1)
    weights = 1 / ranks**s
    probs = weights / weights.sum()
    picks = rng.choice(n_authors, size=n_posts, p=probs)
    return [f"user_{i:05d}" for i in picks]


def make_background_timestamps(n_posts, start, days=30, seed=43):
    rng = np.random.default_rng(seed)
    total_seconds = days * 24 * 3600
    offsets = rng.integers(0, total_seconds, size=n_posts)
    return [start + timedelta(seconds=int(o)) for o in offsets]