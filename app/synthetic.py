import numpy as np
import random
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

SEEDS = {
    "ring_time": 101, "ring_author": 102,
    "coin_time": 201, "coin_author": 202,
    "busy_time": 301, "busy_author": 302,
    "heavy_time": 401,
}


def make_group_timestamps(n, window_seconds, span_start, span_end, seed):
    rng = random.Random(seed)
    span_seconds = int((span_end - span_start).total_seconds())
    if window_seconds > span_seconds:
        raise ValueError("window is longer than the available span")

    window_start = span_start + timedelta(
        seconds=rng.randint(0, span_seconds - window_seconds)
    )
    offsets = sorted(rng.randint(0, window_seconds) for _ in range(n))
    return [window_start + timedelta(seconds=o) for o in offsets]

def make_group_authors(n_posts, accounts, weights, seed):
    if n_posts < len(accounts):
        raise ValueError("fewer posts than accounts")
    rng = random.Random(seed)
    authors = list(accounts)
    authors += rng.choices(accounts, weights=weights, k=n_posts - len(accounts))
    rng.shuffle(authors)
    return authors