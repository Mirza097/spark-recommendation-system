"""Generate a synthetic MovieLens-style ratings dataset (userId,movieId,rating,timestamp).

Ratings come from a hidden low-rank model plus noise, so ALS has real structure to learn.
Usage:
    python generate_data.py --users 5000 --items 1000 --ratings 300000 --out data/ratings.csv
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=2000)
    p.add_argument("--items", type=int, default=500)
    p.add_argument("--ratings", type=int, default=100_000)
    p.add_argument("--rank", type=int, default=8, help="hidden latent dimension")
    p.add_argument("--out", default="data/ratings.csv")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    U = rng.normal(0, 1, (a.users, a.rank))
    V = rng.normal(0, 1, (a.items, a.rank))

    # Popularity-skewed item sampling (long tail), uniform users.
    item_p = 1.0 / np.arange(1, a.items + 1) ** 0.7
    rng.shuffle(item_p)
    item_p /= item_p.sum()
    users = rng.integers(0, a.users, a.ratings)
    items = rng.choice(a.items, a.ratings, p=item_p)

    raw = (U[users] * V[items]).sum(axis=1) / np.sqrt(a.rank) + rng.normal(0, 0.3, a.ratings)
    ratings = np.clip(np.round((raw * 1.0 + 3.0) * 2) / 2, 0.5, 5.0)

    df = pd.DataFrame({
        "userId": users,
        "movieId": items,
        "rating": ratings,
        "timestamp": rng.integers(1_500_000_000, 1_700_000_000, a.ratings),
    }).drop_duplicates(["userId", "movieId"])

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df):,} ratings ({df.userId.nunique():,} users, "
          f"{df.movieId.nunique():,} items) to {a.out}")


if __name__ == "__main__":
    main()
