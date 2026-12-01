"""Show movie titles for a user's recommendations.

Usage (from the project folder):
    python show_recommendations.py --user 1 \
        --recs output_movielens/user_recommendations.csv \
        --movies data/movies.csv \
        --ratings data/movielens_small.csv

--ratings is optional: if given, it also shows the user's own top-rated movies
so you can judge whether the recommendations make sense.
"""
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, required=True, help="userId to show")
    p.add_argument("--recs", default="output_movielens/user_recommendations.csv")
    p.add_argument("--movies", default="data/movies.csv")
    p.add_argument("--ratings", default=None, help="ratings csv, to show the user's favourites")
    p.add_argument("--n", type=int, default=10)
    a = p.parse_args()

    recs = pd.read_csv(a.recs)
    movies = pd.read_csv(a.movies)[["movieId", "title", "genres"]]

    mine = recs[recs.userId == a.user]
    if mine.empty:
        raise SystemExit(f"No recommendations found for userId {a.user}. "
                         f"Valid ids range from {recs.userId.min()} to {recs.userId.max()}.")

    if a.ratings:
        r = pd.read_csv(a.ratings)
        fav = (r[r.userId == a.user].sort_values("rating", ascending=False)
               .head(a.n).merge(movies, on="movieId", how="left"))
        print(f"\nUser {a.user}'s top-rated movies:")
        print(fav[["title", "genres", "rating"]].to_string(index=False))

    out = (mine.sort_values("score", ascending=False).head(a.n)
           .merge(movies, on="movieId", how="left"))
    out["score"] = out["score"].round(2)
    print(f"\nTop {a.n} recommendations for user {a.user}:")
    print(out[["title", "genres", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
