# Scalable Recommendation System Using Apache Spark

A collaborative-filtering recommender built on **Spark MLlib's ALS** (Alternating Least Squares).
ALS parallelises across a cluster by partitioning user and item factor blocks, so the same
code runs on a laptop and on YARN/Kubernetes/Databricks with millions to billions of ratings.

## Architecture

```
ratings.csv ──► Spark DataFrame ──► 80/20 split ──► ALS (optional CV grid search)
                                                        │
                    ┌───────────────────────────────────┤
                    ▼                                   ▼
        Evaluation: RMSE, Precision/Recall/NDCG@K   Save model + Parquet
                                                    top-N recs (users & items)
```

## Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic MovieLens-style ratings with hidden latent structure |
| `recommender.py` | Full pipeline: load, split, tune, train, evaluate, save, recommend |
| `requirements.txt` | Python dependencies (Java 8/11/17 also required for Spark) |

## Quick start

```bash
pip install -r requirements.txt
python generate_data.py --users 5000 --items 1000 --ratings 300000
python recommender.py --input data/ratings.csv --tune --top-n 10
```

Real data: download MovieLens (ml-latest-small or ml-25m) from grouplens.org, and pass its
`ratings.csv` via `--input`. The columns already match.

## Running on a cluster

```bash
spark-submit --master yarn --deploy-mode cluster \
  --num-executors 20 --executor-memory 8g --executor-cores 4 \
  recommender.py --input hdfs:///data/ratings.csv --output hdfs:///out \
  --shuffle-partitions 400 --tune
```

## Scalability notes

- **Partitioning**: `--shuffle-partitions` roughly 2-4x total executor cores.
- **Caching**: ratings and the training split are cached; ALS iterates over them repeatedly.
- **Checkpointing**: for many iterations or huge data, set `spark.sparkContext.setCheckpointDir(...)`
  and `als.setCheckpointInterval(5)` to avoid deep lineage / stack overflows.
- **Cold start**: `coldStartStrategy="drop"` keeps evaluation clean. For serving, fall back to
  popular items for unseen users.
- **Implicit feedback**: for clicks/views/purchases use `implicitPrefs=True` and `alpha`.
- **Serving**: write recommendations to Parquet, then load into Redis/Cassandra/Elasticsearch.

## Metrics

- **RMSE** on held-out ratings.
- **Precision@K / Recall@K / NDCG@K**: top-K recs vs. test items rated >= 4.

## Ideas to extend

1. Hybrid model: blend ALS scores with content features (genres, tags).
2. Time-aware split (train on past, test on future) using `timestamp`.
3. Spark Structured Streaming to refresh recommendations as new ratings arrive.
4. Compare against a popularity baseline and item-item similarity (`DIMSUM` / `RowMatrix.columnSimilarities`).
