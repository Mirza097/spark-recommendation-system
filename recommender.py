"""Scalable recommendation system with Apache Spark (ALS collaborative filtering).

Pipeline: load ratings -> split -> (optional) hyperparameter search -> train ALS
-> evaluate (RMSE + ranking metrics) -> save model -> write top-N recommendations.

Works with the synthetic data from generate_data.py or the real MovieLens
ratings.csv (columns: userId,movieId,rating,timestamp).

Usage:
    python recommender.py --input data/ratings.csv --tune --top-n 10
    spark-submit recommender.py --input hdfs:///ratings.csv --master yarn
"""
import argparse
import os
import time

from pyspark.ml.evaluation import RegressionEvaluator, RankingEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

SCHEMA = StructType([
    StructField("userId", IntegerType()),
    StructField("movieId", IntegerType()),
    StructField("rating", DoubleType()),
    StructField("timestamp", IntegerType()),
])


def build_spark(master, shuffle_partitions):
    b = (SparkSession.builder.appName("ScalableRecommender")
         .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
         .config("spark.sql.adaptive.enabled", "true")
         .config("spark.ui.showConsoleProgress", "false"))
    if master:
        b = b.master(master)
    return b.getOrCreate()


def evaluate_ranking(model, test, k):
    """Precision/NDCG@k: do top-k recs hit items the user rated >= 4 in the test set?"""
    relevant = (test.filter(F.col("rating") >= 4.0)
                .groupBy("userId")
                .agg(F.collect_list("movieId").alias("label")))
    recs = (model.recommendForUserSubset(relevant.select("userId"), k)
            .select("userId", F.col("recommendations.movieId").alias("prediction")))
    joined = recs.join(relevant, "userId")
    # RankingEvaluator needs matching numeric array types.
    joined = joined.select(
        "userId",
        F.col("prediction").cast("array<double>").alias("prediction"),
        F.col("label").cast("array<double>").alias("label"),
    )
    out = {}
    for metric in ("precisionAtK", "ndcgAtK", "recallAtK"):
        ev = RankingEvaluator(metricName=metric, k=k)
        out[f"{metric[:-3]}@{k}"] = ev.evaluate(joined)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/ratings.csv")
    p.add_argument("--output", default="output")
    p.add_argument("--master", default="local[*]")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--reg", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--tune", action="store_true", help="run 3-fold cross-validated grid search")
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--shuffle-partitions", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spark-write", action="store_true",
                   help="force Spark/Parquet output even on Windows (needs winutils)")
    a = p.parse_args()

    spark = build_spark(a.master, a.shuffle_partitions)
    spark.sparkContext.setLogLevel("ERROR")

    ratings = (spark.read.csv(a.input, header=True, schema=SCHEMA)
               .dropna(subset=["userId", "movieId", "rating"]))
    ratings = ratings.repartition(a.shuffle_partitions).cache()
    n = ratings.count()
    print(f"Loaded {n:,} ratings | users={ratings.select('userId').distinct().count():,} "
          f"items={ratings.select('movieId').distinct().count():,}")

    train, test = ratings.randomSplit([0.8, 0.2], seed=a.seed)
    train.cache()

    als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
              coldStartStrategy="drop",  # drop NaN predictions for unseen users/items
              nonnegative=False, seed=a.seed, maxIter=a.iters,
              rank=a.rank, regParam=a.reg)
    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                    predictionCol="prediction")

    t0 = time.time()
    if a.tune:
        grid = (ParamGridBuilder()
                .addGrid(als.rank, [8, 16, 32])
                .addGrid(als.regParam, [0.05, 0.1, 0.3])
                .build())
        cv = CrossValidator(estimator=als, estimatorParamMaps=grid,
                            evaluator=rmse_eval, numFolds=3,
                            parallelism=2, seed=a.seed)
        fitted = cv.fit(train)
        model = fitted.bestModel
        print(f"Best params: rank={model.rank}, "
              f"regParam={model._java_obj.parent().getRegParam()}")
    else:
        model = als.fit(train)
    print(f"Training time: {time.time() - t0:.1f}s")

    preds = model.transform(test)
    rmse = rmse_eval.evaluate(preds)
    print(f"Test RMSE: {rmse:.4f}")
    try:
        for k, v in evaluate_ranking(model, test, a.top_n).items():
            print(f"{k}: {v:.4f}")
    except Exception as e:  # RankingEvaluator needs Spark >= 3.0
        print(f"Ranking metrics skipped: {e}")

    # Persist model + top-N recommendations for every user and every item.
    user_recs = (model.recommendForAllUsers(a.top_n)
                 .select("userId", F.explode("recommendations").alias("rec"))
                 .select("userId", F.col("rec.movieId").alias("movieId"),
                         F.col("rec.rating").alias("score")))
    item_recs = (model.recommendForAllItems(a.top_n)
                 .select("movieId", F.explode("recommendations").alias("rec"))
                 .select("movieId", F.col("rec.userId").alias("userId"),
                         F.col("rec.rating").alias("score")))

    if os.name == "nt" and not a.spark_write:
        # Spark's file writers need Hadoop's winutils.exe on Windows. Local demo
        # sizes fit in memory, so write plain CSV with pandas instead.
        os.makedirs(a.output, exist_ok=True)
        user_recs.toPandas().to_csv(f"{a.output}/user_recommendations.csv", index=False)
        item_recs.toPandas().to_csv(f"{a.output}/item_recommendations.csv", index=False)
        print(f"Saved recommendations as CSV in {a.output}/ "
              "(model not saved on Windows without winutils; use --spark-write to try)")
    else:
        model.write().overwrite().save(f"{a.output}/als_model")
        user_recs.write.mode("overwrite").parquet(f"{a.output}/user_recommendations")
        item_recs.write.mode("overwrite").parquet(f"{a.output}/item_recommendations")
        print(f"Saved model and Parquet recommendations in {a.output}/")

    print("\nSample recommendations (user 0):")
    user_recs.filter(F.col("userId") == 0).orderBy(F.desc("score")).show(a.top_n, False)
    spark.stop()


if __name__ == "__main__":
    main()