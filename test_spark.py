
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("CME7105-Recommendation-System")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

print("Spark version:", spark.version)

data = [
    (1, 101, 4.5),
    (1, 102, 3.0),
    (2, 101, 5.0),
]

df = spark.createDataFrame(
    data, ["userId", "movieId", "rating"]
)

df.show()
print("Total ratings:", df.count())

spark.stop()
