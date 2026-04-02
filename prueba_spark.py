from pyspark.sql import SparkSession
from pyspark.sql.functions import avg

spark = SparkSession.builder \
    .appName("VerificarSpark") \
    .master("local[*]") \
    .getOrCreate()

print("✅ SparkSession iniciada")

data = [("Ana", 23), ("Luis", 34), ("Pedro", 45)]
columns = ["nombre", "edad"]

df = spark.createDataFrame(data, columns)
df.show()
df.select(avg("edad")).show()

spark.stop()
print("✅ SparkSession detenida")