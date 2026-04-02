try:
    import pyspark
    print("PySpark is installed correctly.")
except ImportError as e:
    print("PySpark is not installed.")

# Import necessary packages for Spark session
from pyspark.sql import SparkSession

# Import functions for DataFrame operations
from pyspark.sql import functions as F


from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, DoubleType, TimestampType

spark = SparkSession.builder\
        .appName("VerfyPySparkInstallation")\
        .getOrCreate()

df = spark.read.csv("C:\\Users\\felip\\Downloads\\data.csv", header=True, inferSchema=True)
#df = spark.createDataFrame([(1, "one"), (2, "two"), (3, "three")], ["number", "word"])
#df.show()