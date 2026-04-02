# Load required PySpark packages
from pyspark.sql import SparkSession

# Create a Spark session
spark = SparkSession.builder \
    .appName("Instacart Market Basket Analysis") \
    .getOrCreate()

# File paths
aisles_file = "gs://dataproc-staging-us-central1-844419417933-tlzd2yl9/data_set/aisles.csv"
departments_file = "gs://dataproc-staging-us-central1-844419417933-tlzd2yl9/data_set/departments.csv"
order_products_file = "gs://dataproc-staging-us-central1-844419417933-tlzd2yl9/data_set/order_products.csv"
orders_file = "gs://dataproc-staging-us-central1-844419417933-tlzd2yl9/data_set/orders.csv"
products_file = "gs://dataproc-staging-us-central1-844419417933-tlzd2yl9/data_set/products.csv"

# Load the datasets into DataFrames
aisles_df = spark.read.csv(aisles_file, header=True, inferSchema=True)
departments_df = spark.read.csv(departments_file, header=True, inferSchema=True)
order_products_df = spark.read.csv(order_products_file, header=True, inferSchema=True)
orders_df = spark.read.csv(orders_file, header=True, inferSchema=True)
products_df = spark.read.csv(products_file, header=True, inferSchema=True)

from pyspark.sql import functions as F

# Load the necessary DataFrames for 'order_products', 'products', and 'aisles'
# Assuming you already have these DataFrames loaded as `order_products_df`, `products_df`, and `aisles_df`

# Step 1: Join order_products with products and aisles
joined_df = order_products_df.join(products_df, "product_id") \
                             .join(aisles_df, "aisle_id")

# Step 2: Group by aisle and count the number of products
aisle_counts_df = joined_df.groupBy("aisle").agg(F.count("product_id").alias("product_count"))

# Step 3: Calculate the average and variance of the product counts per aisle
result_df = aisle_counts_df.groupBy("aisle") \
    .agg(
        F.avg("product_count").alias("mean_product_count"),
        F.variance("product_count").alias("variance_product_count")
    )

# Display the result
result_df.show()





