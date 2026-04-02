from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("Instacart Market Basket Analysis") \
    .getOrCreate()

aisles_file = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/inputs_assi_2/aisles.csv"
departments_file = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/inputs_assi_2/departments.csv"
order_products_file = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/inputs_assi_2/order_products.csv"
orders_file = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/inputs_assi_2/orders.csv"
products_file = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/inputs_assi_2/products.csv"

aisles_df = spark.read.csv(aisles_file, header=True, inferSchema=True)
departments_df = spark.read.csv(departments_file, header=True, inferSchema=True)
order_products_df = spark.read.csv(order_products_file, header=True, inferSchema=True)
orders_df = spark.read.csv(orders_file, header=True, inferSchema=True)
products_df = spark.read.csv(products_file, header=True, inferSchema=True)

laggy_orders_df = orders_df.filter(F.col('days_since_prior_order') > 29).select('order_id')

retargeting_products_df = order_products_df \
    .join(laggy_orders_df, on='order_id') \
    .groupBy('product_id') \
    .agg(F.count('*').alias('num_purchases')) \
    .orderBy(F.desc('num_purchases')) \
    .limit(20)

result_df = products_df \
    .join(retargeting_products_df, on='product_id') \
    .select('product_name', 'num_purchases')

result_df.show()