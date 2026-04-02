import os
from pyspark.sql import SparkSession

# Asegurarse de que Spark y Java tengan rutas correctas
os.environ['JAVA_HOME'] = r"C:\Program Files\Java\jdk-11"
os.environ['HADOOP_HOME'] = r"C:\hadoop"
os.environ['SPARK_LOCAL_DIRS'] = r"C:\spark-tmp"

# Forzar creación del directorio temporal si no existe
if not os.path.exists(r"C:\spark-tmp"):
    os.makedirs(r"C:\spark-tmp")
if not os.path.exists(r"C:\tmp"):
    os.makedirs(r"C:\tmp")

print("Iniciando SparkSession...")

# Crear SparkSession
spark = SparkSession.builder \
    .appName("TestSparkWindows") \
    .master("local[*]") \
    .config("spark.driver.memory", "2g") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()

print("✅ SparkSession iniciada correctamente.")

spark.stop()
print("✅ Spark detenida correctamente.")