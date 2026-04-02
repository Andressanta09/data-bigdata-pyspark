from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml import Pipeline

# Inicializar la sesión de Spark
spark = SparkSession.builder \
    .appName("Logistic Regression with OneHotEncoder in PySpark") \
    .getOrCreate()

# Cargar los datos desde un archivo CSV
data = spark.read.csv("gs://dataproc-staging-us-central1-717292933571-awaqtxab/NetworkIntrusionDetection.csv", header=True, inferSchema=True)

# Mostrar las primeras filas para confirmar que los datos se han cargado correctamente
data.show(5)

# Transformaciones de datos
indexer = StringIndexer(inputCol='label', outputCol='label_index')
encoder = OneHotEncoder(inputCol='label_index', outputCol='label_onehot')
assembler = VectorAssembler(inputCols=[col for col in data.columns if col != 'label'], outputCol='features')
scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures')
lr = LogisticRegression(featuresCol='scaledFeatures', labelCol='label_index', maxIter=100)

# Crear el Pipeline
pipeline = Pipeline(stages=[indexer, encoder, assembler, scaler, lr])

# Dividir los datos en conjuntos de entrenamiento y prueba
train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

# Entrenar el modelo con los datos de entrenamiento
pipeline_model = pipeline.fit(train_data)

# Realizar predicciones en el conjunto de entrenamiento
train_predictions = pipeline_model.transform(train_data)
# Realizar predicciones en el conjunto de prueba
test_predictions = pipeline_model.transform(test_data)

# Evaluar el rendimiento del modelo utilizando métricas adicionales
evaluator_accuracy = MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='accuracy')
evaluator_f1 = MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='f1')
evaluator_precision = MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='weightedPrecision')
evaluator_recall = MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='weightedRecall')

# Evaluar métricas en el conjunto de entrenamiento
train_accuracy = evaluator_accuracy.evaluate(train_predictions)
train_f1 = evaluator_f1.evaluate(train_predictions)
train_precision = evaluator_precision.evaluate(train_predictions)
train_recall = evaluator_recall.evaluate(train_predictions)

print("Resultados del conjunto de entrenamiento:")
print(f"Precisión: {train_accuracy}")
print(f"F1-Score: {train_f1}")
print(f"Precisión (Precision): {train_precision}")
print(f"Exhaustividad (Recall): {train_recall}")

# Evaluar métricas en el conjunto de prueba
test_accuracy = evaluator_accuracy.evaluate(test_predictions)
test_f1 = evaluator_f1.evaluate(test_predictions)
test_precision = evaluator_precision.evaluate(test_predictions)
test_recall = evaluator_recall.evaluate(test_predictions)

print("\nResultados del conjunto de prueba:")
print(f"Precisión: {test_accuracy}")
print(f"F1-Score: {test_f1}")
print(f"Precisión (Precision): {test_precision}")
print(f"Exhaustividad (Recall): {test_recall}")