from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

# Inicializar la sesión de Spark
spark = SparkSession.builder \
    .appName("Logistic Regression with PySpark") \
    .getOrCreate()

# Cargar los datos desde un archivo CSV a un DataFrame de Spark
data = spark.read.csv("gs://dataproc-staging-us-central1-717292933571-awaqtxab/NetworkIntrusionDetection.csv", header=True, inferSchema=True)

# Mostrar las primeras filas para verificar que se haya cargado correctamente
data.show(5)

# Separar las características (X) del target (y)
assembler = VectorAssembler(inputCols=[col for col in data.columns if col != 'label'], outputCol='features')
data = assembler.transform(data).select('features', 'label')

# Dividir los datos en conjuntos de entrenamiento y prueba
train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

# Escalar las características
scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures')
scaler_model = scaler.fit(train_data)
train_data = scaler_model.transform(train_data).select('scaledFeatures', 'label')
test_data = scaler_model.transform(test_data).select('scaledFeatures', 'label')

# Crear el modelo de regresión logística
lr = LogisticRegression(featuresCol='scaledFeatures', labelCol='label', maxIter=100)

# Configurar el grid de hiperparámetros para la búsqueda
param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1, 1.0, 10.0]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
    .addGrid(lr.maxIter, [100, 200]) \
    .build()

# Configurar el evaluador
evaluator = MulticlassClassificationEvaluator(labelCol='label', metricName='accuracy')

# Configurar la validación cruzada
crossval = CrossValidator(estimator=lr,
                          estimatorParamMaps=param_grid,
                          evaluator=evaluator,
                          numFolds=3)

# Entrenar el modelo con validación cruzada
cv_model = crossval.fit(train_data)

# Evaluar el mejor modelo en el conjunto de prueba
predictions = cv_model.transform(test_data)
accuracy = evaluator.evaluate(predictions)

# Mostrar la precisión y los mejores hiperparámetros
print(f"Precisión en el conjunto de prueba: {accuracy}")
print("Mejores hiperparámetros encontrados:")
print(cv_model.bestModel.extractParamMap())

# Imprimir el reporte de clasificación y la matriz de confusión
predictions.select('label', 'prediction').show(5)