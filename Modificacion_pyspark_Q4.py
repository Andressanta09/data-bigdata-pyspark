from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml import Pipeline

spark = SparkSession.builder \
    .appName("Logistic Regression with OneHotEncoder in PySpark") \
    .getOrCreate()

data = spark.read.csv("gs://dataproc-staging-us-central1-717292933571-awaqtxab/NetworkIntrusionDetection.csv", header=True, inferSchema=True)

data.show(5)

indexer = StringIndexer(inputCol='label', outputCol='label_index')

encoder = OneHotEncoder(inputCol='label_index', outputCol='label_onehot')

assembler = VectorAssembler(inputCols=[col for col in data.columns if col != 'label'], outputCol='features')

scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures')

lr = LogisticRegression(featuresCol='scaledFeatures', labelCol='label_index', maxIter=100)

pipeline = Pipeline(stages=[indexer, encoder, assembler, scaler, lr])

train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

pipeline_model = pipeline.fit(train_data)

predictions = pipeline_model.transform(test_data)

predictions.select('label_index', 'prediction', 'probability').show(5)

evaluator = MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='accuracy')
accuracy = evaluator.evaluate(predictions)

print(f"Precisión del modelo en el conjunto de prueba: {accuracy}")

param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1, 1.0, 10.0]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
    .addGrid(lr.maxIter, [100, 200]) \
    .build()

crossval = CrossValidator(estimator=pipeline,
                          estimatorParamMaps=param_grid,
                          evaluator=evaluator,
                          numFolds=3)

cv_model = crossval.fit(train_data)

cv_predictions = cv_model.transform(test_data)
cv_accuracy = evaluator.evaluate(cv_predictions)

print(f"Precisión del modelo ajustado en el conjunto de prueba: {cv_accuracy}")
print("Mejores hiperparámetros encontrados:")
print(cv_model.bestModel.stages[-1].extractParamMap())

# cv_predictions.select('label_index', 'prediction', 'probability').show(5)

# output_path = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/predictions.csv"
# cv_predictions.select('label_index', 'prediction', 'probability') \
#     .write.mode('overwrite') \
#     .option("header", True) \
#     .csv(output_path)

# print(f"Resultados de las predicciones guardados en: {output_path}")

cv_predictions.select('label_index', 'prediction', 'probability').show(5)

output_path = "gs://dataproc-staging-us-central1-717292933571-awaqtxab/predictions_output"

cv_predictions.select('label_index', 'prediction', 'probability') \
    .write.mode('overwrite') \
    .option("header", True) \
    .csv(output_path)

print(f"Resultados de las predicciones guardados en: {output_path}")
