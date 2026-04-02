from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer, OneHotEncoder
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml import Pipeline
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

spark = SparkSession.builder \
    .appName("Logistic Regression with OneHotEncoder in PySpark") \
    .getOrCreate()

data = spark.read.csv("gs://dataproc-staging-us-central1-717292933571-awaqtxab/NetworkIntrusionDetection.csv", header=True, inferSchema=True)

data.show(10)

indexer = StringIndexer(inputCol='label', outputCol='label_index')
encoder = OneHotEncoder(inputCol='label_index', outputCol='label_onehot')
assembler = VectorAssembler(inputCols=[col for col in data.columns if col != 'label'], outputCol='features')
scaler = StandardScaler(inputCol='features', outputCol='scaledFeatures')
lr = LogisticRegression(featuresCol='scaledFeatures', labelCol='label_index', maxIter=100)

pipeline = Pipeline(stages=[indexer, encoder, assembler, scaler, lr])

train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

pipeline_model = pipeline.fit(train_data)
test_predictions = pipeline_model.transform(test_data)

predictions_pd = test_predictions.select('label_index', 'prediction').toPandas()

print("Reporte de clasificación para el conjunto de prueba:")
print(classification_report(predictions_pd['label_index'], predictions_pd['prediction']))

print("Matriz de confusión para el conjunto de prueba:")
print(confusion_matrix(predictions_pd['label_index'], predictions_pd['prediction']))

param_grid = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.01, 0.1, 1.0, 10.0]) \
    .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0]) \
    .addGrid(lr.maxIter, [100, 200]) \
    .build()

crossval = CrossValidator(estimator=pipeline,
                          estimatorParamMaps=param_grid,
                          evaluator=MulticlassClassificationEvaluator(labelCol='label_index', predictionCol='prediction', metricName='accuracy'),
                          numFolds=3)

cv_model = crossval.fit(train_data)

cv_predictions = cv_model.transform(test_data)

cv_predictions_pd = cv_predictions.select('label_index', 'prediction').toPandas()

print("Reporte de clasificación para el modelo ajustado:")
print(classification_report(cv_predictions_pd['label_index'], cv_predictions_pd['prediction']))

print("Matriz de confusión para el modelo ajustado:")
print(confusion_matrix(cv_predictions_pd['label_index'], cv_predictions_pd['prediction']))