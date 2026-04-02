import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV

file_path = "C:/Users/felip/Downloads/NetworkIntrusionDetection.csv"  # Reemplaza 'ruta/del/archivo.csv' con la ruta a tu archivo CSV
data = pd.read_csv(file_path)

# Muestra las primeras filas para verificar que se haya cargado correctamente
print("Primeras filas del dataset:")
print(data.head())

# Separar las características (X) del target (y)
X = data.drop('label', axis=1)  # Reemplaza 'target_column' con el nombre de tu columna objetivo
y = data['label']

# Dividir los datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalar las características para que tengan una media de 0 y una desviación estándar de 1
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Crear el modelo de regresión logística
model = LogisticRegression(multi_class='ovr', solver='lbfgs', max_iter=1000)

# Entrenar el modelo con los datos de entrenamiento
model.fit(X_train_scaled, y_train)

# Realizar predicciones en el conjunto de prueba
y_pred = model.predict(X_test_scaled)

# Imprimir el reporte de clasificación y la matriz de confusión
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

# Definir el grid de hiperparámetros para probar de manera aleatoria
param_dist = {
    'C': np.logspace(-3, 3, 10),  # Valores en una escala logarítmica para mayor cobertura
    'solver': ['newton-cg', 'lbfgs', 'liblinear'],
    'max_iter': [100, 200, 500, 1000]
}

# Crear el objeto RandomizedSearchCV para buscar los mejores parámetros
random_search = RandomizedSearchCV(
    LogisticRegression(multi_class='ovr'),
    param_distributions=param_dist,
    n_iter=20,  # Número de combinaciones aleatorias a probar
    cv=3,  # Validación cruzada menos intensiva
    scoring='accuracy',
    random_state=42,
    n_jobs=-1  # Usar todos los núcleos disponibles para acelerar el proceso
)

# Entrenar el modelo con la búsqueda aleatoria
random_search.fit(X_train_scaled, y_train)

# Imprimir los mejores parámetros encontrados y su puntuación
print("\nMejores hiperparámetros encontrados:")
print(random_search.best_params_)

print("\nMejor puntuación de validación cruzada:")
print(random_search.best_score_)

y_pred_best = random_search.predict(X_test_scaled)

print("\nReporte de clasificación del modelo ajustado:")
print(classification_report(y_test, y_pred_best))

print("\nMatriz de confusión del modelo ajustado:")
print(confusion_matrix(y_test, y_pred_best))