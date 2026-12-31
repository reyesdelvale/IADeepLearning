# Arquitectura Técnica — IADeepLearning (MLP Multiclase de Riesgo Operativo)

## 1. Red Neuronal Profunda (`src/mlp_model.py`)

El modelo `OperationalRiskMLP` implementa un perceptrón multicapa profundo en **TensorFlow / Keras** diseñado para datos tabulares de riesgo operativo:
- **Normalización sin fuga de datos:** `StandardScaler` se entrena exclusivamente con `X_train` y se persiste en `artifacts/scaler.joblib` para replicar exactamente la transformación en inferencia.
- **Regularización:** `BatchNormalization` tras cada capa oculta principal + `Dropout(0.30)` y `Dropout(0.25)` para controlar sobreajuste.
- **Desbalance de clases:** `compute_class_weight("balanced")` compensa la menor frecuencia relativa de eventos críticos durante el entrenamiento.
- **Salida multiclase:** capa `Dense(3, activation="softmax")` optimizada con `sparse_categorical_crossentropy` y `EarlyStopping(patience=6, restore_best_weights=True)`.

## 2. Explicabilidad Operativa

Junto con las probabilidades Softmax de las 3 clases (`Normal`, `Anomalía Operativa`, `Riesgo Crítico`), cada predicción reporta los 4 indicadores con mayor desviación estandarizada (*z-score*) frente a la línea base de entrenamiento, facilitando la auditoría por parte de analistas de Riesgo y Compliance.

## 3. Contratos HTTP (`src/server.py`)

- `GET /` — Interfaz web interactiva (`web/index.html`) servida con `Content-Security-Policy`, `X-Content-Type-Options: nosniff` y `X-Frame-Options: DENY`.
- `GET /api/metrics` — Accuracy, Macro-F1, F1 por clase, historial `loss/accuracy`, matriz de confusión 3×3 y arquitectura de capas.
- `POST /api/predict` — Valida tipos y rangos de las 8 variables y devuelve clase predicha, probabilidades Softmax, recomendación operativa y top señales.
- `POST /api/retrain` — Re-entrena la red neuronal y actualiza `risk_mlp.keras`, `scaler.joblib` y `metrics.json`.
