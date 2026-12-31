# IADeepLearning — Red Neuronal Profunda (MLP) para Clasificación Multiclase de Riesgo Operativo

Proyecto real de **Deep Learning con TensorFlow / Keras** que entrena una **Red Neuronal Profunda (MLP con `BatchNormalization`, `Dropout`, pesos balanceados y `EarlyStopping`)** para clasificar eventos de riesgo operativo en **3 niveles (`Normal`, `Anomalía Operativa`, `Riesgo Crítico`)**, junto con una **interfaz web interactiva** para evaluar eventos en vivo y analizar las curvas de aprendizaje y matriz de confusión 3×3.

## Arquitectura de la Red Neuronal (MLP)

```mermaid
flowchart LR
    IN["8 Indicadores Operativos (StandardScaler)"] --> D1["Dense (64, ReLU) + BatchNorm + Dropout (0.30)"]
    D1 --> D2["Dense (32, ReLU) + BatchNorm + Dropout (0.25)"]
    D2 --> D3["Dense (16, ReLU)"]
    D3 --> OUT["Dense (3, Softmax) -> Normal / Anomalía / Riesgo Crítico"]
```

- **Entrenamiento riguroso:** `StandardScaler` ajustado exclusivamente sobre el conjunto de entrenamiento (cero *data leakage*), split estratificado `80/20`, `class_weight="balanced"` y `EarlyStopping(monitor="val_loss", restore_best_weights=True)`.
- **8 Indicadores de entrada:** monto operativo (USD), desviación sobre línea base (%), fallas de control (30 días), anulaciones manuales, actividad fuera de horario, acceso privilegiado, exposición a tercero externo y alertas previas sin cerrar.

## Inicio Rápido

```bash
pip install -r requirements.txt

# 1. Entrenar la Red Neuronal MLP en TensorFlow/Keras
python3 -m src.cli --train

# 2. Clasificar los 3 escenarios demo (Normal, Anomalía Operativa, Riesgo Crítico)
python3 -m src.cli --demo

# 3. Levantar la interfaz web interactiva (sin clave)
python3 -m src.server --port 8092
```

Abre `http://127.0.0.1:8092` para evaluar eventos en vivo, ver las probabilidades Softmax de las 3 clases, las curvas reales `Train vs Validation Accuracy`, la matriz de confusión 3×3 y el detalle de capas y parámetros.

### Pruebas Automatizadas

```bash
python3 -m unittest discover -s tests -v
```

> Consulta detalles técnicos de regularización, balanceo de clases y contratos HTTP en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
