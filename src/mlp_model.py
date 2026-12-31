"""Red Neuronal Profunda (MLP con BatchNormalization y Dropout) en TensorFlow/Keras
para clasificación multiclase de riesgo operativo (Normal / Anomalía Operativa / Riesgo Crítico).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from .dataset import CLASS_NAMES, FEATURE_COLUMNS, FEATURE_LABELS, TARGET_COLUMN, ensure_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "operational_risk_events.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CLASS_RECOMMENDATIONS: dict[str, str] = {
    "Normal": "Evento dentro del apetito de riesgo; continuar operación estándar con monitoreo rutinario.",
    "Anomalía Operativa": "Activar revisión del dueño del control, documentar causa raíz y verificar excepciones manuales.",
    "Riesgo Crítico": "Contención preventiva inmediata y escalamiento obligatorio al equipo de Riesgo Operativo / Compliance.",
}


def validate_event_payload(payload: dict[str, Any]) -> dict[str, float]:
    """Valida rangos y tipos de las 8 variables de entrada."""
    ranges: dict[str, tuple[float, float]] = {
        "tx_amount_usd": (0.0, 5_000_000.0),
        "deviation_pct": (0.0, 1000.0),
        "control_failures_30d": (0, 100),
        "manual_overrides": (0, 100),
        "after_hours_activity": (0, 1),
        "privileged_access": (0, 1),
        "third_party_exposure": (0, 1),
        "unresolved_alerts": (0, 100),
    }
    cleaned: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        if col not in payload:
            raise ValueError(f"Falta el campo obligatorio '{col}'.")
        try:
            val = float(payload[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"El campo '{col}' debe ser numérico.") from exc
        if not np.isfinite(val):
            raise ValueError(f"El campo '{col}' contiene un valor no finito.")
        low, high = ranges[col]
        if val < low or val > high:
            raise ValueError(f"El campo '{col}' debe estar entre {low} y {high}.")
        cleaned[col] = val
    return cleaned


def build_risk_mlp(input_dim: int = len(FEATURE_COLUMNS), num_classes: int = len(CLASS_NAMES)) -> tf.keras.Model:
    """Construye una MLP profunda con BatchNormalization y Dropout en Keras."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,), name="input_features_8"),
            tf.keras.layers.Dense(64, activation="relu", name="dense_64"),
            tf.keras.layers.BatchNormalization(name="batch_norm_1"),
            tf.keras.layers.Dropout(0.30, name="dropout_1"),
            tf.keras.layers.Dense(32, activation="relu", name="dense_32"),
            tf.keras.layers.BatchNormalization(name="batch_norm_2"),
            tf.keras.layers.Dropout(0.25, name="dropout_2"),
            tf.keras.layers.Dense(16, activation="relu", name="dense_16"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="softmax_3"),
        ],
        name="OperationalRiskMLP",
    )
    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_risk_mlp(
    *,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    epochs: int = 35,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Entrena la MLP con StandardScaler (sin leakage), class_weight y EarlyStopping."""
    tf.keras.utils.set_random_seed(seed)
    df = ensure_dataset(dataset_path, seed=seed)
    X = df[list(FEATURE_COLUMNS)].astype(np.float32)
    y = df[TARGET_COLUMN].astype(np.int32).to_numpy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_map = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_risk_mlp()
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_map,
        callbacks=[early_stop],
        verbose=0,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    probs = model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    macro_f1 = float(f1_score(y_test, preds, average="macro"))
    per_class_f1 = f1_score(y_test, preds, average=None).tolist()
    cm = confusion_matrix(y_test, preds).tolist()

    layers_summary = [
        {
            "name": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": str(layer.output_shape),
            "params": int(layer.count_params()),
        }
        for layer in model.layers
    ]

    hist_dict = {
        "loss": [round(float(v), 4) for v in history.history.get("loss", [])],
        "val_loss": [round(float(v), 4) for v in history.history.get("val_loss", [])],
        "accuracy": [round(float(v), 4) for v in history.history.get("accuracy", [])],
        "val_accuracy": [round(float(v), 4) for v in history.history.get("val_accuracy", [])],
    }

    feature_stats = {
        col: {
            "mean": round(float(X_train_raw[col].mean()), 4),
            "std": round(float(X_train_raw[col].std() or 1.0), 4),
        }
        for col in FEATURE_COLUMNS
    }

    metadata: dict[str, Any] = {
        "framework": f"TensorFlow {tf.__version__} / Keras",
        "model_name": model.name,
        "total_params": int(model.count_params()),
        "dataset_total": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_names": list(CLASS_NAMES),
        "epochs_trained": len(hist_dict["loss"]),
        "test_accuracy": round(float(test_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {name: round(float(val), 4) for name, val in zip(CLASS_NAMES, per_class_f1)},
        "confusion_matrix": cm,
        "history": hist_dict,
        "layers": layers_summary,
        "feature_labels": dict(FEATURE_LABELS),
        "feature_stats": feature_stats,
    }

    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    model.save(art_dir / "risk_mlp.keras")
    joblib.dump(scaler, art_dir / "scaler.joblib")
    (art_dir / "metrics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


class OperationalRiskMLPPredictor:
    """Cargador de MLP Keras + StandardScaler con clasificación multiclase explicable."""

    def __init__(
        self,
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
        dataset_path: Path | str = DEFAULT_DATASET_PATH,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.dataset_path = Path(dataset_path)
        self.model: tf.keras.Model | None = None
        self.scaler: StandardScaler | None = None
        self.metadata: dict[str, Any] = {}
        self.load_or_train()

    def load_or_train(self) -> dict[str, Any]:
        model_file = self.artifacts_dir / "risk_mlp.keras"
        scaler_file = self.artifacts_dir / "scaler.joblib"
        metrics_file = self.artifacts_dir / "metrics.json"
        if not model_file.is_file() or not scaler_file.is_file() or not metrics_file.is_file():
            self.metadata = train_risk_mlp(
                dataset_path=self.dataset_path,
                artifacts_dir=self.artifacts_dir,
            )
            self.model = tf.keras.models.load_model(model_file)
            self.scaler = joblib.load(scaler_file)
            return self.metadata

        self.model = tf.keras.models.load_model(model_file)
        self.scaler = joblib.load(scaler_file)
        self.metadata = json.loads(metrics_file.read_text(encoding="utf-8"))
        return self.metadata

    def retrain(self, epochs: int = 35) -> dict[str, Any]:
        self.metadata = train_risk_mlp(
            dataset_path=self.dataset_path,
            artifacts_dir=self.artifacts_dir,
            epochs=epochs,
        )
        self.model = tf.keras.models.load_model(self.artifacts_dir / "risk_mlp.keras")
        self.scaler = joblib.load(self.artifacts_dir / "scaler.joblib")
        return self.metadata

    def predict(self, payload: dict[str, Any], *, event_id: str = "EVT-001") -> dict[str, Any]:
        features = validate_event_payload(payload)
        frame = pd.DataFrame([features], columns=list(FEATURE_COLUMNS))
        scaled = self.scaler.transform(frame)
        probs = self.model.predict(scaled, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        # Z-scores respecto al conjunto de entrenamiento para señalar señales operativas activas
        stats = self.metadata["feature_stats"]
        signals = []
        for col in FEATURE_COLUMNS:
            z = (features[col] - stats[col]["mean"]) / max(stats[col]["std"], 1e-6)
            signals.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS[col],
                    "value": features[col],
                    "z_score": round(float(z), 2),
                    "elevated": bool(z >= 0.75),
                }
            )
        signals.sort(key=lambda item: item["z_score"], reverse=True)

        return {
            "event_id": event_id,
            "model_name": self.metadata["model_name"],
            "predicted_class_id": pred_idx,
            "predicted_class": pred_label,
            "confidence": round(confidence, 4),
            "confidence_pct": round(confidence * 100, 1),
            "recommendation": CLASS_RECOMMENDATIONS[pred_label],
            "probabilities": [
                {
                    "class_id": idx,
                    "class_name": name,
                    "prob": round(float(probs[idx]), 4),
                    "pct": round(float(probs[idx]) * 100, 1),
                }
                for idx, name in enumerate(CLASS_NAMES)
            ],
            "features": features,
            "top_signals": signals[:4],
        }
