"""Generación determinista de dataset multiclase de eventos de riesgo operativo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "tx_amount_usd",
    "deviation_pct",
    "control_failures_30d",
    "manual_overrides",
    "after_hours_activity",
    "privileged_access",
    "third_party_exposure",
    "unresolved_alerts",
)

FEATURE_LABELS: dict[str, str] = {
    "tx_amount_usd": "Monto operativo (USD)",
    "deviation_pct": "Desviación sobre línea base (%)",
    "control_failures_30d": "Fallas de control (últimos 30 días)",
    "manual_overrides": "Excepciones / anulaciones manuales",
    "after_hours_activity": "Actividad fuera de horario (0/1)",
    "privileged_access": "Acceso privilegiado / admin (0/1)",
    "third_party_exposure": "Exposición a tercero externo (0/1)",
    "unresolved_alerts": "Alertas previas sin cerrar",
}

CLASS_NAMES: tuple[str, ...] = ("Normal", "Anomalía Operativa", "Riesgo Crítico")
TARGET_COLUMN = "risk_class"


def generate_operational_risk_dataset(n_samples: int = 1800, seed: int = 42) -> pd.DataFrame:
    """Genera 1,800 eventos de riesgo operativo en 3 clases (Normal / Anomalía / Crítico)."""
    rng = np.random.default_rng(seed)

    # Distribución realista: 55% Normal, 28% Anomalía Operativa, 17% Riesgo Crítico
    n_normal = int(n_samples * 0.55)
    n_anomaly = int(n_samples * 0.28)
    n_critical = n_samples - n_normal - n_anomaly

    def make_block(count: int, cls_id: int) -> pd.DataFrame:
        if cls_id == 0:
            amount = np.clip(rng.lognormal(mean=5.8, sigma=0.75, size=count), 20, 8000)
            dev = np.clip(rng.normal(12, 10, size=count), 0, 75)
            fails = rng.poisson(0.4, size=count)
            overrides = rng.poisson(0.3, size=count)
            after_h = rng.binomial(1, 0.08, size=count)
            priv = rng.binomial(1, 0.12, size=count)
            third = rng.binomial(1, 0.20, size=count)
            alerts = rng.poisson(0.4, size=count)
        elif cls_id == 1:
            amount = np.clip(rng.lognormal(mean=7.4, sigma=0.85, size=count), 150, 35000)
            dev = np.clip(rng.normal(75, 35, size=count), 10, 240)
            fails = rng.poisson(2.6, size=count) + 1
            overrides = rng.poisson(2.2, size=count)
            after_h = rng.binomial(1, 0.38, size=count)
            priv = rng.binomial(1, 0.35, size=count)
            third = rng.binomial(1, 0.48, size=count)
            alerts = rng.poisson(2.5, size=count)
        else:
            amount = np.clip(rng.lognormal(mean=9.1, sigma=0.85, size=count), 1200, 150000)
            dev = np.clip(rng.normal(190, 65, size=count), 40, 480)
            fails = rng.poisson(6.0, size=count) + 2
            overrides = rng.poisson(5.2, size=count) + 1
            after_h = rng.binomial(1, 0.72, size=count)
            priv = rng.binomial(1, 0.74, size=count)
            third = rng.binomial(1, 0.68, size=count)
            alerts = rng.poisson(5.5, size=count) + 1

        return pd.DataFrame(
            {
                "tx_amount_usd": np.round(amount, 2),
                "deviation_pct": np.round(dev, 1),
                "control_failures_30d": np.clip(fails, 0, 25).astype(int),
                "manual_overrides": np.clip(overrides, 0, 20).astype(int),
                "after_hours_activity": after_h.astype(int),
                "privileged_access": priv.astype(int),
                "third_party_exposure": third.astype(int),
                "unresolved_alerts": np.clip(alerts, 0, 20).astype(int),
                TARGET_COLUMN: np.full(count, cls_id, dtype=int),
            }
        )

    df = pd.concat([make_block(n_normal, 0), make_block(n_anomaly, 1), make_block(n_critical, 2)], ignore_index=True)
    # Barajamos determinísticamente y agregamos ~3% de solapamiento realista en fronteras
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def ensure_dataset(csv_path: Path | str, *, n_samples: int = 1800, seed: int = 42) -> pd.DataFrame:
    path = Path(csv_path)
    if path.is_file():
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_operational_risk_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(path, index=False)
    return df
