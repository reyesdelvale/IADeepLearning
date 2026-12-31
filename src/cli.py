"""CLI para entrenar la Red Neuronal MLP y clasificar eventos de riesgo operativo."""

from __future__ import annotations

import argparse
import json
import sys

from .mlp_model import OperationalRiskMLPPredictor, train_risk_mlp

DEMO_EVENTS = [
    (
        "EVT-NORMAL",
        {
            "tx_amount_usd": 320.0,
            "deviation_pct": 8.0,
            "control_failures_30d": 0,
            "manual_overrides": 0,
            "after_hours_activity": 0,
            "privileged_access": 0,
            "third_party_exposure": 0,
            "unresolved_alerts": 0,
        },
    ),
    (
        "EVT-ANOMALIA",
        {
            "tx_amount_usd": 2400.0,
            "deviation_pct": 85.0,
            "control_failures_30d": 3,
            "manual_overrides": 2,
            "after_hours_activity": 1,
            "privileged_access": 0,
            "third_party_exposure": 1,
            "unresolved_alerts": 2,
        },
    ),
    (
        "EVT-CRITICO",
        {
            "tx_amount_usd": 22500.0,
            "deviation_pct": 240.0,
            "control_failures_30d": 8,
            "manual_overrides": 6,
            "after_hours_activity": 1,
            "privileged_access": 1,
            "third_party_exposure": 1,
            "unresolved_alerts": 7,
        },
    ),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.cli",
        description="IADeepLearning — Red Neuronal Profunda (MLP) para Riesgo Operativo Multiclase.",
    )
    parser.add_argument("--train", action="store_true", help="Entrena la MLP en TensorFlow/Keras.")
    parser.add_argument("--epochs", type=int, default=35, help="Épocas máximas (EarlyStopping activo).")
    parser.add_argument("--demo", action="store_true", help="Clasifica 3 eventos de ejemplo (Normal/Anomalía/Crítico).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Salida JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.train:
        meta = train_risk_mlp(epochs=args.epochs)
        if args.as_json:
            print(json.dumps(meta, ensure_ascii=False, indent=2))
        else:
            print(f"Framework   : {meta['framework']}")
            print(f"Modelo      : {meta['model_name']} ({meta['total_params']:,} parámetros)")
            print(f"Dataset     : {meta['dataset_total']} eventos ({meta['train_samples']} train / {meta['test_samples']} test)")
            print(f"Épocas      : {meta['epochs_trained']} (EarlyStopping activo)")
            print(f"Test Acc    : {meta['test_accuracy'] * 100:.2f}% | Macro-F1: {meta['macro_f1']:.4f} | Test Loss: {meta['test_loss']:.4f}")
            print(f"F1 por clase: {meta['per_class_f1']}")
        return 0

    if args.demo:
        predictor = OperationalRiskMLPPredictor()
        preds = [predictor.predict(ev, event_id=eid) for eid, ev in DEMO_EVENTS]
        if args.as_json:
            print(json.dumps(preds, ensure_ascii=False, indent=2))
        else:
            for p in preds:
                probs_str = " | ".join(f"{item['class_name']}={item['pct']}%" for item in p["probabilities"])
                print(f"=== {p['event_id']} -> {p['predicted_class'].upper()} ({p['confidence_pct']}%) ===")
                print(f"Softmax : {probs_str}")
                print(f"Acción  : {p['recommendation']}\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
