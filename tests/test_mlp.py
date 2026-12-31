"""Pruebas unitarias e integración de la MLP Multiclase de Riesgo Operativo."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.mlp_model import OperationalRiskMLPPredictor, train_risk_mlp, validate_event_payload


class TestOperationalRiskMLP(unittest.TestCase):
    def test_train_and_classify_three_risk_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            meta = train_risk_mlp(
                dataset_path=tmp_path / "events.csv",
                artifacts_dir=tmp_path / "artifacts",
                epochs=25,
            )
            self.assertGreater(meta["test_accuracy"], 0.85)
            self.assertEqual(len(meta["confusion_matrix"]), 3)
            self.assertTrue((tmp_path / "artifacts" / "risk_mlp.keras").is_file())
            self.assertTrue((tmp_path / "artifacts" / "scaler.joblib").is_file())

            predictor = OperationalRiskMLPPredictor(
                artifacts_dir=tmp_path / "artifacts",
                dataset_path=tmp_path / "events.csv",
            )

            normal = predictor.predict(
                {
                    "tx_amount_usd": 250,
                    "deviation_pct": 5,
                    "control_failures_30d": 0,
                    "manual_overrides": 0,
                    "after_hours_activity": 0,
                    "privileged_access": 0,
                    "third_party_exposure": 0,
                    "unresolved_alerts": 0,
                }
            )
            critical = predictor.predict(
                {
                    "tx_amount_usd": 30000,
                    "deviation_pct": 260,
                    "control_failures_30d": 9,
                    "manual_overrides": 7,
                    "after_hours_activity": 1,
                    "privileged_access": 1,
                    "third_party_exposure": 1,
                    "unresolved_alerts": 8,
                }
            )

            self.assertEqual(normal["predicted_class"], "Normal")
            self.assertEqual(critical["predicted_class"], "Riesgo Crítico")
            self.assertEqual(len(critical["probabilities"]), 3)

    def test_validate_event_rejects_missing_or_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            validate_event_payload({"tx_amount_usd": 100})
        with self.assertRaises(ValueError):
            validate_event_payload(
                {
                    "tx_amount_usd": -10,
                    "deviation_pct": 10,
                    "control_failures_30d": 0,
                    "manual_overrides": 0,
                    "after_hours_activity": 0,
                    "privileged_access": 0,
                    "third_party_exposure": 0,
                    "unresolved_alerts": 0,
                }
            )


if __name__ == "__main__":
    unittest.main()
