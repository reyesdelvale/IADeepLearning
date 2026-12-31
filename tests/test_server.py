"""Pruebas HTTP reales del servicio MLP de IADeepLearning."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from src.mlp_model import train_risk_mlp
from src.server import create_server


def _http(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict | str]:
    headers: dict[str, str] = {}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, json.loads(raw) if "application/json" in ctype else raw
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class TestMLPServer(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["DL_QUIET_LOGS"] = "1"
        self.tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self.tmp.name)
        train_risk_mlp(
            dataset_path=tmp_path / "events.csv",
            artifacts_dir=tmp_path / "artifacts",
            epochs=20,
        )
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            artifacts_dir=tmp_path / "artifacts",
            dataset_path=tmp_path / "events.csv",
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def test_ui_metrics_and_multiclass_predict(self) -> None:
        st, html = _http(f"{self.base_url}/")
        self.assertEqual(st, 200)
        self.assertIn("IADeepLearning", html)

        mst, metrics = _http(f"{self.base_url}/api/metrics")
        self.assertEqual(mst, 200)
        self.assertEqual(len(metrics["class_names"]), 3)

        pst, pred = _http(
            f"{self.base_url}/api/predict",
            method="POST",
            payload={
                "event_id": "HTTP-CRIT",
                "tx_amount_usd": 25000,
                "deviation_pct": 250,
                "control_failures_30d": 8,
                "manual_overrides": 6,
                "after_hours_activity": 1,
                "privileged_access": 1,
                "third_party_exposure": 1,
                "unresolved_alerts": 7,
            },
        )
        self.assertEqual(pst, 200)
        self.assertEqual(pred["result"]["predicted_class"], "Riesgo Crítico")

        bad_st, _ = _http(f"{self.base_url}/api/predict", method="POST", payload={"tx_amount_usd": -1})
        self.assertEqual(bad_st, 400)


if __name__ == "__main__":
    unittest.main()
