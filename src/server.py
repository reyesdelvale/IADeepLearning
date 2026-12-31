"""Micro-servicio HTTP e interfaz web para IADeepLearning (MLP Multiclase de Riesgo Operativo)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .mlp_model import DEFAULT_ARTIFACTS_DIR, DEFAULT_DATASET_PATH, OperationalRiskMLPPredictor

MAX_BODY_BYTES = 32 * 1024
WEB_INDEX_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


def make_handler(
    *,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    index_path: Path = WEB_INDEX_PATH,
) -> type[BaseHTTPRequestHandler]:
    predictor = OperationalRiskMLPPredictor(artifacts_dir=artifacts_dir, dataset_path=dataset_path)
    lock = threading.Lock()

    class MLPRequestHandler(BaseHTTPRequestHandler):
        server_version = "IADeepLearningMLPHTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("DL_QUIET_LOGS") == "1":
                return
            super().log_message(format, *args)

        def _send_security_headers(self, *, is_html: bool = False) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if is_html:
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:;",
                )

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                if not index_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Interfaz web no encontrada."})
                    return
                html = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self._send_security_headers(is_html=True)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/metrics":
                with lock:
                    meta = dict(predictor.metadata)
                self._send_json(HTTPStatus.OK, meta)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ruta no encontrada."})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/retrain":
                with lock:
                    meta = predictor.retrain()
                self._send_json(HTTPStatus.OK, meta)
                return

            if path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ruta no encontrada."})
                return

            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Falta Content-Length."})
                return
            try:
                content_length = int(raw_length)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Content-Length inválido."})
                return
            if content_length <= 0 or content_length > MAX_BODY_BYTES:
                status = HTTPStatus.REQUEST_ENTITY_TOO_LARGE if content_length > MAX_BODY_BYTES else HTTPStatus.BAD_REQUEST
                self._send_json(status, {"error": "Tamaño de payload inválido."})
                return

            try:
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON UTF-8 inválido."})
                return

            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "El JSON debe ser un objeto."})
                return

            event_id = str(payload.get("event_id") or "EVT-WEB-01").strip()[:64] or "EVT-WEB-01"
            try:
                with lock:
                    result = predictor.predict(payload, event_id=event_id)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, {"result": result})

    return MLPRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8092,
    *,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
) -> ThreadingHTTPServer:
    handler = make_handler(artifacts_dir=artifacts_dir, dataset_path=dataset_path)
    return ThreadingHTTPServer((host, port), handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m src.server",
        description="Levanta el dashboard de la Red Neuronal MLP para Clasificación Multiclase de Riesgo.",
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8092")))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    print(f"IADeepLearning (MLP Riesgo Operativo) activo en http://{args.host}:{actual_port}")
    print("Presiona Ctrl+C para detener el servidor.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
