"""Веб-сервер ИАС «РадиоАналитика» на базе стандартного модуля http.server."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from typing import Any, Dict, Type

import pandas as pd

from facade import WirelessIASFacade
from models.entities import ProductSample, TransportationProblem


def create_handler(facade: WirelessIASFacade, static_dir: str) -> Type[BaseHTTPRequestHandler]:
    class IASRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            return json.loads(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            try:
                if path in ("/", "/index.html"):
                    index_path = os.path.join(static_dir, "index.html")
                    with open(index_path, "rb") as f:
                        content = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                elif path == "/api/quality/catalog":
                    self._send_json(facade.get_product_catalog())
                elif path == "/api/forecast/overview":
                    self._send_json(facade.get_forecast_overview())
                elif path == "/api/optimization/current":
                    self._send_json(facade.solve_optimization())
                elif path == "/api/dashboard":
                    self._send_json(facade.get_dashboard())
                else:
                    self._send_json({"error": "Маршрут не найден"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            try:
                data = self._read_json()
                if path == "/api/quality/evaluate":
                    ptype = data["product_type"]
                    strategy = data.get("strategy", "additive")
                    raw_samples = data.get("samples")
                    samples = None
                    if raw_samples is not None:
                        samples = [
                            ProductSample(
                                name=str(s["name"]),
                                values={k: float(v) for k, v in s["values"].items()},
                            )
                            for s in raw_samples
                        ]
                    self._send_json(facade.evaluate_quality(ptype, strategy, samples))
                elif path == "/api/quality/upload_csv":
                    ptype = data["product_type"]
                    strategy = data.get("strategy", "additive")
                    csv_text = data["csv_text"]
                    df = pd.read_csv(io.StringIO(csv_text))
                    _, _, criteria = facade.quality_evaluator.STRATEGIES, None, None
                    from services.quality import ProductCatalogFactory
                    _, _, crit_specs = ProductCatalogFactory.get_spec(ptype)
                    keys = [c.key for c in crit_specs]
                    samples = [
                        ProductSample(
                            name=str(row["name"]),
                            values={k: float(row[k]) for k in keys},
                        )
                        for _, row in df.iterrows()
                    ]
                    self._send_json(facade.evaluate_quality(ptype, strategy, samples))
                elif path == "/api/forecast/upload_csv":
                    csv_text = data["csv_text"]
                    target_col = data.get("target_col") or None
                    df = pd.read_csv(io.StringIO(csv_text))
                    self._send_json(facade.load_custom_forecast_df(df, target_col))
                elif path == "/api/forecast/point":
                    self._send_json(
                        facade.predict_point(
                            data["features"],
                            degree=int(data["degree"]) if data.get("degree") else None,
                        )
                    )
                elif path == "/api/forecast/interval":
                    self._send_json(
                        facade.predict_interval(
                            fixed_values=data["fixed_values"],
                            varied_feature=data["varied_feature"],
                            start_val=float(data["start_val"]),
                            end_val=float(data["end_val"]),
                            steps=int(data.get("steps", 40)),
                            degree=int(data["degree"]) if data.get("degree") else None,
                        )
                    )
                elif path == "/api/optimization/solve":
                    prob = TransportationProblem(
                        suppliers=list(data["suppliers"]),
                        consumers=list(data["consumers"]),
                        supply=[float(x) for x in data["supply"]],
                        demand=[float(x) for x in data["demand"]],
                        costs=[[float(v) for v in row] for row in data["costs"]],
                        unit_volume=data.get("unit_volume", "ед./год"),
                        unit_cost=data.get("unit_cost", "тыс. руб./ед."),
                    )
                    self._send_json(facade.solve_optimization(prob))
                else:
                    self._send_json({"error": "Маршрут не найден"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return IASRequestHandler


def run_server(facade: WirelessIASFacade, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    handler = create_handler(facade, static_dir)
    server = ThreadingHTTPServer((host, port), handler)
    return server
