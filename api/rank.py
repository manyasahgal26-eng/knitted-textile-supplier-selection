"""Vercel Python function for synthetic supplier GNN ranking."""

from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import torch

from supplier_gnn import SupplierGraphBuilder
from supplier_gnn.textile import (
    build_textile_graph,
    compare_textile_rankings,
    load_textile_suppliers,
)
from examples.demo import rank_suppliers
from examples.generate_data import generate


torch.set_num_threads(min(4, torch.get_num_threads()))
ROOT = Path(__file__).resolve().parents[1]
_GENERIC = generate(100)
_TEXTILE = load_textile_suppliers(ROOT / "data" / "textile_suppliers.csv")
_DATASETS = {
    "generic": (_GENERIC, SupplierGraphBuilder(knn_k=8).build(_GENERIC)),
    "textile": (_TEXTILE, build_textile_graph(_TEXTILE)),
}


def _response(handler, status, payload):
    body = json.dumps(payload, allow_nan=False).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        page = (ROOT / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self.path != "/api/rank":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size.")
            settings = json.loads(self.rfile.read(length))
            if not isinstance(settings, dict):
                raise ValueError("Ranking settings must be a JSON object.")
            mode = settings.get("mode", "textile")
            if mode not in _DATASETS:
                raise ValueError("Choose a supported dataset.")
            suppliers, graph = _DATASETS[mode]
            model = settings["model"]
            epochs = settings["epochs"]
            carbon_cap = settings.get("carbonCap")
            if model not in ("sage", "gat"):
                raise ValueError("Choose GraphSAGE or GAT.")
            if type(epochs) is not int or not 1 <= epochs <= 200:
                raise ValueError("Epochs must be a whole number between 1 and 200.")
            if carbon_cap is not None and (
                isinstance(carbon_cap, bool)
                or not isinstance(carbon_cap, (int, float))
                or not math.isfinite(carbon_cap)
                or carbon_cap < 0
            ):
                raise ValueError("Enter a nonnegative carbon cap or leave it blank.")

            if mode == "textile":
                ranking, result = compare_textile_rankings(
                    suppliers, graph, model, epochs, carbon_cap,
                    settings["environmentalWeight"], settings["socialWeight"],
                )
                _response(self, 200, {**result, "csv": ranking.to_csv(index=False)})
                return

            weight = settings["netZeroWeight"]
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError("Net-zero weight must be between 0 and 100%.")
            ranking, ranker = rank_suppliers(
                suppliers, graph, model, epochs, carbon_cap, weight,
            )
            eligible = ranking[ranking["eligible"]]
            _response(self, 200, {
                "total": len(ranking),
                "eligible": len(eligible),
                "top": eligible.head(10).to_dict(orient="records"),
                "weights": ranker.final_weights,
                "csv": ranking.to_csv(index=False),
            })
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            _response(self, 400, {"error": str(error)})
