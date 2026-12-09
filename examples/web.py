"""Run the supplier ranking demo in a local browser."""

from __future__ import annotations

import argparse
import json
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import isfinite
from pathlib import Path

import torch

from supplier_gnn import SupplierGraphBuilder
from supplier_gnn.textile import build_textile_graph, compare_textile_rankings, load_textile_suppliers

from .demo import rank_suppliers
from .generate_data import generate


PAGE = Path(__file__).with_name("web.html")
TEXTILE_DATA = PAGE.resolve().parents[1] / "data" / "textile_suppliers.csv"


class RankingHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, datasets, **kwargs):
        self.datasets = datasets
        super().__init__(*args, **kwargs)

    def send_content(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, payload):
        self.send_content(
            status, "application/json; charset=utf-8",
            json.dumps(payload, allow_nan=False).encode(),
        )

    def do_GET(self):
        if self.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_content(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes())

    def do_POST(self):
        if self.path != "/api/rank":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size.")
            settings = json.loads(self.rfile.read(length))
            if not isinstance(settings, dict):
                raise ValueError("Ranking settings must be a JSON object.")
            mode = settings.get("mode", "generic")
            suppliers, graph = self.datasets[mode]
            model = settings["model"]
            epochs = settings["epochs"]
            carbon_cap = settings["carbonCap"]
            if model not in ("sage", "gat"):
                raise ValueError("Choose GraphSAGE or GAT.")
            if type(epochs) is not int or not 1 <= epochs <= 200:
                raise ValueError("Epochs must be a whole number between 1 and 200.")
            if carbon_cap is not None and (not isfinite(carbon_cap) or carbon_cap < 0):
                raise ValueError("Enter a nonnegative carbon cap or leave it blank.")
            if mode == "textile":
                ranking, result = compare_textile_rankings(
                    suppliers, graph, model, epochs, carbon_cap,
                    settings["environmentalWeight"], settings["socialWeight"],
                )
                self.send_json(HTTPStatus.OK, {**result, "csv": ranking.to_csv(index=False)})
                return
            weight = settings["netZeroWeight"]
            if not isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError("Net-zero weight must be between 0 and 100%.")
        except (KeyError, TypeError, ValueError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return

        ranking, ranker = rank_suppliers(suppliers, graph, model, epochs, carbon_cap, weight)
        eligible = ranking[ranking["eligible"]]
        self.send_json(HTTPStatus.OK, {
            "total": len(ranking),
            "eligible": len(eligible),
            "top": eligible.head(10).to_dict(orient="records"),
            "weights": ranker.final_weights,
            "csv": ranking.to_csv(index=False),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    suppliers = generate(100)
    textile = load_textile_suppliers(TEXTILE_DATA)
    datasets = {
        "generic": (suppliers, SupplierGraphBuilder(knn_k=8).build(suppliers)),
        "textile": (textile, build_textile_graph(textile)),
    }
    handler = partial(RankingHandler, datasets=datasets)
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Supplier ranking dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
