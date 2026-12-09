"""Run the supplier ranking demo in a local browser."""

from __future__ import annotations

import argparse
import json
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import isfinite
from pathlib import Path

from supplier_gnn import SupplierGraphBuilder

from .demo import rank_suppliers
from .generate_data import generate


PAGE = Path(__file__).with_name("web.html")


class RankingHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, suppliers, graph, **kwargs):
        self.suppliers = suppliers
        self.graph = graph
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
            model = settings["model"]
            epochs = settings["epochs"]
            carbon_cap = settings["carbonCap"]
            weight = settings["netZeroWeight"]
            if model not in ("sage", "gat"):
                raise ValueError("Choose GraphSAGE or GAT.")
            if type(epochs) is not int or not 1 <= epochs <= 200:
                raise ValueError("Epochs must be a whole number between 1 and 200.")
            if carbon_cap is not None and (not isfinite(carbon_cap) or carbon_cap < 0):
                raise ValueError("Enter a nonnegative carbon cap or leave it blank.")
            if not isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError("Net-zero weight must be between 0 and 100%.")
        except (KeyError, TypeError, ValueError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return

        ranking, ranker = rank_suppliers(
            self.suppliers, self.graph, model, epochs, carbon_cap, weight
        )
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

    suppliers = generate(100)
    graph = SupplierGraphBuilder(knn_k=8).build(suppliers)
    handler = partial(RankingHandler, suppliers=suppliers, graph=graph)
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Supplier ranking dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
