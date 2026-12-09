"""End-to-end demo: load data → build graph → train GNN → rank suppliers.

Usage:
    python examples/demo.py --data data/suppliers.csv --top-k 10 \
        --carbon-ceiling 2.5 --net-zero-weight 0.25

Author: Salman Nawaz Malik
License: MIT
"""
from __future__ import annotations

import argparse
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from supplier_gnn import (
    CriteriaConfig, GNNTrainer, MCDMRanker, ModelConfig, SupplierGNN,
    SupplierGraphBuilder, TrainConfig, load_suppliers,
)
from supplier_gnn.textile import build_textile_graph, compare_textile_rankings, load_textile_suppliers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generic", "textile"], default="generic")
    ap.add_argument("--data")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--layer", choices=["sage", "gat"], default="sage")
    ap.add_argument("--carbon-ceiling", type=float, default=None,
                    help="Hard cap in kg CO2/kg fabric (textile) or kg CO2e/unit (generic)")
    ap.add_argument("--net-zero-weight", type=float, default=0.25)
    ap.add_argument("--environmental-weight", type=float, default=0.30)
    ap.add_argument("--social-weight", type=float, default=0.15)
    ap.add_argument("--out", default=None, help="Optional CSV path for ranking")
    args = ap.parse_args()

    if args.mode == "textile":
        path = args.data or "data/textile_suppliers.csv"
        df = load_textile_suppliers(path)
        epochs = 20 if args.epochs is None else args.epochs
        graph = build_textile_graph(df)
        ranking, result = compare_textile_rankings(
            df, graph, args.layer, epochs, args.carbon_ceiling,
            args.environmental_weight, args.social_weight,
        )
        print(f"{result['eligible']} of {result['total']} synthetic textile suppliers eligible")
        print(f"Top-{result['comparisonSize']} overlap: {result['topOverlap']}")
        print(f"Rank correlation: {result['rankCorrelation']}")
        columns = ["rank", "supplier_id", "baseline_rank", "topsis_closeness", "operational_co2_kg_kg"]
        print(ranking.loc[ranking["eligible"], columns].head(args.top_k).to_string(index=False))
    else:
        path = args.data or "data/suppliers.csv"
        df = load_suppliers(path)
        print(f"Loaded {len(df)} suppliers from {path}")

        graph = SupplierGraphBuilder(knn_k=8).build(df)
        print(f"Graph: {graph.x.shape[0]} nodes, {graph.x.shape[1]} features")

        epochs = 200 if args.epochs is None else args.epochs
        ranking, ranker = rank_suppliers(df, graph, args.layer, epochs,
                                        args.carbon_ceiling, args.net_zero_weight)
        print(ranker.report(ranking, top_k=args.top_k))

    if args.out:
        ranking.to_csv(args.out, index=False)
        print(f"Full ranking written to {args.out}")


def rank_suppliers(df, graph, layer, epochs, carbon_ceiling, net_zero_weight):
    """Train the selected model and rank suppliers using the requested criteria."""
    train_config = TrainConfig(epochs=epochs)
    torch.manual_seed(train_config.seed)
    model = SupplierGNN(in_dim=graph.x.shape[1],
                        cfg=ModelConfig(layer_type=layer))
    trainer = GNNTrainer(model, cfg=train_config)
    scores = trainer.fit_predict(graph)

    # Redistribute weights so net-zero gets the requested share.
    nz = net_zero_weight
    rest = (1 - nz)
    config = CriteriaConfig(
        weights={"cost": rest * 0.33, "time": rest * 0.20,
                 "quality": rest * 0.27, "reliability": rest * 0.20,
                 "net_zero": nz},
        carbon_intensity_ceiling=carbon_ceiling,
    )
    ranker = MCDMRanker(config)
    return ranker.rank(df, scores), ranker


if __name__ == "__main__":
    main()
