"""Textile-specific criteria and like-for-like GNN and direct TOPSIS ranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CriteriaConfig, ModelConfig, TrainConfig
from .data import SupplierGraphBuilder
from .models import SupplierGNN
from .ranking import MCDMRanker
from .train import GNNTrainer


TEXTILE_CRITERIA = {
    "economic": [("service_price_usd_kg", -1)],
    "operational": [("lead_time_days", -1), ("on_time_rate", 1)],
    "quality": [("first_pass_acceptance_rate", 1)],
    "environmental": [("operational_co2_kg_kg", -1), ("water_l_kg", -1), ("effluent_cod_g_kg", -1)],
    "social": [("social_audit_score", 1), ("corrective_action_closure_rate", 1)],
    "risk": [("disruption_days_year", -1), ("financial_risk_score", -1)],
}
TEXTILE_NUMERIC = [column for features in TEXTILE_CRITERIA.values() for column, _ in features]
CARBON = "operational_co2_kg_kg"
RANK_METADATA = [CARBON, "water_l_kg", "effluent_cod_mg_l"]


def load_textile_suppliers(path: str | Path) -> pd.DataFrame:
    """Load the textile schema with unique identities and finite ranking inputs."""
    data = pd.read_csv(path)
    identity = ["supplier_id", "region", "category"]
    required = set(identity + TEXTILE_NUMERIC + RANK_METADATA)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing textile columns: {', '.join(sorted(missing))}")
    if data.empty or data[identity].isna().any().any() or data["supplier_id"].duplicated().any():
        raise ValueError("Textile data requires rows with complete, unique supplier identities.")
    numeric = list(dict.fromkeys(TEXTILE_NUMERIC + RANK_METADATA))
    data[numeric] = data[numeric].apply(pd.to_numeric)
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Textile ranking inputs must be finite.")
    return data


def build_textile_graph(data: pd.DataFrame):
    """Connect synthetic operating profiles by cosine nearest neighbors."""
    return SupplierGraphBuilder(
        knn_k=8, w_region=0, w_category=0, w_knn=1,
        criterion_features=TEXTILE_CRITERIA, numeric_columns=TEXTILE_NUMERIC,
    ).build(data)


def compare_textile_rankings(data, graph, layer, epochs, carbon_cap, environmental=0.30, social=0.15):
    """Compare GNN scores and engineered scores under identical decision settings."""
    weights = np.array([environmental, social], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1:
        raise ValueError("Environmental and social weights must be nonnegative and total at most 100%.")
    if carbon_cap is not None and (not np.isfinite(carbon_cap) or carbon_cap < 0):
        raise ValueError("Carbon cap must be finite and nonnegative.")
    if layer not in ("sage", "gat") or type(epochs) is not int or not 1 <= epochs <= 200:
        raise ValueError("Choose GraphSAGE or GAT and 1 to 200 training epochs.")

    remaining = (1 - weights.sum()) / 4
    criterion_weights = dict.fromkeys(TEXTILE_CRITERIA, remaining)
    criterion_weights.update(environmental=environmental, social=social)
    config = CriteriaConfig(
        weights=criterion_weights, subjective_blend=1.0, carbon_intensity_ceiling=carbon_cap,
    )
    ranker = MCDMRanker(
        config, criteria=TEXTILE_CRITERIA, carbon_column=CARBON, carbon_unit="kg CO2/kg",
    )
    baseline = ranker.rank(data, graph.criterion_y.numpy())

    train_config = TrainConfig(epochs=epochs, verbose_every=0)
    torch.manual_seed(train_config.seed)
    model = SupplierGNN(
        in_dim=graph.x.shape[1], n_criteria=len(TEXTILE_CRITERIA),
        cfg=ModelConfig(layer_type=layer, hidden_dim=32),
    )
    scores = GNNTrainer(model, cfg=train_config).fit_predict(graph)
    ranking = ranker.rank(data, scores).merge(
        baseline[["supplier_id", "rank", "topsis_closeness"]].rename(
            columns={"rank": "baseline_rank", "topsis_closeness": "baseline_topsis"},
        ), on="supplier_id", validate="one_to_one",
    ).merge(data[["supplier_id", *RANK_METADATA]], on="supplier_id", validate="one_to_one")

    eligible = ranking[ranking["eligible"]]
    top = eligible.head(10)
    baseline_top = eligible.nsmallest(10, "baseline_rank")
    overlap = len(set(top["supplier_id"]) & set(baseline_top["supplier_id"]))
    correlation = float(eligible["rank"].corr(eligible["baseline_rank"])) if len(eligible) >= 2 else None
    active = [name for name, weight in criterion_weights.items() if weight > 0]
    recommendations = []
    for _, row in top.head(3).iterrows():
        recommendations.append({
            "supplier_id": row["supplier_id"],
            "strength": max(active, key=lambda name: row[name]),
            "tradeoff": min(active, key=lambda name: row[name]),
            "operational_co2_kg_kg": row[CARBON],
        })
    return ranking, {
        "total": len(ranking),
        "eligible": len(eligible),
        "top": top.to_dict(orient="records"),
        "weights": ranker.final_weights,
        "baselineTop": baseline_top["supplier_id"].tolist(),
        "comparisonSize": len(top),
        "topOverlap": overlap,
        "rankCorrelation": correlation,
        "recommendations": recommendations,
    }
