"""Generate a synthetic-but-realistic supplier dataset.

Suppliers are drawn from latent archetypes (e.g. "green premium",
"low-cost high-carbon", "balanced") so criteria are realistically
correlated — cheap suppliers tend to have longer lead times and higher
carbon intensity, sustainable suppliers command a price premium, etc.

Usage:
    python examples/generate_data.py --n-suppliers 100 --out data/suppliers.csv

Author: Salman Nawaz Malik
License: MIT
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# EPA eGRID2023 rev. 2 (US CO2), EPA 2024 Hub (natural gas HHV), NIST SP 811.
GRID_CO2 = 767.209 * 0.45359237 / 1000
GAS_CO2 = 53.06 / 1055.05585262
BOILER_EFFICIENCY = 0.85

REGIONS = ["South Asia", "East Asia", "EU", "North America", "MENA"]
CATEGORIES = ["Raw Materials", "Components", "Packaging", "Logistics", "Services"]

# archetype: (cost_mu, lead_mu, quality_mu, co2_mu, renewable_mu, prob)
ARCHETYPES = {
    "green_premium":   (1.30, 0.9, 0.92, 0.8, 0.70, 0.20),
    "low_cost_carbon": (0.75, 1.3, 0.80, 2.8, 0.15, 0.30),
    "balanced":        (1.00, 1.0, 0.88, 1.6, 0.40, 0.35),
    "unreliable":      (0.90, 1.6, 0.70, 2.2, 0.20, 0.15),
}


def generate(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(ARCHETYPES)
    probs = np.array([ARCHETYPES[a][5] for a in names])
    rows = []
    for i in range(n):
        a = names[rng.choice(len(names), p=probs / probs.sum())]
        cost_mu, lead_mu, q_mu, co2_mu, ren_mu, _ = ARCHETYPES[a]
        quality = np.clip(rng.normal(q_mu, 0.05), 0.5, 0.999)
        rows.append({
            "supplier_id": f"SUP-{i+1:04d}",
            "region": rng.choice(REGIONS),
            "category": rng.choice(CATEGORIES),
            "unit_cost": round(max(rng.normal(100 * cost_mu, 12), 20), 2),
            "logistics_cost": round(max(rng.normal(12 * cost_mu, 3), 1), 2),
            "lead_time_days": round(max(rng.normal(21 * lead_mu, 5), 2), 1),
            "on_time_rate": round(np.clip(rng.normal(quality, 0.06), 0.4, 1.0), 3),
            "acceptance_rate": round(quality, 3),
            "defect_ppm": round(max(rng.normal((1 - quality) * 20000, 800), 10), 0),
            "iso9001": int(rng.random() < quality),
            "fill_rate": round(np.clip(rng.normal(quality, 0.05), 0.4, 1.0), 3),
            "financial_score": round(np.clip(rng.normal(65 + 20 * (quality - 0.8) * 5, 10), 10, 100), 1),
            "geo_risk": round(np.clip(rng.beta(2, 5), 0, 1), 3),
            "co2e_per_unit": round(max(rng.normal(co2_mu, 0.35), 0.1), 3),
            "renewable_share": round(np.clip(rng.normal(ren_mu, 0.12), 0, 1), 3),
            "iso14001": int(rng.random() < ren_mu + 0.15),
            "sbti": int(rng.random() < ren_mu),
            "scope3_disclosed": int(rng.random() < ren_mu + 0.10),
        })
    return pd.DataFrame(rows)


def generate_textile(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Simulate cotton knitted-fabric dyeing and finishing service suppliers."""
    if n < 1:
        raise ValueError("At least one textile supplier is required.")

    rng = np.random.default_rng(seed)
    process_efficiency = rng.beta(2.5, 2.5, n)
    management = rng.beta(3, 2, n)
    treatment = rng.beta(3, 2, n)

    def bounded(mean, sd, low, high):
        return np.round(np.clip(rng.normal(mean, sd, n), low, high), 6)

    # IFC Table 3 envelopes. The simulated thermal envelope uses a subset.
    water = bounded(120 - 50 * process_efficiency, 4, 70, 120)
    electricity = bounded(6 - 5 * process_efficiency, 0.4, 1, 6)
    heat = bounded(40 - 30 * process_efficiency, 2.5, 10, 40)
    # The modeled water balance is inside the cotton-knit range in IFC Table 4.
    discharge_fraction = rng.uniform(0.86, 0.98, n).round(6)
    wastewater = (water * discharge_fraction).round(6)
    cod = (160 * (1.6 - 1.2 * treatment)).round(6)  # IFC Table 2 reference
    boiler_co2 = (heat / BOILER_EFFICIENCY * GAS_CO2).round(6)
    grid_co2 = (electricity * GRID_CO2).round(6)

    return pd.DataFrame({
        "supplier_id": [f"SYN-KDF-{i + 1:04d}" for i in range(n)],
        "region": rng.choice(["Zone A", "Zone B", "Zone C", "Zone D"], n),
        "category": rng.choice(["Jet dyeing + finishing", "Overflow dyeing + finishing"], n),
        "service_price_usd_kg": bounded(0.65 + 0.55 * management + 0.30 * process_efficiency, 0.14, 0.45, 1.85),
        "lead_time_days": bounded(25 - 12 * management, 3, 5, 30),
        "on_time_rate": bounded(0.75 + 0.23 * management, 0.035, 0.60, 0.999),
        "first_pass_acceptance_rate": bounded(0.88 + 0.11 * management, 0.018, 0.82, 0.999),
        "water_l_kg": water,
        "electricity_kwh_kg": electricity,
        "thermal_mj_kg": heat,
        "discharge_fraction": discharge_fraction,
        "wastewater_l_kg": wastewater,
        "effluent_cod_mg_l": cod,
        "effluent_cod_g_kg": (wastewater * cod / 1000).round(6),
        "scope1_gas_co2_kg_kg": boiler_co2,
        "scope2_grid_co2_kg_kg": grid_co2,
        "operational_co2_kg_kg": (boiler_co2 + grid_co2).round(6),
        "social_audit_score": bounded(48 + 50 * management, 8, 0, 100),
        "corrective_action_closure_rate": bounded(0.35 + 0.62 * management, 0.09, 0, 1),
        "disruption_days_year": np.clip(rng.poisson(2 + 14 * (1 - management)), 0, 30),
        "financial_risk_score": bounded(1 - management, 0.12, 0, 1),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generic", "textile"], default="generic")
    ap.add_argument("--n-suppliers", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.mode == "textile":
        n = 1000 if args.n_suppliers is None else args.n_suppliers
        df = generate_textile(n, args.seed)
        output = args.out or "data/textile_suppliers.csv"
    else:
        n = 100 if args.n_suppliers is None else args.n_suppliers
        df = generate(n, args.seed)
        output = args.out or "data/suppliers.csv"
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Wrote {len(df)} suppliers -> {output}")
