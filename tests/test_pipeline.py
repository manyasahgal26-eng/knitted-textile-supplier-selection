"""Smoke tests for the original and knitted-textile selection pipelines."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from examples.demo import rank_suppliers
from examples.generate_data import BOILER_EFFICIENCY, GAS_CO2, GRID_CO2, generate, generate_textile
from supplier_gnn import SupplierGraphBuilder
from supplier_gnn.textile import build_textile_graph, compare_textile_rankings, load_textile_suppliers


class PipelineTests(unittest.TestCase):
    def test_original_demo(self):
        suppliers = generate(30)
        graph = SupplierGraphBuilder().build(suppliers)
        ranking, _ = rank_suppliers(suppliers, graph, "sage", 2, None, 0.25)
        self.assertEqual(graph.criterion_y.shape, (30, 5))
        self.assertEqual(len(ranking), 30)
        self.assertTrue(ranking["eligible"].all())

    def test_textile_dataset_and_dictionary(self):
        generated = generate_textile()
        self.assertEqual(len(generated), 1000)
        self.assertTrue(generated["supplier_id"].is_unique)
        self.assertTrue(generated["supplier_id"].str.startswith("SYN-KDF-").all())
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            copy = Path(directory) / "textile.csv"
            generated.to_csv(copy, index=False)
            self.assertEqual(copy.read_bytes(), (root / "data/textile_suppliers.csv").read_bytes())
        dictionary = pd.read_csv(root / "data/dataset_dictionary.csv")
        self.assertEqual(dictionary["column"].tolist(), generated.columns.tolist())

        for field, low, high in (
            ("water_l_kg", 70, 120),
            ("electricity_kwh_kg", 1, 6),
            ("thermal_mj_kg", 10, 40),
            ("wastewater_l_kg", 60, 135),
        ):
            self.assertTrue(generated[field].between(low, high).all())
        self.assertTrue((generated["wastewater_l_kg"] <= generated["water_l_kg"]).all())
        np.testing.assert_allclose(
            generated["wastewater_l_kg"], generated["water_l_kg"] * generated["discharge_fraction"],
            rtol=0, atol=5.1e-7,
        )
        np.testing.assert_allclose(
            generated["effluent_cod_g_kg"],
            generated["wastewater_l_kg"] * generated["effluent_cod_mg_l"] / 1000,
            rtol=0, atol=5.1e-7,
        )
        np.testing.assert_allclose(
            generated["operational_co2_kg_kg"],
            generated["electricity_kwh_kg"] * GRID_CO2
            + generated["thermal_mj_kg"] / BOILER_EFFICIENCY * GAS_CO2,
            rtol=0, atol=1.01e-6,
        )

    def test_textile_ranking_and_shared_constraints(self):
        data = generate_textile(60)
        graph = build_textile_graph(data)
        self.assertEqual(graph.criterion_y.shape, (60, 6))
        torch.testing.assert_close(graph.adj.sum(1), torch.ones(60))
        expected = data["operational_co2_kg_kg"].le(3).sum()
        for model in ("sage", "gat"):
            with self.subTest(model=model):
                ranking, result = compare_textile_rankings(data, graph, model, 2, 3, 0.40, 0.20)
                self.assertEqual(result["eligible"], expected)
                self.assertEqual(ranking["baseline_rank"].notna().sum(), expected)
                self.assertAlmostEqual(result["weights"]["environmental"], 0.40)
                self.assertAlmostEqual(result["weights"]["social"], 0.20)
                self.assertTrue(ranking.loc[~ranking["eligible"], "baseline_topsis"].isna().all())
                self.assertEqual(len(result["recommendations"]), 3)
        _, empty = compare_textile_rankings(data, graph, "sage", 1, 0)
        self.assertEqual(empty["eligible"], 0)
        self.assertEqual(empty["recommendations"], [])
        self.assertIsNone(empty["rankCorrelation"])

    def test_invalid_textile_input_and_weights(self):
        data = generate_textile(5)
        graph = build_textile_graph(data)
        with self.assertRaisesRegex(ValueError, "at most 100%"):
            compare_textile_rankings(data, graph, "sage", 1, None, 0.90, 0.20)
        with TemporaryDirectory() as directory:
            file = Path(directory) / "bad.csv"
            bad = data.drop(columns="water_l_kg")
            bad.to_csv(file, index=False)
            with self.assertRaisesRegex(ValueError, "water_l_kg"):
                load_textile_suppliers(file)


if __name__ == "__main__":
    unittest.main()
