# Phase 1 · Textile and apparel supplier selection

## Baseline and verification

Reused the existing checkout of `SalmanNMalick/GNN-Based-Sustainable-Supplier-Selection` on `feature/localhost-gnn`. The upstream snapshot `94f999e` failed at startup because `supplier_gnn` could not export `CriteriaConfig`. Several modules had been saved under the wrong filenames, and the trainer and min-max helper were missing. Existing branch commit `64e3864` contains the module repairs, a trainer following the README’s graph contrastive and criterion-regression design, and the localhost dashboard. No further model code changes were needed in Phase 1.

The repo-local `.venv` uses Python 3.12.16. The editable install (`python -m pip install -e .`) completed with PyTorch 2.15.0, NumPy 2.5.5, pandas 3.1.2 and scikit-learn 1.9.1. `pip check` and bytecode compilation passed.

| Check | Result |
| --- | --- |
| Original CLI workflow on the repaired branch | Generated 100 synthetic suppliers with seed 42. GraphSAGE trained for 200 epochs, ranked all 100 suppliers, and exported CSV. `SUP-0037` placed first at 0.810 TOPSIS closeness. |
| GAT and carbon constraint | Trained for 10 epochs at a cap of 2.5 kg CO₂e per unit. The CSV contained all 100 suppliers, with 81 eligible and 19 excluded. |
| Graph and ranking assertions | Verified the exact input headers, tensor shapes (100 × 25 features, 100 × 100 adjacency, 100 × 5 targets), normalized adjacency rows, unique supplier IDs, descending eligible scores in [0, 1], and exclusion reasons. |
| Local dashboard | `http://127.0.0.1:8000/` returned HTTP 200. Start it with `.venv/bin/python -m examples.web`. |

These were baseline smoke checks. The final synthetic implementation now has automated pipeline tests.

## Exact model input schema

`supplier_gnn/data.py` requires the following 18 case-sensitive CSV headers. `load_suppliers` checks for missing columns and duplicate IDs. The pipeline expects valid, complete numeric values even though the loader does not currently validate their ranges, units, or missingness.

| Purpose | Exact fields and expected values |
| --- | --- |
| Identity and grouping | `supplier_id` (unique string), `region` (string), `category` (string) |
| Cost | `unit_cost`, `logistics_cost` (numeric currency per unit) |
| Time | `lead_time_days` (days), `on_time_rate` (0–1) |
| Quality | `acceptance_rate` (0–1), `defect_ppm` (defects per million), `iso9001` (0/1) |
| Reliability | `fill_rate` (0–1), `financial_score` (0–100), `geo_risk` (0–1) |
| Net zero | `co2e_per_unit` (kg CO₂e per unit), `renewable_share` (0–1), `iso14001`, `sbti`, `scope3_disclosed` (0/1) |

## Reusable architecture

- `SupplierGraphBuilder` scales numeric inputs and one-hot encodes region and category. It builds a dense adjacency from shared region, shared category and cosine nearest neighbors. The current edges encode similarity. Verified buyer–supplier and mill–factory links would require an explicit relationship input.
- `SupplierGNN` exposes pure-PyTorch GraphSAGE and GAT encoders with five criterion heads. `GNNTrainer` combines feature-shuffle contrastive learning with regression against engineered criteria. The demo uses the same graph to train and score, so these results establish execution only.
- `MCDMRanker` applies carbon, renewable-share and SBTi constraints, blends entropy weights with user weights, and ranks eligible suppliers with TOPSIS. It supports reuse once the input measures and their scope are verified.

## Final direction · Synthetic knitted-fabric suppliers

The project now uses fictional knitted-fabric dyeing and finishing suppliers. The earlier integration was retired because facility disclosures lack comparable operating, wastewater and energy inputs for this experiment. The importer, workbook dependency and generated real-data files were removed. The original GraphSAGE/GAT execution fixes and generic dashboard mode were retained.

- Verified the IFC knitted-fabric resource and cotton-knit wastewater benchmarks and the EPA emission factors. Added seed-42 textile generation alongside the unchanged generic generator.
- Integrated six textile criteria into the shared graph builder and TOPSIS ranker. The dashboard offers both datasets, a hard carbon cap in kg CO₂/kg fabric, environmental and social weights, and a GNN shortlist alongside direct TOPSIS. Both rankers use identical decision weights and eligibility in textile mode.

### Final verification

Seed 42 produced 1,000 unique suppliers across 21 complete columns. Release CSV SHA-256 is `7081d846583efc0c75588420182355e54767873076b01f7945bb640f2f4706d3`.

| Synthetic indicator | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Water (L/kg) | 70.000 | 94.046 | 120.000 |
| Electricity (kWh/kg) | 1.000 | 3.523 | 6.000 |
| Useful heat (MJ/kg) | 10.000 | 24.710 | 40.000 |
| Wastewater (L/kg) | 60.630 | 86.790 | 116.885 |
| Effluent COD (mg/L) | 65.737 | 134.067 | 248.891 |
| Operational CO₂ (kg/kg) | 1.074 | 2.695 | 4.455 |

| 20-epoch model and cap | Eligible | GNN first | Direct TOPSIS first | Top-10 overlap | Rank correlation |
| --- | ---: | --- | --- | ---: | ---: |
| GraphSAGE, no cap | 1,000 | SYN-KDF-0136 | SYN-KDF-0178 | 2 | 0.363 |
| GraphSAGE, 3 kg CO₂/kg | 664 | SYN-KDF-0136 | SYN-KDF-0178 | 2 | 0.413 |
| GAT, 3 kg CO₂/kg | 664 | SYN-KDF-0546 | SYN-KDF-0178 | 0 | −0.231 |

Four automated tests pass, including reproducibility, unit formulas, both GNNs and shared carbon eligibility. The running localhost API also passed checks for both datasets, invalid weights, zero eligible suppliers, and complete CSV exports. The original 100-supplier ranking matched its previous CSV byte for byte. Browser automation timed out, so the dashboard was verified through HTTP and a JavaScript syntax check. These in-sample results show that the chosen encoder can substantially change the shortlist. They provide no validation on actual suppliers.

## Vercel deployment

The dashboard now has a static entry point and a Python function at `/api/rank`. The function keeps GraphSAGE, GAT, direct TOPSIS, both dataset modes, weight settings, carbon constraints and CSV export. It loads the checked-in 1,000-row synthetic textile CSV. Local HTTPServer remains available at `python -m examples.web`.

The production deployment is ready at https://knitted-textile-supplier-selection.vercel.app. Vercel Authentication Protection is enabled on the project, so unauthenticated public visits are blocked until the owner changes that setting. Vercel's Large Functions beta is enabled for production because the PyTorch CPU bundle exceeds the standard Python size limit. The authenticated production ranking endpoint returned all 1,000 suppliers and the expected GNN/TOPSIS results. The root page now serves `index.html` through the Python handler. Deployment status: READY.
