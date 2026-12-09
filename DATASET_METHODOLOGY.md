# Synthetic knitted-fabric suppliers

The release contains **1,000 fictional suppliers** of cotton knitted-fabric dyeing and finishing services. The functional unit is **one kilogram of finished fabric at the mill gate**. The dataset supports a controlled comparison of rankings. The scenario provides no evidence about the performance of actual suppliers or model effectiveness in a live sourcing decision.

## Published inputs and scenario choices

| Indicator | Published reference | Simulation |
| --- | --- | --- |
| Process water | 70–120 L/kg, knitted-fabric finishing | Same bounds. |
| Purchased electricity | 1–6 kWh/kg, knitted-fabric finishing | Same bounds. |
| Thermal energy | 10–60 MJ/kg, knitted-fabric finishing | 10–40 MJ/kg useful heat by scenario choice. IFC notes that the upper end applies to mills that also have spinning and coning. The source does not establish the scenario's precise useful-heat or fuel boundary. |
| Cotton-knit wastewater | 60–135 L/kg, cotton knitted-fabric finishing | Water input × discharge fraction, giving 60.2–117.6 L/kg within the published envelope. |
| Effluent COD | 160 mg/L industry effluent guideline value | Simulated concentrations span 64–256 mg/L. The guideline is a reference rather than a sampled population statistic or a certification outcome. |

The resource and wastewater ranges come from a limited evidence base. The 2007 IFC tables compile earlier European Commission material. The model uses them as literature bounds for this scenario and adds no separate yarn-dyeing loads. The effluent reference applies according to receiving-water and monitoring conditions described by IFC. [IFC Textile Manufacturing EHS Guidelines, Tables 2–4, pp. 13–14](https://www.ifc.org/content/dam/ifc/doc/2000/2007-textiles-manufacturing-ehs-guidelines-en.pdf#page=13)

### Operational CO₂

- **On-site gas combustion** = useful heat ÷ 0.85 × (53.06 ÷ 1,055.05585262). The fixed 85% boiler efficiency is an experimental HHV assumption. The gas factor is 53.06 kg CO₂/MMBtu HHV, or approximately 0.05029118 kg CO₂/MJ. [EPA 2024 GHG Emission Factors Hub, Table 1](https://www.epa.gov/system/files/documents/2024-02/ghg-emission-factors-hub-2024.pdf) · [NIST Btu conversion](https://www.nist.gov/pml/special-publication-811/nist-guide-si-footnotes)
- **Purchased electricity generation** = electricity used × (767.209 × 0.45359237 ÷ 1,000). The eGRID2023 revision 2 U.S. national generation factor of 767.209 lb CO₂/MWh gives approximately 0.34800015 kg CO₂/kWh. It is applied to all fictional zones as a common comparison scenario. [EPA eGRID summary data, U.S. total output](https://www.epa.gov/egrid/summary-data) · [NIST pound conversion](https://pages.nist.gov/fipy/en/3.99/generated/fipy.tools.dimensions.physicalField.html)
- **Operational CO₂** = rounded gas component + rounded electricity component, in kg CO₂/kg finished fabric. The two components model Scope 1 combustion CO₂ and location-based Scope 2 generation CO₂. The boundary excludes non-CO₂ gases, process emissions, transmission losses, upstream fuel and fiber production, chemical supply, transport, and other lifecycle stages. The dashboard cap uses this same CO₂ boundary.

## Generation and reproducibility

The existing generator adds a textile mode using NumPy's seeded PCG64 generator (release seed **42**). Three independent latent variables create shared tendencies: process efficiency `E ~ Beta(2.5, 2.5)`, management `M ~ Beta(3, 2)`, and treatment `T ~ Beta(3, 2)`. Conditional normal draws are clipped to the documented limits, which can create probability mass at the bounds. Labels are sampled independently of the operating measurements. Continuous values are rounded to six decimals before dependent calculations where shown in the generator. Workforce scores, prices, lead times, disruption and finance distributions are experimental choices with no claim of industry calibration.

Each output field's definition, units, allowable range, distribution, logic, justification, and reference are listed in the [dataset dictionary](data/dataset_dictionary.csv). The dictionary separates benchmark-informed draws, experimental assumptions, and mathematical derivations. Release verification used Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, and PyTorch 2.15.0.

```bash
.venv/bin/python examples/generate_data.py --mode textile --n-suppliers 1000 --seed 42
.venv/bin/python examples/demo.py --mode textile --layer sage --epochs 20 --carbon-ceiling 3 --out data/textile_ranking.csv
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m examples.web
```

Open [the localhost dashboard](http://127.0.0.1:8000). It defaults to the textile dataset and retains the original demo as a separate mode.

## Ranking experiment

Each criterion averages min-max-scaled, benefit-oriented indicators across this cohort. Economic uses service price. Operational uses lead time and on-time rate. Quality uses first-pass acceptance. Environmental uses operational CO₂, water input and COD mass. Social uses simulated audit and closure scores. Risk uses disruption days and financial risk. Water contributes once and the wastewater effect uses COD mass. Electricity and heat contribute through carbon. These design choices limit double counting of component measures. Lower-is-better fields are flipped before scoring.

The graph has one node per fictional supplier, supplier indicators and categorical node features, self-loops, and up to eight outgoing cosine-nearest-neighbor selections per supplier before symmetrization. Connections represent simulated feature similarity. GraphSAGE uses weighted adjacency, while GAT uses its nonzero pattern for attention. Both fit six heads with the existing criterion regression and contrastive trainer. The direct baseline applies TOPSIS to the same engineered criterion inputs. Both methods use the same eligibility mask, scoring directions and user weights. The default assigns 30% to environmental, 15% to social, and divides 55% equally among the other four criteria. No entropy adjustment is used for textile mode, so the decision weights stay identical across methods.

The dashboard recommends the top three eligible GNN suppliers and shows their strongest and weakest active model scores, carbon intensity, and corresponding direct rank in the table. It reports top-list overlap and the correlation of eligible rank positions. The comparison is in-sample and the model trains on engineered criteria from the simulated features. Agreement measures ranking sensitivity to the encoder. It cannot establish ranking accuracy, causal effects, or superiority over direct TOPSIS.
