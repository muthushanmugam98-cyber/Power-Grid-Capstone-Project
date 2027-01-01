# PowerGrid Utilities Corporation — Predictive Grid Failure Analytics

Muthu Shanmugam L (Group 19)

---

**1. Business Problem**

PowerGrid Utilities Corporation operates an extensive electricity transmission and distribution network (transformers, switchgear, circuit breakers, substations, and transmission lines) across five regions. Rising urbanization, peak load growth, and severe weather have caused increasing unplanned outages, revenue losses, and regulatory penalties.

Currently, maintenance operations are **reactive** —crews intervene only after failures disrupt customers—even though warning signals already exist across SCADA health telemetry, maintenance logs, and weather risk systems.

**Goal:** Build an interpretable, reproducible predictive maintenance pipeline that:
1. Identifies the true operational drivers of grid failure.
2. Predicts asset failure probability on unseen operational data.
3. Prioritizes maintenance work orders by **Expected Financial Risk** so limited crews fix the highest-impact assets first.

---

**2. Dataset Overview**

- **Source File:** `data/PowerGrid_Utility_Intelligence.csv` (included directly in this repository)
- **Raw Dimensions:** 50,500 rows × 32 columns (asset metadata, electrical load, equipment health, maintenance history, weather metrics, outage history, financial impact, and legacy IDs)
- **Target Variable:** `grid_failure_flag` (`0` = Healthy, `1` = Failure)
- **Key Data Quality Fixes Applied:**
  - Dropped **500 exact duplicate rows** → **50,000 unique assets** (57.0% Healthy / 43.0% Failure — balanced target, no SMOTE needed).
  - Standardized inconsistent `asset_type` casing (`TRANSFORMER` / `transformer` → `Transformer`, yielding 5 clean asset categories).
  - Imputed ~10% missing values in `oil_quality_score` (5,048) and `inspection_score` (5,109) with column medians.
  - Capped 100 extreme outliers in `estimated_revenue_loss` (up to $50M) at the 99th percentile ($991,787) for fair risk ranking.
  - Dropped 5 legacy administrative ID columns (`asset_id`, `legacy_asset_code`, `grid_cluster_id`, `monitoring_batch_id`, `administrative_reference`) and excluded post-event financial columns from model features (`X`) to avoid leakage.

---

**3. Methodology**

![Workflow Diagram](outputs/figures/workflow_diagram.png)

1. **Statistical Feature Selection (Welch's t-Test):** Comparing Healthy vs. Failed assets isolated **9 statistically significant operational drivers** ($p < 0.001, |r| \ge 0.05$). Asset age, region, asset type, and manufacturer showed flat ~43% failure rates and were excluded.
2. **Threshold Analysis:** Quartile plots revealed sharp non-linear risk jumps (e.g., Health Score < 50, Storm Risk > 75, Maintenance Overdue > 90 days, Voltage Fluctuation > 7.5%).
3. **Model Benchmarking (80/20 Stratified Split — 40,000 Train / 10,000 Test):**
   - **Logistic Regression** (scaled linear baseline)
   - **Decision Tree** (`max_depth=6`)
   - **Gradient Boosting** (`n_estimators=100, max_depth=4, learning_rate=0.1`)
4. **Business Risk Prioritization:** Assets are ranked by:
   > **Expected Financial Risk** = `P(Failure) × (Capped Revenue Loss + Regulatory Penalty Cost)`

---

**4. Key Results**

Model Performance (20% Holdout Test Set — 10,000 Assets)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 75.30% | 72.64% | 68.29% | 70.40% | 0.8291 |
| Decision Tree (`max_depth=6`) | 80.89% | 79.33% | 75.15% | 77.18% | 0.8807 |
| **Gradient Boosting (Selected)** | **83.58%** | **81.91%** | **79.35%** | **80.61%** | **0.9194** |

- **Cross-Validation Stability:** 3-Fold Stratified CV ROC-AUC = **0.9200 (± 0.0007)** (zero overfitting).
- **Top Drivers (Feature Importance):** `equipment_health_score` (23.3%) and `storm_risk_index` (20.4%) account for 43.7% of total model importance.

![Model Evaluation](outputs/figures/fig3_model_evaluation.png)


Business Risk Tiers (10,000 Holdout Assets)

| Risk Tier | Assets | Actual Failure Rate | Expected Financial Risk | Share of Total Risk | Recommended Action |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **High Risk (>= 70%)** | 3,082 (30.8%) | **90.4%** | **$2,050.14M** | **63.1%** | Immediate dispatch & inspection |
| **Medium Risk (40–70%)** | 1,827 (18.3%) | 53.1% | $715.52M | 22.0% | Schedule maintenance (<= 30 days) |
| **Low Risk (< 40%)** | 5,091 (50.9%) | 10.7% | $485.44M | 14.9% | Routine monitoring only |

![Business Risk Tiers](outputs/figures/fig4_business_risk_tiers.png)


Top Business Recommendations
1. **Enforce a 90-Day Maintenance Cap:** Trigger automated work-order escalations at Day 60 before failure rates jump from 32% to 54%.
2. **Automated SCADA Condition Alerts:** Flag assets whenever `equipment_health_score < 50`, `oil_quality_score < 40`, `inspection_score < 50`, or `voltage_fluctuation_pct > 7.5%`.
3. **Pre-Storm Crew Staging:** Pre-position repair crews around High-Risk assets whenever `storm_risk_index > 75`.
4. **Expected-Risk Budgeting:** Allocate maintenance capex top-down using `outputs/top50_high_risk_assets.csv` rather than age- or region-based schedules.

---

**5. Repository Structure**

```text
powergrid-predictive-maintenance/
├── README.md                                  # Project overview & execution guide
├── requirements.txt                           # Python package dependencies
├── .gitignore                                 # Excludes Python/Jupyter & OS cache files
├── data/
│   ├── PowerGrid_Utility_Intelligence.csv     # Domain 7 raw dataset (50,500 rows × 32 cols)
│   └── README.md                              # Dataset summary
├── notebooks/
│   └── PowerGrid_Failure_Analysis.ipynb       # Complete executed Jupyter notebook
├── src/
│   └── powergrid_pipeline.py                  # Standalone reproducible CLI pipeline
├── docs/
│   ├── PowerGrid_Pre_Submission_Document.pdf  # 3-Page Pre-Submission Plan
│   ├── PowerGrid_Final_Technical_Report.pdf   # Complete Final Technical Report
│   └── PowerGrid_Final_Presentation.pptx      # 10-Slide Executive Deck with Speaker Notes
└── outputs/
    ├── top50_high_risk_assets.csv             # Top 50 priority assets for immediate dispatch
    └── figures/                               # All EDA, workflow, model & business charts
```

---

## 6. Instructions for Execution

1. **Clone this repository:**
   ```bash
   git clone <your-github-repo-url>
   cd powergrid-predictive-maintenance
   ```

2. **Install required Python libraries:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the standalone Python pipeline (dataset is already included in `data/`):**
   ```bash
   python src/powergrid_pipeline.py --data data/PowerGrid_Utility_Intelligence.csv
   ```
   This cleans the dataset, runs Welch's t-test feature selection, trains and evaluates all three models, and exports `outputs/top50_high_risk_assets.csv`.

4. **Or explore interactively in Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/PowerGrid_Failure_Analysis.ipynb
   ```

---
