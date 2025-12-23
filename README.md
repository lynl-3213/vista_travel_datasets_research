# COMP20008 A2 — VISTA Travel Mode Choice
**Research question:** *How does household income influence travel mode choice across different journey types (trips, journey-to-work, journey-to-education)?*

---

## Data & required columns
Place the provided VISTA CSVs under `A2_datasets/` with the exact filenames shown above. The pipeline expects:
- **Households:** `hhid`, **income band** (default: `hhinc_group`), `totalvehs`, `totalbikes`, and `hhpoststratweight`.
- **Trips:** `hhid`, **mode** (`linkmode`; `main_journey_mode`), and weights `trippoststratweight`.
- **Journey to Work / Education:** `hhid`, **main mode** (`main_journey_mode`) and weight column `journey_weight`.

---

## Setup
- **Python:** 3.10+ recommended
- **Install deps:**
  ```bash
  pip install -U pip
  pip install pandas numpy matplotlib scikit-learn
  ```
---

## How to run
From the repository root:
```bash
python -m codes.main
```
This will:
1) Load & preprocess the 4 datasets (`household_vista_2023_2024.csv`, `journey_to_education_vista_2023_2024.csv`, `journey_to_work_vista_2023_2024.csv`, `trips_vista_2023_2024.csv`).  
2) Compute weighted **NMI** (income - mode) per dataset and weighted mode-share across datasets.  
3) Train **kNN** and **Decision Tree** with cross‑validated hyperparameters.  
4) Save outputs to `plots/`.

**Outputs**
- `plots/Correlation_weighted.png` – weighted NMI bar chart  
- `plots/ModeShare_weighted.png` – weighted stacked mode-share 
- `plots/KNN_{dataset}_cm.png`, `plots/DT_{dataset}_cm.png` – confusion matrices  
- `plots/DT_best_{dataset}.png` – tree visualisation
- `plots/DT_feature_importances_{dataset}.csv` – DT importances
- `plots/results_summary.csv` – consolidated metrics (accuracy, F1 macro/weighted, precision/recall macro)

---

## Methods
### Preprocessing (`codes/preprocess.py`)
- Clean `hhid` and income band, merge household features into trips/journey tables.
- Map raw modes to {public, private, active}.
- Drop rows with missing income or mode.
- Keep numeric household features: `totalvehs`, `totalbikes`.
- **Survey weights** are preserved as columns:  
  `trippoststratweight`, `journey_weight`, `hhpoststratweight`.

### Weighted analysis (`codes/analysis.py`)
- **Weighted NMI** (income - mode) computed via a weighted contingency table.
- **Weighted mode share** per dataset with annotated proportions and weighted counts.

### Modelling (`codes/modelling.py`)
- Features: income (ordinal rank from `hhinc_group`), `totalvehs`, `totalbikes`.  
- **kNN**: scaling via `StandardScaler`, CV over `n_neighbors`.  
- **Decision Tree**: `class_weight="balanced"`, CV over criterion & depth.  
- **Feature selection**:`SelectKBest(mutual_info_classif)`; grid allows keeping all or top‑k features.
---
## Reproducibility 
- All artefacts saved to `plots/`. Re-runable on identical inputs.  
- For interpretability, cap tree plot depth to 2 for readability.
---
## Notes
- Weights are used for **EDA** (NMI, shares), not directly inside model fitting.
- Income rank is parsed from the **lower bound** of the income band string (e.g., `$1,750–...` → 1750 order).
---
## Acknowledgements
- Data: Victorian Integrated Survey of Travel and Activity (VISTA) 2023–24.  
- GenAI is used only for code assistance.
