# main.py
# Orchestrates: preprocessing -> (weighted) analysis -> modelling

from pathlib import Path
import pandas as pd

from codes import preprocess
from codes.analysis import (
    nmi_by_dataset_weighted,
    plot_nmi_weighted,
    stacked_mode_share_weighted,
)
from codes import modelling

PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    # Load & preprocess all datasets
    data = preprocess.load_all()

    # Weighted analysis (NMI + mode share)
    nmi_w = nmi_by_dataset_weighted(data)
    plot_nmi_weighted(nmi_w)
    stacked_mode_share_weighted(data)

    # Modelling (kNN + Decision Tree), using multi-feature X
    rows = []
    for name, df in data.items():
        rows.append(modelling.run_knn(df, name))
        rows.append(modelling.run_tree(df, name))

    # Save metrics summary
    out_csv = PLOTS_DIR / "results_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

if __name__ == "__main__":
    main()
