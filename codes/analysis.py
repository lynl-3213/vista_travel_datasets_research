# analysis.py
"""
- Weighted NMI (income vs mode)
- Weighted mode-share across dataset types
Uses survey weights to approximate population-level results.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# setup
PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# helpers
def _detect_weight_col(df):
    """Return the correct weight column name."""
    for c in ("trippoststratweight", "journey_weight", "hhpoststratweight"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            return c
    return None

def _weighted_crosstab(x, y, w):
    """Weighted contingency table (income vs mode)."""
    if w is None:
        return pd.crosstab(x, y)
    t = pd.DataFrame({"x": x, "y": y, "w": w.fillna(0)})
    return t.pivot_table(index="x", columns="y", values="w", aggfunc="sum", fill_value=0)

def _weighted_mi_from_table(tab):
    """Compute weighted mutual information normalized by mean entropy."""
    N = tab.values.sum()
    if N <= 0:
        return 0.0
    Pxy = tab / N
    Px = Pxy.sum(axis=1).values.reshape(-1, 1)
    Py = Pxy.sum(axis=0).values.reshape(1, -1)

    with np.errstate(divide="ignore", invalid="ignore"):
        frac = Pxy.values / (Px @ Py)
        logfrac = np.where(frac > 0, np.log(frac), 0.0)
        mi = float(np.nansum(Pxy.values * logfrac))

    Hx = float(-np.nansum(Px * np.where(Px > 0, np.log(Px), 0.0)))
    Hy = float(-np.nansum(Py * np.where(Py > 0, np.log(Py), 0.0)))
    if Hx == 0 or Hy == 0:
        return 0.0
    return mi / float((Hx + Hy) / 2.0)

# weighted NMI
def compute_weighted_nmi(df, income_col="hhinc_group", mode_col="mode_group"):
    """Weighted NMI via weighted contingency table."""
    wcol = _detect_weight_col(df)
    tab = _weighted_crosstab(df[income_col], df[mode_col], df[wcol] if wcol else None)
    return _weighted_mi_from_table(tab)

def nmi_by_dataset_weighted(datasets):
    """Compute weighted NMI for each dataset."""
    results = {name: compute_weighted_nmi(df) for name, df in datasets.items()}
    df = pd.DataFrame(list(results.items()), columns=["dataset", "nmi"])
    print("\n=== Weighted NMI Results ===")
    df["nmi"] = df["nmi"].round(3)
    print(df.to_string(index=False))
    return df

def plot_nmi_weighted(nmi_df, save_path=PLOT_DIR / "Correlation_weighted.png"):
    """Plot weighted NMI results."""
    plt.figure(figsize=(6, 4))
    plt.bar(nmi_df["dataset"], nmi_df["nmi"], color="steelblue")
    plt.ylabel("Weighted NMI (0–1)")
    plt.title("Weighted Correlation between Household Income and Travel Mode")
    for i, val in enumerate(nmi_df["nmi"]):
        plt.text(i, val + 0.01, f"{val:.3f}", ha="center")
    plt.ylim(0, max(0.05, nmi_df["nmi"].max() + 0.05))
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# weighted mode share
def stacked_mode_share_weighted(datasets, save_path=PLOT_DIR / "ModeShare_weighted.png"):
    """Weighted stacked mode share plot with annotated percentages and weighted counts."""
    frames = [df.copy() for _, df in datasets.items()]
    combined = pd.concat(frames, ignore_index=True)

    order_sources = [s for s in ("jte", "jtw", "trips") if s in combined["source"].unique()]
    order_classes = ["public", "private", "active"]

    # Weighted counts
    all_counts = []
    for src, df in datasets.items():
        wcol = _detect_weight_col(df)
        if wcol:
            tab = df.groupby("mode_group")[wcol].sum()
        else:
            tab = df["mode_group"].value_counts()
        tab.name = src
        all_counts.append(tab)
    counts = pd.concat(all_counts, axis=1).T.fillna(0)
    counts = counts.reindex(order_sources).reindex(columns=order_classes, fill_value=0)
    totals = counts.sum(axis=1)
    props  = counts.div(totals.replace(0, np.nan), axis=0).fillna(0)

    x = np.arange(len(order_sources))
    width = 0.65
    bottom = np.zeros(len(order_sources))

    plt.figure(figsize=(8, 5))
    for cls in order_classes:
        plt.bar(x, props[cls].values, width, bottom=bottom, label=cls)
        for i, (p, b) in enumerate(zip(props[cls].values, bottom)):
            if p > 0:
                y = b + p / 2
                n = counts[cls].iloc[i]
                plt.text(x[i], y, f"{p*100:.1f}%\n(n={n:.0f})", ha="center", va="center", fontsize=9)
        bottom += props[cls].values

    for i, n_tot in enumerate(totals.values):
        plt.text(x[i], 1.02, f"N={n_tot:.0f}", ha="center", va="bottom", fontsize=9)

    plt.title("Weighted Mode Choice Distribution across Dataset Types")
    plt.ylabel("Proportion")
    plt.xticks(x, order_sources)
    plt.ylim(0, 1.12)
    plt.legend(title="Mode Group")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# CLI
if __name__ == "__main__":
    from codes import preprocess
    data = preprocess.load_all()

    nmi_w = nmi_by_dataset_weighted(data)
    plot_nmi_weighted(nmi_w)
    stacked_mode_share_weighted(data)
