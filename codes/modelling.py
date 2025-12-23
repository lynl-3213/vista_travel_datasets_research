# modelling.py
"""
- Features: income_rank, totalvehs, totalbikes
- kNN: StandardScaler, GridSearch on n_neighbors
- Decision Tree: class_weight='balanced', GridSearch on criterion & max_depth
- Feature selection: SelectKBest(mutual_info_classif, k=min(3, n_features))
- Saves: confusion matrix PNG, classification report TXT, DT importances CSV, DT tree PNG
"""

from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report
)
from sklearn.feature_selection import SelectKBest, mutual_info_classif

PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# helpers
def _income_rank(series):
    """Convert income band strings into an ordinal rank using the lower bound."""
    def lb(s):
        if not isinstance(s, str): return -1
        s = s.replace(",", "")
        m = re.search(r"\$(\d+)", s)
        return int(m.group(1)) if m else -1
    cats = sorted(series.dropna().unique(), key=lb)
    return pd.Categorical(series, categories=cats, ordered=True).codes

def _encode_features(df):
    """Build X (features) and y (labels) arrays from the dataframe."""
    y_cat = df["mode_group"].astype("category")
    y, classes = y_cat.cat.codes.values, list(y_cat.cat.categories)

    X_parts, feat_names = [], []
    inc = _income_rank(df["hhinc_group"])
    X_parts.append(inc.reshape(-1, 1)); feat_names.append("income_rank")

    for col in ("totalvehs", "totalbikes"):
        if col in df.columns:
            X_parts.append(pd.to_numeric(df[col], errors="coerce").to_numpy().reshape(-1, 1))
            feat_names.append(col)

    X = np.concatenate(X_parts, axis=1).astype(float)
    # median impute
    for j in range(X.shape[1]):
        col = X[:, j]; med = np.nanmedian(col)
        col[np.isnan(col)] = med; X[:, j] = col
    return X, y, classes, feat_names

def _evaluate_and_save(y_true, y_pred, classes, fig_prefix):
    """Compute metrics, save confusion matrix PNG and classification report TXT."""
    acc  = accuracy_score(y_true, y_pred)
    f1m  = f1_score(y_true, y_pred, average="macro")
    f1w  = f1_score(y_true, y_pred, average="weighted")
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(values_format="d")
    plt.title(f"Confusion Matrix — {fig_prefix}")
    plt.tight_layout(); plt.savefig(PLOTS_DIR / f"{fig_prefix}_cm.png", dpi=200); plt.close()

    (PLOTS_DIR / f"{fig_prefix}_report.txt").write_text(
        classification_report(y_true, y_pred, target_names=classes, zero_division=0),
        encoding="utf-8"
    )
    return {"accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w,
            "precision_macro": prec, "recall_macro": rec}

# models
def run_knn(df, dataset_label):
    """Train/evaluate kNN with scaling + feature selection."""
    X, y, classes, feat_names = _encode_features(df)
    ksel = min(3, X.shape[1])  # apply FS but no grid
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    pipe = Pipeline([
        ("fs", SelectKBest(score_func=mutual_info_classif, k=ksel)),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])

    gs = GridSearchCV(
        pipe,
        param_grid={"knn__n_neighbors": [3, 5, 7, 9]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        refit=True,
    )
    gs.fit(Xtr, ytr)
    yhat = gs.best_estimator_.predict(Xte)
    metrics = {k: round(v, 3) for k, v in _evaluate_and_save(yte, yhat, classes, f"KNN_{dataset_label}").items()}
    print(f"[kNN {dataset_label}] best={gs.best_params_}  acc={metrics['accuracy']:.3f}  f1_macro={metrics['f1_macro']:.3f}")
    return {"dataset": dataset_label, "model": "kNN", "best_params": gs.best_params_, **metrics}

def run_tree(df, dataset_label):
    """Train/evaluate a Decision Tree with class balancing + feature selection."""
    X, y, classes, feat_names = _encode_features(df)
    ksel = min(3, X.shape[1])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    pipe = Pipeline([
        ("fs", SelectKBest(score_func=mutual_info_classif, k=ksel)),
        ("dt", DecisionTreeClassifier(random_state=42, class_weight="balanced"))
    ])

    gs = GridSearchCV(
        pipe,
        param_grid={"dt__criterion": ["gini", "entropy"], "dt__max_depth": [2, 4, 6, 8]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        refit=True,
    )
    gs.fit(Xtr, ytr)
    yhat = gs.best_estimator_.predict(Xte)
    metrics = {k: round(v, 3) for k, v in _evaluate_and_save(yte, yhat, classes, f"DT_{dataset_label}").items()}
    print(f"[DT  {dataset_label}] best={gs.best_params_}  acc={metrics['accuracy']:.3f}  f1_macro={metrics['f1_macro']:.3f}")

    # importances & tree
    fs_mask = gs.best_estimator_.named_steps["fs"].get_support()
    kept = [f for f, keep in zip(feat_names, fs_mask) if keep]
    dt = gs.best_estimator_.named_steps["dt"]

    if hasattr(dt, "feature_importances_"):
        (pd.DataFrame({"feature": kept, "importance": dt.feature_importances_.round(3)})
           .sort_values("importance", ascending=False)
           .to_csv(PLOTS_DIR / f"DT_feature_importances_{dataset_label}.csv", index=False))

    plt.figure(figsize=(10, 6))
    plot_tree(dt, feature_names=kept, class_names=classes, filled=True, max_depth=2, fontsize=9)
    plt.title(f"Decision Tree — {dataset_label.upper()} (shown to depth=2)")
    plt.tight_layout(); plt.savefig(PLOTS_DIR / f"DT_best_{dataset_label}.png", dpi=300); plt.close()

    return {"dataset": dataset_label, "model": "DecisionTree", "best_params": gs.best_params_, **metrics}
