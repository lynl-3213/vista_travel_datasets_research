# preprocess.py
"""
- Clean & harmonise VISTA datasets
- Group modes into {public, private, active}
- Drop rows with missing income or mode
- Keep household features: totalvehs, totalbikes (numeric)
- Keep survey weights
"""

from pathlib import Path
import pandas as pd
import numpy as np

# Paths
DATA = Path(__file__).resolve().parent.parent / "A2_datasets"
FILES = {
    "households": "household_vista_2023_2024.csv",
    "trips":      "trips_vista_2023_2024.csv",
    "jtw":        "journey_to_work_vista_2023_2024.csv",
    "jte":        "journey_to_education_vista_2023_2024.csv",
}

HH_KEY, HH_INCOME = "hhid", "hhinc_group"

# Mode groups
PUBLIC  = {"train", "tram", "public bus", "school bus", "bus", "plane"}
PRIVATE = {"vehicle driver", "vehicle passenger", "taxi", "rideshare", "rideshare service", "motorcycle"}
ACTIVE  = {"walking", "bicycle", "bike", "running/jogging", "mobility scooter", "e-scooter", "escooter"}

# Helpers
def _norm(x):
    """Lowercase and strip whitespace from a string, return None if blank."""
    return x.strip().lower() if isinstance(x, str) and x.strip() else None

def group_mode(x):
    """Map a travel mode string into 'public', 'private', or 'active'."""
    x = _norm(x)
    if x in PUBLIC:  return "public"
    if x in PRIVATE: return "private"
    if x in ACTIVE:  return "active"
    return None

def _coerce_key_and_income(df):
    """Ensure HH_KEY and HH_INCOME are clean; blank income to NaN."""
    df = df.copy()
    if HH_KEY in df:
        df[HH_KEY] = df[HH_KEY].astype(str).str.strip()
    if HH_INCOME in df:
        df[HH_INCOME] = df[HH_INCOME].astype(str).str.strip().replace("", np.nan)
    return df

def _attach_household(df, hh):
    """Merge income, household numeric, weight columns."""
    df = _coerce_key_and_income(df)
    hh = _coerce_key_and_income(hh)
    keep = [HH_KEY, HH_INCOME, "totalvehs", "totalbikes", "hhpoststratweight"]
    keep = [c for c in keep if c in hh.columns]
    return df.merge(hh[keep], on=HH_KEY, how="left")

def _finalise(df, source, mode_col):
    """Produce harmonised frame for modelling."""
    before = len(df)
    df = df.copy()

    # Group modes and drop missing income or mode
    df["mode_group"] = df[mode_col].apply(group_mode)
    df = df.dropna(subset=[HH_INCOME, "mode_group"]).copy()

    # Numeric household features
    num_cols = [c for c in ["totalvehs", "totalbikes"] if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Survey weights
    wt_cols = [c for c in ["trippoststratweight", "journey_weight", "hhpoststratweight"] if c in df.columns]

    # Final columns
    df["source"] = source
    keep_cols = [HH_KEY, "mode_group", HH_INCOME, "source"] + num_cols + wt_cols
    df = df[[c for c in keep_cols if c in df.columns]]

    print(f"[{source}] kept={len(df)}  numeric={num_cols}  weights={wt_cols}  dropped={before - len(df)}")
    return df

# Loaders
def load_households():
    df = pd.read_csv(DATA / FILES["households"], low_memory=False)
    df = _coerce_key_and_income(df)
    keep = [HH_KEY, HH_INCOME, "totalvehs", "totalbikes", "hhpoststratweight"]
    keep = [c for c in keep if c in df.columns]
    return df[keep].copy()

def load_trips(hh):
    df = pd.read_csv(DATA / FILES["trips"], low_memory=False)
    merged = _attach_household(df, hh)
    return _finalise(merged, "trips", "linkmode")

def load_jtw(hh):
    df = pd.read_csv(DATA / FILES["jtw"], low_memory=False)
    merged = _attach_household(df, hh)
    return _finalise(merged, "jtw", "main_journey_mode")

def load_jte(hh):
    df = pd.read_csv(DATA / FILES["jte"], low_memory=False)
    merged = _attach_household(df, hh)
    return _finalise(merged, "jte", "main_journey_mode")

def load_all():
    hh = load_households()
    return {"trips": load_trips(hh), "jtw": load_jtw(hh), "jte": load_jte(hh)}
