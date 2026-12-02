"""
generate_simba_tables.py

Produces three CSVs matching Tables 2, 3, and 4 in the paper:

  table2_global_ps.csv       — Global prediction semivariance (Obs γ) at each distance
  table3_pct_significant.csv — % of observations with statistically significant semivariance
  table4_spearman.csv        — Spearman correlation between semivariance and absolute error

Usage:
  python generate_simba_tables.py

Adjust ARTIFACTS_DIR and PREDS_FILES at the top to match your environment.
"""

import os
import re
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Root directory containing all artifact subfolders
ARTIFACTS_DIR = "../simba_v1/artifacts"

# Distances reported in Tables 2 & 3 (km); Table 4 also includes 0.25
DISTANCES_T2_T3 = [1.0, 2.0, 5.0, 10.0, 15.0]
DISTANCES_T4    = [0.25, 1.0, 2.0, 5.0, 10.0, 15.0]

# Model short-names and their display labels
MODELS = {
    "r18wc":      "Late Fusion",
    "coordConv":  "CoordConv",
    "biasField":  "BiasField",
    "gc":         "GeoConv",
}

# Dataset short-names and their display labels
DATASETS = {
    "phlt": "PHL Test Scores",
    "wa":   "DHS Wealth Index",
}

# Prediction CSV paths for each (dataset, model) — needed for Table 4
PREDS_FILES = {
    ("phlt", "r18wc"):     "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_r18wc_v4/epoch123_preds.csv",
    ("phlt", "coordConv"): "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_coordConv_v4/epoch92_preds.csv",
    ("phlt", "biasField"): "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_biasField_v4/epoch165_preds.csv",
    ("phlt", "gc"):        "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_gc_v4/epoch192_preds.csv",
    ("wa",   "r18wc"):     "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_r18wc_v4/epoch173_preds.csv",
    ("wa",   "coordConv"): "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_coordConv_v4/epoch107_preds.csv",
    ("wa",   "biasField"): "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_biasField_v4/epoch101_preds.csv",
    ("wa",   "gc"):        "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_gc_v4/epoch199_preds.csv",
}

OUTPUT_T2 = "./final_tables/table2_global_ps.csv"
OUTPUT_T3 = "./final_tables/table3_pct_significant.csv"
OUTPUT_T4 = "./final_tables/table4_spearman.csv"

# ---------------------------------------------------------------------------
# Helper: parse a single variogram summary text file
# ---------------------------------------------------------------------------

def extract_variogram_table(filepath: str) -> pd.DataFrame:
    with open(filepath, "r") as f:
        lines = [l.rstrip("\n") for l in f.readlines()]

    try:
        start = next(i for i, l in enumerate(lines) if l.strip().startswith("Dist"))
        end   = next(i for i, l in enumerate(lines[start:], start) if l.strip() == "")
    except StopIteration:
        raise ValueError(f"Could not find table in: {filepath}")

    table_lines = lines[start:end]
    header = [h.strip() for h in table_lines[0].split("|")]
    rows   = [[c.strip() for c in r.split("|")] for r in table_lines[2:]]  # skip separator

    df = pd.DataFrame(rows, columns=header)
    for col in df.columns:
        if col != "Flag":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Helper: load all per-instance variogram rows for one (ds, model) combo
# ---------------------------------------------------------------------------

def load_variogram_data(ds: str, model: str) -> pd.DataFrame:
    base_dir = os.path.join(ARTIFACTS_DIR, f"{ds}_bs64_{model}_v4", "local_variogram_summaries")
    files = os.listdir(base_dir)
    rows = []

    for fname in files:
        try:
            coords = list(map(float, re.findall(r"-?\d+\.\d+", fname)))
            lat, lon = coords[0], coords[1]

            cur_table = extract_variogram_table(os.path.join(base_dir, fname))

            obs_gamma = cur_table[["Dist (km)", "Obs γ"]].set_index("Dist (km)").T
            flags     = cur_table[["Dist (km)", "Flag"]].set_index("Dist (km)").T
            flags.columns = [f"{c}_flag" for c in flags.columns]

            row = pd.concat([obs_gamma.reset_index(drop=True),
                             flags.reset_index(drop=True)], axis=1)
            row["lat"] = lat
            row["lon"] = lon
            rows.append(row)

        except Exception as e:
            print(f"  Skipping {fname}: {e}")

    t = pd.concat(rows, ignore_index=True)
    t = t.dropna(subset=["lat", "lon"])
    t = t[t["lat"] != ""]
    t = t[t["lon"] != ""]

    # Convert flag columns to binary
    flag_cols = [c for c in t.columns if "_flag" in str(c)]
    for col in flag_cols:
        t[col] = np.where(t[col] == "SIG", 1, 0)

    return t


# ---------------------------------------------------------------------------
# Build Tables 2 & 3
# ---------------------------------------------------------------------------

t2_rows = []  # global PS
t3_rows = []  # % significant

for ds_key, ds_label in DATASETS.items():
    for model_key, model_label in MODELS.items():
        print(f"Loading variogram data: {ds_label} / {model_label} ...")
        t = load_variogram_data(ds_key, model_key)

        # Table 2: mean Obs γ at each distance (excluding 0.25)
        t2_row = {"Dataset": ds_label, "Model": model_label}
        for dist in DISTANCES_T2_T3:
            if dist in t.columns:
                t2_row[f"{dist} km"] = t[dist].mean()
            else:
                t2_row[f"{dist} km"] = np.nan
        t2_rows.append(t2_row)

        # Table 3: % significant at each distance (excluding 0.25)
        t3_row = {"Dataset": ds_label, "Model": model_label}
        for dist in DISTANCES_T2_T3:
            flag_col = f"{dist}_flag"
            if flag_col in t.columns:
                t3_row[f"{dist} km"] = t[flag_col].mean() * 100
            else:
                t3_row[f"{dist} km"] = np.nan
        t3_rows.append(t3_row)

table2 = pd.DataFrame(t2_rows)
table3 = pd.DataFrame(t3_rows)

table2.to_csv(OUTPUT_T2, index=False)
table3.to_csv(OUTPUT_T3, index=False)
print(f"\nSaved {OUTPUT_T2}")
print(table2.to_string(index=False))
print(f"\nSaved {OUTPUT_T3}")
print(table3.to_string(index=False))
