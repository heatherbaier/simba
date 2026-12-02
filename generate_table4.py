"""
generate_table4.py

Produces table4_spearman.csv matching Table 4 in the paper:
Spearman correlation (rho) between prediction semivariance and absolute
error across perturbation distances, for the Western Africa WI dataset.

Reads from pre-built per-model SI CSVs in ./analysis/ and merges with
prediction CSVs on the 'name' column, exactly as in error_v_sens.ipynb.

Usage:
  python generate_table4.py

Adjust the path variables at the top to match your environment.
"""

import json
import numpy as np
import pandas as pd
from copy import deepcopy
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WA_COORDS_JSON   = "/data/hbaier/data_jsons/western_africa_coords.json"
ARTIFACTS_DIR    = "../simba_v1/artifacts"
ANALYSIS_DIR     = "../simba_v1/analysis"

DISTANCES = [0.25, 1.0, 2.0, 5.0, 10.0, 15.0]
VALUE_COLS = ["0.25", "1.0", "2.0", "5.0", "10.0", "15.0"]

MODELS = {
    "gc":        {"label": "GeoConv",    "epoch_csv": "wa_bs64_gc_v4/epoch199_preds.csv"},
    "coordConv": {"label": "CoordConv",  "epoch_csv": "wa_bs64_coordConv_v4/epoch107_preds.csv"},
    "biasField": {"label": "BiasField",  "epoch_csv": "wa_bs64_biasField_v4/epoch101_preds.csv"},
    "r18wc":     {"label": "LateFusion", "epoch_csv": "wa_bs64_r18wc_v4/epoch173_preds.csv"},
}

OUTPUT_T4 = "./final_tables/table4_spearman.csv"

# ---------------------------------------------------------------------------
# Load WA coordinates (used to attach 'name' to variogram rows)
# Note: the notebook sorts both the coords and SI dataframes by lat descending
# and aligns them positionally. We replicate that here.
# ---------------------------------------------------------------------------

with open(WA_COORDS_JSON, "r") as f:
    wa_coords = json.load(f)

# ---------------------------------------------------------------------------
# Helper: build long-form dataframe for one model
# ---------------------------------------------------------------------------

def build_long_df(model_key: str, model_info: dict) -> pd.DataFrame:
    si_path    = f"{ANALYSIS_DIR}/wa_{model_key}_si.csv"
    preds_path = f"{ARTIFACTS_DIR}/{model_info['epoch_csv']}"

    si = pd.read_csv(si_path)
    si = si.sort_values(by="lat", ascending=False)

    # Load test indices to filter coords to the test set
    test_idx_path = f"{ARTIFACTS_DIR}/wa_bs64_{model_key}_v4/test_indices.txt"
    with open(test_idx_path, "r") as f:
        test_indices = set(f.read().splitlines())

    coords_filtered = {k: v for k, v in wa_coords.items() if k in test_indices}
    coords_df = pd.json_normalize(coords_filtered).T.reset_index()
    coords_df.columns = ["index", "coords"]
    coords_df["lat"] = coords_df["coords"].str[1]
    coords_df["lon"] = coords_df["coords"].str[0]
    coords_df = coords_df.sort_values(by="lat", ascending=False)

    si["name"] = coords_df["index"].values
    si["DHSID"] = si["name"].str.split("/").str[-1].str.split("_").str[0]

    preds = pd.read_csv(preds_path)
    merged = pd.merge(si, preds, on="name")
    merged["abs_error"] = (merged["pred"] - merged["label"]).abs()
    merged["model"] = model_info["label"]

    flag_cols = [c for c in merged.columns if c.endswith("_flag")]

    # Melt semivariance values
    id_vars = ["lat", "lon", "name", "DHSID", "pred", "label", "abs_error", "model"]
    # Include "Unnamed: 0" only if present (artifact of index saved to CSV)
    if "Unnamed: 0" in merged.columns:
        id_vars.insert(0, "Unnamed: 0")

    df_values = merged.melt(
        id_vars=id_vars,
        value_vars=VALUE_COLS,
        var_name="distance",
        value_name="value",
    )

    df_flags = merged.melt(
        id_vars=id_vars,
        value_vars=flag_cols,
        var_name="distance",
        value_name="sig",
    )
    df_flags["distance"] = df_flags["distance"].str.replace("_flag", "")

    df_long = pd.merge(df_values, df_flags, on=id_vars + ["distance"], how="left")
    df_long["distance"] = df_long["distance"].astype(float)
    df_long = df_long.sort_values(by="distance")

    return df_long


# ---------------------------------------------------------------------------
# Build Spearman table
# ---------------------------------------------------------------------------

def spearman_stats(g):
    rho, p = spearmanr(g["value"], g["abs_error"])
    return pd.Series({"rho": rho, "p_value": p})


all_spearman = []

for model_key, model_info in MODELS.items():
    print(f"Computing Spearman correlations: {model_info['label']} ...")
    df_long = build_long_df(model_key, model_info)

    result = df_long.groupby("distance").apply(spearman_stats).reset_index()
    result["model"] = model_info["label"]
    all_spearman.append(result)

combined = pd.concat(all_spearman, ignore_index=True)

# Add significance stars
def sig_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

combined["sig"] = combined["p_value"].apply(sig_stars)
combined["rho"] = combined["rho"].round(3)
combined["p_value"] = combined["p_value"].round(4)

# Pivot to match paper layout: models as rows, distances as columns
pivot = combined.pivot(index="model", columns="distance", values="rho")

# Reorder rows to match paper
row_order = ["LateFusion", "BiasField", "CoordConv", "GeoConv"]
pivot = pivot.reindex(row_order)
pivot = pivot.reset_index()
pivot.columns.name = None

pivot.to_csv(OUTPUT_T4, index=False)

print(f"\nSaved {OUTPUT_T4}")
print(pivot.to_string(index=False))

# Also save the full long-form table with p-values and significance stars
combined_out = combined[["model", "distance", "rho", "p_value", "sig"]]
combined_out = combined_out.sort_values(["model", "distance"])
combined_out.to_csv(OUTPUT_T4.replace(".csv", "_full.csv"), index=False)
print(f"\nSaved {OUTPUT_T4.replace('.csv', '_full.csv')} (includes p-values and significance stars)")
