"""
generate_acc_stats_table.py

Computes R², MAE, and MSE for each model architecture and dataset,
then writes the results to acc_stats_table.csv.

Mirrors the analysis in acc_stats.ipynb.
"""

import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# Prediction file paths — update these to match your local environment
# ---------------------------------------------------------------------------
PRED_FILES = {
    "PHL NAT Scores": {
        "Late Fusion":  "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_r18wc_v4/epoch123_preds.csv",
        "CoordConv":    "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_coordConv_v4/epoch92_preds.csv",
        "BiasField":    "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_biasField_v4/epoch165_preds.csv",
        "GeoConv":      "/home/hbaier/projects/simba_v1/artifacts/phl_bs64_gc_v4/epoch192_preds.csv",
    },
    "Western Africa WI": {
        "Late Fusion":  "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_r18wc_v4/epoch173_preds.csv",
        "CoordConv":    "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_coordConv_v4/epoch107_preds.csv",
        "BiasField":    "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_biasField_v4/epoch101_preds.csv",
        "GeoConv":      "/home/hbaier/projects/simba_v1/artifacts/wa_bs64_gc_v4/epoch199_preds.csv",
    },
}

OUTPUT_CSV = "/home/hbaier/projects/simba_final/final_tables/table2_acc_stats.csv"

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------
rows = []

for dataset, models in PRED_FILES.items():
    for architecture, path in models.items():
        df = pd.read_csv(path)
        r2  = r2_score(df["label"], df["pred"])
        mae = mean_absolute_error(df["label"], df["pred"])
        mse = mean_squared_error(df["label"], df["pred"])
        rows.append({
            "Dataset":      dataset,
            "Architecture": architecture,
            "R2":           round(r2,  3),
            "MAE":          round(mae, 3),
            "MSE":          round(mse, 3),
        })

# ---------------------------------------------------------------------------
# Write CSV
# ---------------------------------------------------------------------------
results = pd.DataFrame(rows, columns=["Dataset", "Architecture", "R2", "MAE", "MSE"])
results.to_csv(OUTPUT_CSV, index=False)

print(f"Saved {len(results)} rows to {OUTPUT_CSV}")
print(results.to_string(index=False))