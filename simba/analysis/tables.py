"""Paper tables from run folders.

Each run folder is one trained model on one dataset, as written by the CLI:

    <run>/model_epoch<N>.torch      best checkpoint (highest N)
    <run>/test_preds_epoch<N>.csv    `validate`: test-set predictions (name, key, pred, label)
    <run>/simba/local_results_bh.csv  `explain`: one row per instance x distance

Tables (numbering as in the manuscript):

    table2_accuracy        R2, MAE, MSE on the full test split (from `validate`)
    table3_global_ps       global prediction semivariance, mean over instances (Eq. 5)
    table4_pct_sig         % of instances with BH-corrected q < alpha (Eq. 10)
    table4_pct_sig_raw     the same with uncorrected p < alpha
    table5_spearman        Spearman rho between gamma and |error| per distance, with p-values
    effect_size            RMS prediction shift sqrt(mean 2*gamma) and that shift as % of MAE

Table 5 and the effect size use the unperturbed prediction `y0` and `label`
stored by `explain`, so they are computed over exactly the explained instances
and need no join with the predictions file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..utils.utils import highest_epoch


@dataclass
class Run:
    dataset: str
    model: str
    path: str

    @classmethod
    def parse(cls, spec: str) -> "Run":
        parts = spec.split("|")
        if len(parts) != 3:
            raise ValueError(f"Run spec must be 'Dataset|Model|run_dir', got {spec!r}")
        return cls(*(p.strip() for p in parts))


def _dist_label(d: float) -> str:
    return f"{d:g} km"


def load_predictions(run: Run) -> pd.DataFrame:
    """Test-set predictions written by `validate` for the run's best checkpoint."""
    epoch, ckpt = highest_epoch(run.path)
    if ckpt is None:
        raise FileNotFoundError(f"No model_epoch*.torch in {run.path}")
    p = os.path.join(run.path, f"test_preds_epoch{epoch}.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found; run `validate` for this checkpoint first.")
    return pd.read_csv(p)


def load_simba(run: Run) -> pd.DataFrame:
    p = os.path.join(run.path, "simba", "local_results_bh.csv")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found; run `explain` first.")
    return pd.read_csv(p)


def accuracy_row(preds: pd.DataFrame) -> dict:
    y, yhat = preds["label"], preds["pred"]
    return {"N": len(preds), "R2": r2_score(y, yhat), "MAE": mean_absolute_error(y, yhat),
            "MSE": mean_squared_error(y, yhat)}


def per_distance(simba: pd.DataFrame) -> pd.DataFrame:
    """Per-distance statistics for one run."""
    rows = []
    for d, g in simba.groupby("distance_km"):
        abs_err = (g["y0"] - g["label"]).abs()
        rho, p = spearmanr(g["gamma"], abs_err) if g["gamma"].nunique() > 1 else (np.nan, np.nan)
        rms_shift = float(np.sqrt(np.mean(2 * g["gamma"])))
        mae = float(abs_err.mean())
        rows.append({
            "distance_km": float(d),
            "N": len(g),
            "gamma_mean": g["gamma"].mean(),
            "pct_sig_bh": 100 * g["sig_bh"].mean(),
            "pct_sig_raw": 100 * g["sig_raw"].mean(),
            "spearman_rho": rho,
            "spearman_p": p,
            "rms_shift": rms_shift,
            "mae_explained": mae,
            "shift_pct_of_mae": 100 * rms_shift / mae if mae > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def _wide(long: pd.DataFrame, value: str) -> pd.DataFrame:
    w = long.pivot_table(index=["Dataset", "Model"], columns="distance_km", values=value, sort=False)
    w.columns = [_dist_label(c) for c in w.columns]
    n = long.groupby(["Dataset", "Model"], sort=False)["N"].first().rename("N")
    return w.join(n).reset_index()[["Dataset", "Model", "N", *w.columns]]


def build_tables(runs: list[Run]) -> dict[str, pd.DataFrame]:
    """All paper tables for the given runs, in the order the runs are listed."""
    acc_rows, long_parts, distance_sets = [], [], {}
    for run in runs:
        acc_rows.append({"Dataset": run.dataset, "Model": run.model, **accuracy_row(load_predictions(run))})
        pd_ = per_distance(load_simba(run))
        distance_sets[(run.dataset, run.model)] = tuple(pd_["distance_km"])
        long_parts.append(pd_.assign(Dataset=run.dataset, Model=run.model))

    if len(set(distance_sets.values())) > 1:
        raise ValueError(f"Runs used different SIMBA distances: {distance_sets}")

    long = pd.concat(long_parts, ignore_index=True)
    spearman = long[["Dataset", "Model", "distance_km", "N", "spearman_rho", "spearman_p"]].copy()
    return {
        "table2_accuracy": pd.DataFrame(acc_rows),
        "table3_global_ps": _wide(long, "gamma_mean"),
        "table4_pct_sig": _wide(long, "pct_sig_bh"),
        "table4_pct_sig_raw": _wide(long, "pct_sig_raw"),
        "table5_spearman": spearman,
        "effect_size": long[["Dataset", "Model", "distance_km", "N", "rms_shift", "mae_explained",
                             "shift_pct_of_mae"]].copy(),
        "all_per_distance": long[["Dataset", "Model", *[c for c in long.columns if c not in ("Dataset", "Model")]]],
    }


def write_tables(tables: dict[str, pd.DataFrame], out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, df in tables.items():
        p = os.path.join(out_dir, f"{name}.csv")
        df.to_csv(p, index=False)
        paths.append(p)
    return paths
