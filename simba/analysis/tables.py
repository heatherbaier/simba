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
    effect_size            RMS prediction shift sqrt(mean 2*gamma) and that shift as % of RMSE
    displacement_uncertainty
                           prediction uncertainty from a coordinate-displacement scheme
                           (e.g. DHS's): RMS shift sqrt(E[2*gamma(h)]) over the scheme's
                           distance distribution, and as % of RMSE
    roughness              variogram exponent alpha in gamma ~ h^alpha, with a bootstrap CI
                           over instances (alpha = 2: smooth; alpha < 2: rough at fine scale)
    roughness_pairs        paired bootstrap of alpha differences between models on the
                           same dataset (same instances)
    morans_i               spatial autocorrelation of log local semivariance across instances
                           (Moran's I, k-nearest-neighbour weights, permutation p-value)
    error_adjusted_rmse    RMSE if coordinates were off by h (or by a displacement scheme):
                           sqrt(RMSE^2 + E[delta^2]), E[delta^2] = mean 2*gamma, and its % increase
    share_moved            % of instances whose shift sqrt(2*gamma_x) exceeds tau * RMSE

Table 5, the effect size and the displacement table use the unperturbed prediction `y0` and `label`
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


def explained_rmse(simba: pd.DataFrame) -> float:
    """RMSE of the unperturbed predictions over the explained instances (one per image).

    Shifts are reported as % of this: numerator (RMS shift) and denominator are both
    root-mean-square, in the outcome's units."""
    err = simba.groupby("image_name").first()
    return float(np.sqrt(np.mean((err["y0"] - err["label"]) ** 2)))


def _pct(x: float, rmse: float) -> float:
    return 100 * x / rmse if rmse > 0 else np.nan


def per_distance(simba: pd.DataFrame) -> pd.DataFrame:
    """Per-distance statistics for one run."""
    rows = []
    for d, g in simba.groupby("distance_km"):
        abs_err = (g["y0"] - g["label"]).abs()
        rho, p = spearmanr(g["gamma"], abs_err) if g["gamma"].nunique() > 1 else (np.nan, np.nan)
        rms_shift = float(np.sqrt(np.mean(2 * g["gamma"])))
        rmse = float(np.sqrt(np.mean((g["y0"] - g["label"]) ** 2)))
        rows.append({
            "distance_km": float(d),
            "N": len(g),
            "gamma_mean": g["gamma"].mean(),
            "pct_sig_bh": 100 * g["sig_bh"].mean(),
            "pct_sig_raw": 100 * g["sig_raw"].mean(),
            "spearman_rho": rho,
            "spearman_p": p,
            "rms_shift": rms_shift,
            "rmse_explained": rmse,
            "shift_pct_of_rmse": _pct(rms_shift, rmse),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Propagating a displacement distribution through the local variograms
# ---------------------------------------------------------------------------

@dataclass
class Displacement:
    """A coordinate-error scheme: a random direction and a distance h ~ Uniform(0, max_km),
    optionally a mixture of several maxima with weights.

    Spec: ``"label|max_km"`` or ``"label|max1:w1,max2:w2"``, e.g. the DHS rural scheme
    ``"DHS rural|5:0.99,10:0.01"`` (Burgert et al. 2013: 0-5 km, 1 in 100 up to 10 km).
    """
    label: str
    components: list[tuple[float, float]]   # (max_km, weight), weights sum to 1

    @classmethod
    def parse(cls, spec: str) -> "Displacement":
        try:
            label, comp = (x.strip() for x in spec.split("|"))
            parts = [c.split(":") for c in comp.split(",")]
            comps = [(float(c[0]), float(c[1]) if len(c) > 1 else 1.0) for c in parts]
        except ValueError:
            raise ValueError(f"Displacement spec must be 'label|max_km' or 'label|max:w,max:w', got {spec!r}") from None
        total = sum(w for _, w in comps)
        if any(m <= 0 for m, _ in comps) or abs(total - 1) > 1e-6:
            raise ValueError(f"{spec!r}: maxima must be > 0 and weights must sum to 1")
        return cls(label, comps)

    @property
    def max_km(self) -> float:
        return max(m for m, _ in self.components)


# DHS cluster displacement (Burgert et al. 2013): urban 0-2 km; rural 0-5 km, 1% of rural 0-10 km.
DEFAULT_DISPLACEMENTS = ["DHS urban (0-2 km)|2", "DHS rural (0-5 km, 1% to 10 km)|5:0.99,10:0.01"]


def interpolate_gamma(dists: np.ndarray, gammas: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Local variograms at distances ``h``, from values at ``dists``.

    ``gammas`` is [n_instances, n_dists]. Between measured distances the curve is a power law
    (straight line in log-log), the natural shape for a variogram; where an endpoint is 0 it is
    linear. Below the first distance the first segment's power law is extended to gamma(0) = 0.
    """
    dists, gammas, h = np.asarray(dists, float), np.asarray(gammas, float), np.asarray(h, float)
    if np.any(h > dists[-1] + 1e-9):
        raise ValueError(f"Cannot extrapolate beyond the largest SIMBA distance ({dists[-1]} km)")
    out = np.zeros((gammas.shape[0], len(h)))
    seg = np.clip(np.searchsorted(dists, h, side="right") - 1, 0, len(dists) - 2)  # segment per h
    for k in np.unique(seg):
        cols = np.where(seg == k)[0]
        d0, d1 = dists[k], dists[k + 1]
        g0, g1 = gammas[:, k:k + 1], gammas[:, k + 1:k + 2]
        hh = h[cols][None, :]
        pos = (g0 > 0) & (g1 > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(pos, np.log(g1 / g0) / np.log(d1 / d0), 0.0)
            power = g0 * (hh / d0) ** a
        linear = g0 + (g1 - g0) * (hh - d0) / (d1 - d0)
        if k == 0:  # below the first distance: power law down to 0, or linear to 0
            below = hh < d0
            linear = np.where(below, g0 * hh / d0, linear)
        out[:, cols] = np.where(pos, power, np.maximum(linear, 0.0))
    return out


def expected_sq_shift(dists, gammas, scheme: Displacement, n_grid: int = 4000) -> np.ndarray:
    """Per instance, E[(f(c') - f(c))^2] = E[2 gamma(h)] with h drawn from ``scheme``."""
    total = np.zeros(np.asarray(gammas).shape[0])
    for max_km, w in scheme.components:
        h = (np.arange(n_grid) + 0.5) * max_km / n_grid          # midpoint rule on Uniform(0, max)
        total += w * np.mean(2 * interpolate_gamma(dists, gammas, h), axis=1)
    return total


def _gamma_matrix(simba: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """(distances, instances x distances gamma table indexed by image_name)."""
    g = simba.pivot_table(index="image_name", columns="distance_km", values="gamma").sort_index(axis=1)
    if g.isna().any().any():
        raise ValueError("Some instances are missing distances in local_results_bh.csv")
    return g.columns.to_numpy(float), g


def displacement_rows(simba: pd.DataFrame, schemes: list[Displacement]) -> list[dict]:
    dists, g = _gamma_matrix(simba)
    rmse = explained_rmse(simba)
    rows = []
    for sc in schemes:
        if sc.max_km > dists[-1] + 1e-9:
            rows.append({"scheme": sc.label, "N": len(g), "rmse_explained": rmse,
                         "note": f"needs SIMBA distances up to {sc.max_km:g} km (largest run: {dists[-1]:g} km)"})
            continue
        e = expected_sq_shift(dists, g.to_numpy(), sc)
        per_inst = np.sqrt(e)
        rms = float(np.sqrt(e.mean()))
        rows.append({"scheme": sc.label, "N": len(e), "rms_shift": rms, "rmse_explained": rmse,
                     "shift_pct_of_rmse": _pct(rms, rmse),
                     "median_instance_shift": float(np.median(per_inst)),
                     "p90_instance_shift": float(np.quantile(per_inst, 0.9)), "note": ""})
    return rows


# ---------------------------------------------------------------------------
# Variogram roughness exponent
# ---------------------------------------------------------------------------

def _alpha(log_h: np.ndarray, mean_gamma: np.ndarray) -> np.ndarray:
    """OLS slope of log(mean gamma) on log(h); rows of ``mean_gamma`` are replicates."""
    mean_gamma = np.atleast_2d(mean_gamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(mean_gamma > 0, np.log(mean_gamma), np.nan)
    x = log_h - log_h.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ x / (x @ x)
    return slope  # NaN if any mean gamma is 0 (model ignores location)


def _boot_index(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def roughness_row(simba: pd.DataFrame, n_boot: int, seed: int) -> dict:
    dists, g = _gamma_matrix(simba)
    G, log_h = g.to_numpy(), np.log(dists)
    alpha = float(_alpha(log_h, G.mean(0))[0])
    boot = _alpha(log_h, G[_boot_index(len(G), n_boot, seed)].mean(axis=1))
    lo, hi = (np.nanquantile(boot, [0.025, 0.975]) if np.isfinite(alpha) else (np.nan, np.nan))
    return {"N": len(G), "alpha": alpha, "alpha_ci_low": float(lo), "alpha_ci_high": float(hi),
            "fit_range_km": f"{dists[0]:g}-{dists[-1]:g}"}


def roughness_pair_row(a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Paired bootstrap of alpha(a) - alpha(b) over the instances both runs explained."""
    da, ga = _gamma_matrix(a)
    db, gb = _gamma_matrix(b)
    if not np.allclose(da, db):
        raise ValueError("Runs used different SIMBA distances")
    common = ga.index.intersection(gb.index)
    A, B, log_h = ga.loc[common].to_numpy(), gb.loc[common].to_numpy(), np.log(da)
    diff = float(_alpha(log_h, A.mean(0))[0] - _alpha(log_h, B.mean(0))[0])
    idx = _boot_index(len(common), n_boot, seed)
    boot = _alpha(log_h, A[idx].mean(axis=1)) - _alpha(log_h, B[idx].mean(axis=1))
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(diff) or len(boot) == 0:
        return {"N": len(common), "alpha_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_boot": np.nan}
    p = min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"N": len(common), "alpha_diff": diff, "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(p)}


# ---------------------------------------------------------------------------
# Spatial autocorrelation of local semivariance (Moran's I)
# ---------------------------------------------------------------------------

def knn_neighbours(lat: np.ndarray, lon: np.ndarray, k: int) -> np.ndarray:
    """``(N, k)`` indices of each point's k nearest other points by great-circle distance."""
    from scipy.spatial import cKDTree

    phi, lam = np.radians(lat), np.radians(lon)
    xyz = np.c_[np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
    _, idx = cKDTree(xyz).query(xyz, k=k + 1)  # chord distance is monotone in great-circle distance
    out = np.empty((len(xyz), k), dtype=int)
    for i, row in enumerate(idx):  # drop the point itself (not always first when coordinates repeat)
        out[i] = [j for j in row if j != i][:k]
    return out


def morans_i(values: np.ndarray, nbrs: np.ndarray, n_perm: int = 999, seed: int = 0) -> dict:
    """Moran's I with row-standardized kNN weights and a one-sided permutation p-value
    (in the direction of the observed value, as in PySAL's ``p_sim``)."""
    z = np.asarray(values, dtype=float)
    z = z - z.mean()
    denom = z @ z
    n = len(z)
    if denom == 0:
        return {"morans_i": np.nan, "expected_i": -1 / (n - 1), "p_perm": np.nan}
    obs = float(z @ z[nbrs].mean(axis=1) / denom)
    rng = np.random.default_rng(seed)
    perm = np.array([(zp @ zp[nbrs].mean(axis=1)) / denom for zp in (rng.permutation(z) for _ in range(n_perm))])
    expected = -1 / (n - 1)
    extreme = np.sum(perm >= obs) if obs >= expected else np.sum(perm <= obs)
    return {"morans_i": obs, "expected_i": expected, "p_perm": float((1 + extreme) / (n_perm + 1))}


def morans_rows(simba: pd.DataFrame, k: int = 8, n_perm: int = 999, seed: int = 0) -> list[dict]:
    """Moran's I of log(gamma) at each distance. Instances with gamma = 0 are left out
    (log undefined); a model whose gamma is 0 everywhere gets NaN."""
    rows = []
    for d, g in simba.groupby("distance_km"):
        g = g[g["gamma"] > 0]
        if len(g) < k + 2:
            rows.append({"distance_km": float(d), "N": len(g), "morans_i": np.nan, "expected_i": np.nan,
                         "p_perm": np.nan})
            continue
        nbrs = knn_neighbours(g["lat"].to_numpy(), g["lon"].to_numpy(), k)
        rows.append({"distance_km": float(d), "N": len(g),
                     **morans_i(np.log(g["gamma"].to_numpy()), nbrs, n_perm, seed)})
    return rows


# ---------------------------------------------------------------------------
# Accuracy-sensitivity trade-off: error-adjusted RMSE and share of predictions moved
# ---------------------------------------------------------------------------

DEFAULT_TAUS = (0.05, 0.10, 0.25)


def test_rmse(preds: pd.DataFrame) -> float:
    """RMSE of the unaugmented test predictions (`validate`), as in Table 2/3."""
    return float(np.sqrt(mean_squared_error(preds["label"], preds["pred"])))


def tradeoff_rows(simba: pd.DataFrame, rmse: float, schemes: list[Displacement],
                  taus=DEFAULT_TAUS) -> tuple[list[dict], list[dict]]:
    """Error-adjusted RMSE and share of instances moved, at every SIMBA distance and per scheme.

    A coordinate error that shifts a prediction by delta changes the expected squared error to
    E[e^2] + E[delta^2] + 2 E[e delta]; the cross term is taken as 0 (random displacement
    direction), so RMSE_adj = sqrt(RMSE^2 + E[delta^2]) with E[delta^2] = mean_x 2 gamma_x(h), or
    the scheme-averaged mean squared shift (``expected_sq_shift``) for a displacement scheme.
    The per-instance shift is sqrt(2 gamma_x(h)) (or sqrt of the scheme-averaged value).
    """
    dists, g = _gamma_matrix(simba)
    G = g.to_numpy()
    targets = [(float(d), "", 2 * G[:, j]) for j, d in enumerate(dists)]
    for sc in schemes:
        if sc.max_km <= dists[-1] + 1e-9:
            targets.append((np.nan, sc.label, expected_sq_shift(dists, G, sc)))
    adj, share = [], []
    for d, scheme, sq in targets:  # sq: per-instance mean squared shift
        rmse_adj = float(np.sqrt(rmse ** 2 + sq.mean()))
        adj.append({"distance_km": d, "scheme": scheme, "N": len(sq), "RMSE": rmse, "RMSE_adj": rmse_adj,
                    "pct_increase": 100 * (rmse_adj / rmse - 1) if rmse > 0 else np.nan})
        shift = np.sqrt(sq)
        for t in taus:
            share.append({"distance_km": d, "scheme": scheme, "N": len(sq), "tau_frac": float(t),
                          "tau_value": float(t) * rmse, "pct_instances": 100 * float(np.mean(shift > t * rmse))})
    return adj, share


def load_baselines(run: Run) -> pd.DataFrame | None:
    """Per-instance baselines written by `baselines`, or None if that command has not been run."""
    p = os.path.join(run.path, "simba", "baselines.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def baseline_rows(simba: pd.DataFrame, attr: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """SIMBA vs gradient / GeoShapley / ablation: per-distance agreement and model-level magnitudes.

    Magnitudes are RMS over instances as % of the model's RMSE (same scale as ``effect_size``).
    """
    from ..explain.baselines import compare_with_simba

    per_d, model = compare_with_simba(simba, attr, n_boot=n_boot, seed=seed)
    rmse = explained_rmse(simba)
    out = {"N": model["N"], "RMSE": rmse, "grad_rms_per_km": model["rms_grad_per_km"]}
    for k in ("phi_loc", "geo_main", "interaction", "ablation"):
        out[f"{k}_pct_of_rmse"] = _pct(model[f"rms_{k}"], rmse)
    return per_d, out


def _wide(long: pd.DataFrame, value: str) -> pd.DataFrame:
    w = long.pivot_table(index=["Dataset", "Model"], columns="distance_km", values=value, sort=False)
    w.columns = [_dist_label(c) for c in w.columns]
    n = long.groupby(["Dataset", "Model"], sort=False)["N"].first().rename("N")
    return w.join(n).reset_index()[["Dataset", "Model", "N", *w.columns]]


def build_tables(runs: list[Run], displacements: list[str] | None = None, n_boot: int = 2000,
                 seed: int = 0, taus=DEFAULT_TAUS) -> dict[str, pd.DataFrame]:
    """All paper tables for the given runs, in the order the runs are listed.

    ``displacements``: specs for ``Displacement.parse`` (default: the DHS urban and rural schemes).
    ``n_boot``, ``seed``: bootstrap replicates and seed for the roughness tables.
    """
    schemes = [Displacement.parse(s) for s in (displacements or DEFAULT_DISPLACEMENTS)]
    acc_rows, long_parts, distance_sets = [], [], {}
    disp_rows, rough_rows, simbas = [], [], {}
    base_parts, base_mag, moran_rows = [], [], []
    adj_rows, share_rows = [], []
    for run in runs:
        preds = load_predictions(run)
        acc_rows.append({"Dataset": run.dataset, "Model": run.model, **accuracy_row(preds)})
        simba = load_simba(run)
        adj, share = tradeoff_rows(simba, test_rmse(preds), schemes, taus)
        key = {"Dataset": run.dataset, "Model": run.model}
        adj_rows += [{**key, **r} for r in adj]
        share_rows += [{**key, **r} for r in share]
        simbas[(run.dataset, run.model)] = simba
        disp_rows += [{"Dataset": run.dataset, "Model": run.model, **r} for r in displacement_rows(simba, schemes)]
        rough_rows.append({"Dataset": run.dataset, "Model": run.model, **roughness_row(simba, n_boot, seed)})
        moran_rows += [{"Dataset": run.dataset, "Model": run.model, **r} for r in morans_rows(simba, seed=seed)]
        attr = load_baselines(run)
        if attr is not None:
            per_d, mag = baseline_rows(simba, attr, n_boot, seed)
            base_parts.append(per_d.assign(Dataset=run.dataset, Model=run.model))
            base_mag.append({"Dataset": run.dataset, "Model": run.model, **mag})
        pd_ = per_distance(simba)
        distance_sets[(run.dataset, run.model)] = tuple(pd_["distance_km"])
        long_parts.append(pd_.assign(Dataset=run.dataset, Model=run.model))

    if len(set(distance_sets.values())) > 1:
        raise ValueError(f"Runs used different SIMBA distances: {distance_sets}")

    pair_rows = []
    keys = list(simbas)
    for i, (ds_a, m_a) in enumerate(keys):
        for ds_b, m_b in keys[i + 1:]:
            if ds_a == ds_b:
                pair_rows.append({"Dataset": ds_a, "Model A": m_a, "Model B": m_b,
                                  **roughness_pair_row(simbas[(ds_a, m_a)], simbas[(ds_b, m_b)], n_boot, seed)})

    long = pd.concat(long_parts, ignore_index=True)
    spearman = long[["Dataset", "Model", "distance_km", "N", "spearman_rho", "spearman_p"]].copy()
    tables = {
        "table2_accuracy": pd.DataFrame(acc_rows),
        "table3_global_ps": _wide(long, "gamma_mean"),
        "table4_pct_sig": _wide(long, "pct_sig_bh"),
        "table4_pct_sig_raw": _wide(long, "pct_sig_raw"),
        "table5_spearman": spearman,
        "effect_size": long[["Dataset", "Model", "distance_km", "N", "rms_shift", "rmse_explained",
                             "shift_pct_of_rmse"]].copy(),
        "displacement_uncertainty": pd.DataFrame(disp_rows, columns=[
            "Dataset", "Model", "scheme", "N", "rms_shift", "rmse_explained", "shift_pct_of_rmse",
            "median_instance_shift", "p90_instance_shift", "note"]),
        "roughness": pd.DataFrame(rough_rows),
        "roughness_pairs": pd.DataFrame(pair_rows, columns=["Dataset", "Model A", "Model B", "N", "alpha_diff",
                                                            "ci_low", "ci_high", "p_boot"]),
        "error_adjusted_rmse": pd.DataFrame(adj_rows, columns=["Dataset", "Model", "distance_km", "scheme", "N",
                                                               "RMSE", "RMSE_adj", "pct_increase"]),
        "share_moved": pd.DataFrame(share_rows, columns=["Dataset", "Model", "distance_km", "scheme", "N",
                                                         "tau_frac", "tau_value", "pct_instances"]),
        "morans_i": pd.DataFrame(moran_rows, columns=["Dataset", "Model", "distance_km", "N", "morans_i",
                                                      "expected_i", "p_perm"]),
        "all_per_distance": long[["Dataset", "Model", *[c for c in long.columns if c not in ("Dataset", "Model")]]],
    }
    if base_parts:  # only for runs where `baselines` has been run
        b = pd.concat(base_parts, ignore_index=True)
        tables["baseline_agreement"] = b[["Dataset", "Model", *[c for c in b.columns if c not in ("Dataset", "Model")]]]
        tables["baseline_magnitudes"] = pd.DataFrame(base_mag)
    return tables


def write_tables(tables: dict[str, pd.DataFrame], out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, df in tables.items():
        p = os.path.join(out_dir, f"{name}.csv")
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Paper tables 3-6 (one row per model)
# ---------------------------------------------------------------------------

def accuracy_paper_row(preds: pd.DataFrame) -> dict:
    """R2, RMSE, MAE, and MAE with test coordinates shuffled across instances (NaN unless
    `validate --shuffle-coords` has been run)."""
    y, yhat = preds["label"], preds["pred"]
    mae = mean_absolute_error(y, yhat)
    row = {"N": len(preds), "R2": r2_score(y, yhat), "RMSE": float(np.sqrt(mean_squared_error(y, yhat))),
           "MAE": mae, "MAE_shuffled_coords": np.nan, "shuffle_mae_increase_pct": np.nan}
    if "pred_shuffled" in preds:
        shuf = mean_absolute_error(y, preds["pred_shuffled"])
        row.update(MAE_shuffled_coords=shuf, shuffle_mae_increase_pct=100 * (shuf / mae - 1) if mae > 0 else np.nan)
    return row


def _tradeoff_target(dataset: str, tradeoff_at: dict | None, schemes: list[Displacement]):
    """Where Table 7 evaluates a dataset: ``("km", h)`` or ``("scheme", Displacement)``.

    ``tradeoff_at`` maps dataset -> "2" (km) or a scheme label or "urban"/"rural" (matched against
    the scheme labels). Default: datasets whose name starts with "DHS" use the rural scheme (the
    last default scheme), all others 2 km."""
    spec = (tradeoff_at or {}).get(dataset)
    if spec is None:
        spec = "rural" if dataset.upper().startswith("DHS") else "2"
    try:
        return "km", float(spec)
    except ValueError:
        hits = [sc for sc in schemes if spec.lower() in sc.label.lower()]
        if len(hits) != 1:
            raise ValueError(f"Table 7 target {spec!r} for {dataset!r} matches {len(hits)} schemes "
                             f"({[sc.label for sc in schemes]})") from None
        return "scheme", hits[0]


def paper_table7(runs: list[Run], schemes: list[Displacement], tau: float = 0.10,
                 tradeoff_at: dict | None = None) -> pd.DataFrame:
    """One row per model, datasets side by side: R2, RMSE, % RMSE increase and P_tau at the
    dataset's target (2 km, or a displacement scheme for DHS)."""
    models = list(dict.fromkeys(r.model for r in runs))
    datasets = list(dict.fromkeys(r.dataset for r in runs))
    rows = {m: {"Model": m} for m in models}
    for run in runs:
        preds = load_predictions(run)
        rmse = test_rmse(preds)
        kind, target = _tradeoff_target(run.dataset, tradeoff_at, schemes)
        adj, share = tradeoff_rows(load_simba(run), rmse, [target] if kind == "scheme" else [], [tau])
        if kind == "km":
            a = [r for r in adj if r["scheme"] == "" and np.isclose(r["distance_km"], target)]
            sh = [r for r in share if r["scheme"] == "" and np.isclose(r["distance_km"], target)]
            where = f"{target:g} km"
        else:
            a = [r for r in adj if r["scheme"] == target.label]
            sh = [r for r in share if r["scheme"] == target.label]
            where = target.label
        if not a:
            raise ValueError(f"{run.path}: no SIMBA results at {where}")
        ds = run.dataset
        rows[run.model].update({f"{ds}: R2": r2_score(preds["label"], preds["pred"]), f"{ds}: RMSE": rmse,
                                f"{ds}: RMSE increase % ({where})": a[0]["pct_increase"],
                                f"{ds}: P_tau={tau:g} % ({where})": sh[0]["pct_instances"]})
    out = pd.DataFrame(list(rows.values()))
    ordered = ["Model"] + [c for ds in datasets for c in out.columns if c.startswith(f"{ds}: ")]
    return out[ordered]


def paper_tables(runs: list[Run], displacements: list[str] | None = None, fidelity_km=(1.0, 2.0, 5.0),
                 radius_km: float = 5.0, n_boot: int = 2000, seed: int = 0, which=(3, 4, 5, 6, 7),
                 tau: float = 0.10, tradeoff_at: dict | None = None) -> dict[str, pd.DataFrame]:
    """Tables 3-6 of the revised paper, one row per run, in the order given.

    * paper_table3_accuracy: R2, RMSE, MAE, MAE with shuffled coordinates and its % increase.
    * paper_table4_displacement: per displacement scheme, RMS shift, median and 90th-percentile
      instance shift, all as % of RMSE.
    * paper_table5_shape: alpha with its 95% CI; gradient fidelity (with CI) at ``fidelity_km``.
    * paper_table6_reliance: RMS location Shapley value and ablation effect as % of RMSE, the SIMBA
      RMS shift at ``radius_km`` as % of RMSE, and Spearman rho(gamma, |phi_loc|) at ``radius_km``.

    * paper_table7_tradeoff: one row per model, datasets side by side (``paper_table7``).

    Baseline columns are NaN for runs without `baselines` results. ``which`` selects tables.
    """
    from ..explain.baselines import compare_with_simba

    schemes = [Displacement.parse(s) for s in (displacements or DEFAULT_DISPLACEMENTS)]
    out = {}
    if 7 in which:
        out["paper_table7_tradeoff"] = paper_table7(runs, schemes, tau, tradeoff_at)
    if not set(which) & {3, 4, 5, 6}:
        return out
    t3, t4, t5, t6 = [], [], [], []
    for run in runs:
        key = {"Dataset": run.dataset, "Model": run.model}
        t3.append({**key, **accuracy_paper_row(load_predictions(run))})

        simba = load_simba(run)
        rmse = explained_rmse(simba)
        dists, g = _gamma_matrix(simba)
        row4 = {**key, "N": len(g), "RMSE": rmse}
        for sc in schemes:
            if sc.max_km > dists[-1] + 1e-9:
                row4.update({f"{sc.label}: {c}": np.nan for c in ("shift_pct", "median_pct", "p90_pct")})
                continue
            per_inst = np.sqrt(expected_sq_shift(dists, g.to_numpy(), sc))
            row4.update({f"{sc.label}: shift_pct": _pct(float(np.sqrt(np.mean(per_inst ** 2))), rmse),
                         f"{sc.label}: median_pct": _pct(float(np.median(per_inst)), rmse),
                         f"{sc.label}: p90_pct": _pct(float(np.quantile(per_inst, 0.9)), rmse)})
        t4.append(row4)

        rough = roughness_row(simba, n_boot, seed)
        row5 = {**key, "N": rough["N"], "alpha": rough["alpha"], "alpha_ci_low": rough["alpha_ci_low"],
                "alpha_ci_high": rough["alpha_ci_high"]}
        attr = load_baselines(run)
        agree = compare_with_simba(simba, attr, n_boot=n_boot, seed=seed)[0] if attr is not None else None
        for d in fidelity_km:
            r = agree[np.isclose(agree["distance_km"], d)] if agree is not None else pd.DataFrame()
            get = (lambda c: float(r[c].iloc[0])) if len(r) else (lambda c: np.nan)
            row5.update({f"fidelity_{d:g}km": get("grad_fidelity"), f"fidelity_{d:g}km_ci_low": get("fidelity_ci_low"),
                         f"fidelity_{d:g}km_ci_high": get("fidelity_ci_high")})
        t5.append(row5)

        at_r = simba[np.isclose(simba["distance_km"], radius_km)]
        shift = _pct(float(np.sqrt(np.mean(2 * at_r["gamma"]))), rmse) if len(at_r) else np.nan
        row6 = {**key, "N": len(g), "phi_loc_pct": np.nan, "ablation_pct": np.nan,
                f"simba_shift_{radius_km:g}km_pct": shift, f"rho_gamma_phi_{radius_km:g}km": np.nan}
        if attr is not None:
            a = attr.set_index("image_name").loc[lambda d: d.index.isin(g.index)]
            row6.update(phi_loc_pct=_pct(float(np.sqrt(np.mean(a["phi_loc"] ** 2))), rmse),
                        ablation_pct=_pct(float(np.sqrt(np.mean(a["ablation"] ** 2))), rmse))
            r = agree[np.isclose(agree["distance_km"], radius_km)]
            if len(r):
                row6[f"rho_gamma_phi_{radius_km:g}km"] = float(r["rho GeoShapley |phi_loc|"].iloc[0])
        t6.append(row6)

    tables = {"paper_table3_accuracy": pd.DataFrame(t3), "paper_table4_displacement": pd.DataFrame(t4),
              "paper_table5_shape": pd.DataFrame(t5), "paper_table6_reliance": pd.DataFrame(t6)}
    return {**{k: v for k, v in tables.items() if int(k.split("table")[1][0]) in which}, **out}
