"""SIMBA prediction variograms with a location-randomized null.

Implements the method of the paper (Sections 3.1-3.4):

* Perturbation (Sec. 3.1): for an instance with image ``I`` and observed
  coordinate ``c``, draw ``m`` bearings ``theta ~ U[0, 2*pi)`` and move ``c``
  exactly ``h`` km along each bearing on the sphere (great-circle
  destination), holding ``I`` fixed.
* Local semivariance (Eq. 4): ``gamma_x(h) = 1/(2m) * sum_i (f(I, c'_i) - f(I, c))^2``.
* Null (Eqs. 6-8): ``R`` times, pair the *same* image with a random location
  ``c~_r`` and compute the semivariance around ``c~_r`` relative to its own
  baseline prediction ``f(I, c~_r)``. Null locations are drawn from the
  coordinates of other instances in the dataset (not uniformly over the
  bounding box), and locations closer than ``null_exclude_km`` to ``c`` are
  excluded so the null never re-measures the observed neighbourhood.
* p-value (Eq. 9): ``p = (1 + #{gamma_null >= gamma_obs}) / (R + 1)``.
* Multiple testing: Benjamini-Hochberg across instances, separately at each
  distance (``add_bh_correction``).

All coordinates in this module are ``(lat, lon)`` in degrees, matching what
``SimbaJSONDataset`` returns and what the models take as input.

This replaces the null in the original ``simba.explain.simba.Simba``, which
used truncated Rayleigh jitter around the *observed* coordinate. That class
has been removed; it is in git history (commit 36520a5) if the submitted
manuscript's numbers need to be reproduced.
"""
from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088

# A predict function maps an (N, 2) array of (lat, lon) to N scalar predictions
# for one fixed image.
PredictFn = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km (vectorized, degrees in)."""
    p1, l1, p2, l2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def destination_points(lat, lon, dist_km, bearings_rad) -> tuple[np.ndarray, np.ndarray]:
    """Points ``dist_km`` from ``(lat, lon)`` along ``bearings_rad``.

    Bearings are clockwise from north. Uses the spherical direct formula, so
    ``haversine_km`` between the input and each output equals ``dist_km``.
    Longitudes are wrapped to [-180, 180).
    """
    phi1 = np.radians(lat)
    lam1 = np.radians(lon)
    theta = np.asarray(bearings_rad, dtype=float)
    delta = np.asarray(dist_km, dtype=float) / EARTH_RADIUS_KM

    sin_phi2 = np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta)
    phi2 = np.arcsin(np.clip(sin_phi2, -1.0, 1.0))
    lam2 = lam1 + np.arctan2(
        np.sin(theta) * np.sin(delta) * np.cos(phi1),
        np.cos(delta) - np.sin(phi1) * np.sin(phi2),
    )
    lon2 = (np.degrees(lam2) + 180.0) % 360.0 - 180.0
    return np.degrees(phi2), lon2


def perturbation_coords(lat: float, lon: float, distances_km: Sequence[float], m: int,
                        rng: np.random.Generator) -> np.ndarray:
    """``(D, m, 2)`` array of perturbed ``(lat, lon)``; fresh random bearings per distance."""
    d = np.asarray(distances_km, dtype=float)
    bearings = rng.uniform(0.0, 2 * np.pi, size=(len(d), m))
    plat, plon = destination_points(lat, lon, d[:, None], bearings)
    return np.stack([plat, plon], axis=-1)


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def exact_float32() -> None:
    """Turn off TF32 for convolutions and matrix multiplies (PyTorch enables it for cuDNN
    convolutions by default on Ampere and newer GPUs).

    TF32 rounds inputs to a 10-bit mantissa. CoordConv feeds (lat/90, lon/180) into its first
    convolution, so under TF32 its coordinates are quantized to steps of roughly 1 km in latitude
    and ~10 km in longitude in the Philippines, and the prediction surface becomes a staircase:
    zero change for small moves, jumps at the steps. Every evaluation command calls this.
    """
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def make_predict_fn(net, image, device: str = "cpu", max_batch: int = 256) -> PredictFn:
    """Wrap ``net(image, coords)`` as a ``PredictFn`` for one fixed image.

    ``image`` is a ``[C, H, W]`` tensor. Coordinates are evaluated in chunks of
    ``max_batch`` with the image repeated along the batch dimension. Use
    ``max_batch=1`` for models that cannot take different coordinates in one
    batch (GeoConv: its hypernetwork emits one set of weights per call).

    If ``net`` has ``encode_image`` and ``predict_from_embeddings`` (the ViT late-fusion
    models), the image is embedded once and only the coordinate path is re-run.
    Inference stays in float32: semivariances can be ~1e-6, below half-precision noise.
    """
    import torch

    exact_float32()
    img = image.to(device).unsqueeze(0)

    # Late-fusion models that expose encode_image / predict_from_embeddings: the image is
    # fixed, so embed it once and re-run only the coordinate path (same outputs, much faster).
    cached = hasattr(net, "encode_image") and hasattr(net, "predict_from_embeddings")
    if cached:
        with torch.no_grad():
            z_img = net.encode_image(img)

    @torch.no_grad()
    def predict(coords: np.ndarray) -> np.ndarray:
        coords = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
        out = np.empty(len(coords), dtype=np.float64)
        for s in range(0, len(coords), max_batch):
            c = torch.from_numpy(coords[s:s + max_batch]).to(device)
            if cached:
                y = net.predict_from_embeddings(z_img.expand(len(c), *z_img.shape[1:]), c)
            else:
                y = net(img.expand(len(c), *img.shape[1:]), c)
            y = y.reshape(len(c), -1)
            if y.shape[1] != 1:
                raise ValueError(f"SIMBA expects one scalar output per instance, got shape {tuple(y.shape)}")
            out[s:s + len(c)] = y[:, 0].double().cpu().numpy()
        return out

    return predict


def semivariance(y0, preds) -> np.ndarray:
    """Eq. 4: half the mean squared change from ``y0`` over the last axis."""
    preds = np.asarray(preds, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    return 0.5 * np.mean((preds - y0[..., None]) ** 2, axis=-1)


# ---------------------------------------------------------------------------
# Null
# ---------------------------------------------------------------------------

def sample_null_locations(pool: np.ndarray, lat: float, lon: float, n: int,
                          rng: np.random.Generator, exclude_km: float) -> np.ndarray:
    """Draw ``n`` null locations from ``pool`` (``(P, 2)`` lat/lon).

    Pool points within ``exclude_km`` of ``(lat, lon)``, and the point itself,
    are never drawn. Sampling is without replacement when the pool is large
    enough.
    """
    pool = np.asarray(pool, dtype=float)
    d = haversine_km(lat, lon, pool[:, 0], pool[:, 1])
    eligible = pool[(d >= exclude_km) & (d > 0)]
    if len(eligible) == 0:
        raise ValueError(f"No null locations at least {exclude_km} km from ({lat}, {lon}).")
    idx = rng.choice(len(eligible), size=n, replace=len(eligible) < n)
    return eligible[idx]


def empirical_pvalues(gamma_obs, gamma_null) -> np.ndarray:
    """Eq. 9: ``(1 + #{null >= obs}) / (R + 1)`` per distance.

    ``gamma_obs``: ``(D,)``; ``gamma_null``: ``(R, D)``.
    """
    gamma_null = np.asarray(gamma_null, dtype=float)
    exceed = (gamma_null >= np.asarray(gamma_obs, dtype=float)[None, :]).sum(axis=0)
    return (1.0 + exceed) / (gamma_null.shape[0] + 1.0)


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values). NaNs pass through."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.minimum(ranked, 1.0)
    q[ok] = adj
    return q


# ---------------------------------------------------------------------------
# Per-instance analysis
# ---------------------------------------------------------------------------

@dataclass
class SimbaConfig:
    distances_km: list[float] = field(default_factory=lambda: [0.25, 1.0, 2.0, 5.0, 10.0, 15.0])
    m: int = 16                 # perturbations per distance (paper: m)
    n_null: int = 100           # null replications (paper: R)
    null_exclude_km: Optional[float] = None  # default: max(distances_km)
    seed: int = 0

    def __post_init__(self):
        self.distances_km = [float(d) for d in self.distances_km]
        if self.null_exclude_km is None:
            self.null_exclude_km = max(self.distances_km)

    def to_dict(self) -> dict:
        return asdict(self)


def instance_rng(seed: int, key: str) -> np.random.Generator:
    """Generator that depends only on the seed and the instance key, so results
    don't change with processing order or when a run is resumed."""
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])


def explain_instance(predict: PredictFn, lat: float, lon: float, null_pool: np.ndarray,
                     cfg: SimbaConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Observed variogram, null variograms and p-values for one instance.

    Returns one row per distance with columns ``distance_km, y0, gamma,
    null_mean, null_q95, p_value``.
    """
    D, m, R = len(cfg.distances_km), cfg.m, cfg.n_null
    centers = np.vstack([[lat, lon], sample_null_locations(null_pool, lat, lon, R, rng, cfg.null_exclude_km)])

    # One block per center: [center, D*m perturbed points]; evaluated in one call.
    block = 1 + D * m
    coords = np.empty((len(centers), block, 2))
    coords[:, 0] = centers
    for k, (clat, clon) in enumerate(centers):
        coords[k, 1:] = perturbation_coords(clat, clon, cfg.distances_km, m, rng).reshape(-1, 2)

    preds = predict(coords.reshape(-1, 2)).reshape(len(centers), block)
    y0 = preds[:, 0]
    gammas = semivariance(y0[:, None], preds[:, 1:].reshape(len(centers), D, m))  # (1+R, D)
    gamma_obs, gamma_null = gammas[0], gammas[1:]

    return pd.DataFrame({
        "distance_km": cfg.distances_km,
        "y0": y0[0],
        "gamma": gamma_obs,
        "null_mean": gamma_null.mean(axis=0),
        "null_q95": np.quantile(gamma_null, 0.95, axis=0),
        "p_value": empirical_pvalues(gamma_obs, gamma_null),
    })


# ---------------------------------------------------------------------------
# Dataset-level summaries
# ---------------------------------------------------------------------------

def add_bh_correction(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Add ``q_value`` (BH across instances, per distance) and significance flags."""
    df = df.copy()
    df["q_value"] = df.groupby("distance_km")["p_value"].transform(lambda s: benjamini_hochberg(s.to_numpy()))
    df["sig_raw"] = df["p_value"] < alpha
    df["sig_bh"] = df["q_value"] < alpha
    return df


def summarize(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Global variogram (Eq. 5) and % significant (Eq. 10) per distance."""
    if "q_value" not in df:
        df = add_bh_correction(df, alpha)
    return df.groupby("distance_km").agg(
        n=("gamma", "size"),
        gamma_mean=("gamma", "mean"),
        gamma_median=("gamma", "median"),
        null_mean=("null_mean", "mean"),
        pct_sig_raw=("sig_raw", lambda s: 100 * s.mean()),
        pct_sig_bh=("sig_bh", lambda s: 100 * s.mean()),
    ).reset_index()


def plot_local_variogram(df_instance: pd.DataFrame, path: str, alpha: float = 0.05,
                         title: Optional[str] = None) -> None:
    """Figure-1-style local variogram: observed gamma, null mean and 95% band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df_instance.sort_values("distance_km")
    sig = d["p_value"].to_numpy() < alpha
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(d["distance_km"], d["null_mean"], color="0.5", ls="--", lw=1, label="Null mean")
    ax.plot(d["distance_km"], d["null_q95"], color="0.5", ls=":", lw=1, label="Null 95th pct.")
    ax.plot(d["distance_km"], d["gamma"], color="0.2", lw=1)
    ax.scatter(d["distance_km"][~sig], d["gamma"][~sig], color="0.6", zorder=3, label="Not significant")
    ax.scatter(d["distance_km"][sig], d["gamma"][sig], color="tab:red", zorder=3, label=f"p < {alpha}")
    ax.set_xlabel("Perturbation distance h (km)")
    ax.set_ylabel("Semivariance γ(h)")
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
