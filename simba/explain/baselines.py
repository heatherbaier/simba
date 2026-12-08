"""Baseline location attributions to compare SIMBA against (gradient, GeoShapley-style, ablation).

All three are computed per instance for the same model and test instances as SIMBA.

* Gradient (local sensitivity): ``g = grad_c f(I, c)`` by autograd, converted to prediction
  units per km (north, east). For a function that is linear over the distance ``h``, a random
  bearing gives ``E[(g . u h)^2] = |g|^2 h^2 / 2``, so the gradient *predicts* a semivariance
  ``gamma_grad(h) = |g|^2 h^2 / 4``. Where SIMBA's measured ``gamma(h)`` matches it, SIMBA adds
  nothing beyond the gradient norm; where it does not (rough surfaces, alpha < 2), it does.

* GeoShapley-style attribution (Li 2024), with the image as a single player. With two players,
  image ``I`` and location ``c``, exact Shapley values need four expectations over a background
  set ``{(I_b, c_b)}``:

      v(empty) = E_b f(I_b, c_b)       v(loc) = E_b f(I_b, c)
      v(img)   = E_b f(I,  c_b)        v(img, loc) = f(I, c)

  ``geo_main = v(loc) - v(empty)``  location effect for an average image (GeoShapley's phi_GEO)
  ``interaction = f(I, c) - v(img) - v(loc) + v(empty)``  image x location interaction
  ``phi_loc = geo_main + interaction / 2``  the location's Shapley value.

  GeoShapley proper treats each tabular feature as a player; an image has no meaningful
  per-pixel players here, so this is the exact two-player case, not the ``geoshapley`` package.

* Ablation: ``ablation = f(I, c) - v(img)``, the change when the true location is replaced by
  random dataset locations (marginal ablation).

Gradient, GeoShapley and ablation all answer "how much does this prediction depend on
location?" at the scale of the whole dataset (Shapley, ablation) or at an infinitesimal
scale (gradient). SIMBA answers "how much does it change if the location is wrong by h km?".
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .variogram import EARTH_RADIUS_KM

KM_PER_DEG = EARTH_RADIUS_KM * math.pi / 180.0


def coordinate_gradient(net, image, lat: float, lon: float, device: str = "cpu") -> tuple[float, float, float]:
    """``(y0, g_north, g_east)``: prediction and its gradient in prediction units per km."""
    import torch

    c = torch.tensor([[lat, lon]], dtype=torch.float32, device=device, requires_grad=True)
    y = net(image.to(device).unsqueeze(0), c).reshape(-1)
    if y.numel() != 1:
        raise ValueError(f"Expected one scalar output, got {y.numel()}")
    (grad,) = torch.autograd.grad(y[0], c)
    d_lat, d_lon = grad[0].double().cpu().numpy()
    g_n = d_lat / KM_PER_DEG
    g_e = d_lon / (KM_PER_DEG * math.cos(math.radians(lat)))
    return float(y.detach()[0]), float(g_n), float(g_e)


class Background:
    """Fixed background set ``{(I_b, c_b)}`` for the Shapley and ablation expectations."""

    def __init__(self, net, images, coords: np.ndarray, device: str = "cpu", max_batch: int = 64):
        import torch

        self.net, self.device, self.max_batch = net, device, max_batch
        self.images = torch.stack(list(images))  # [K, C, H, W] on CPU
        self.coords = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
        self.cached = hasattr(net, "encode_image") and hasattr(net, "predict_from_embeddings")
        with torch.no_grad():
            self.z = (torch.cat([net.encode_image(self.images[s:s + max_batch].to(device))
                                 for s in range(0, len(self.images), max_batch)])
                      if self.cached else None)
        self.v_empty = float(self.at(self.coords).mean())

    def at(self, coords: np.ndarray):
        """``f(I_b, coords_b)`` for each background image (coords ``[K, 2]`` or one ``[2]``)."""
        import torch

        coords = np.broadcast_to(np.asarray(coords, dtype=np.float32), self.coords.shape)
        out = np.empty(len(coords))
        with torch.no_grad():
            for s in range(0, len(coords), self.max_batch):
                c = torch.from_numpy(np.array(coords[s:s + self.max_batch])).to(self.device)
                if self.cached:
                    y = self.net.predict_from_embeddings(self.z[s:s + len(c)], c)
                else:
                    y = self.net(self.images[s:s + len(c)].to(self.device), c)
                out[s:s + len(c)] = y.reshape(len(c)).double().cpu().numpy()
        return out


def attribute_instance(net, image, lat: float, lon: float, bg: Background, predict) -> dict:
    """Gradient, GeoShapley-style and ablation attributions for one instance.

    ``predict`` is ``make_predict_fn(net, image)`` (fixed image, varying coordinates).
    """
    y0, g_n, g_e = coordinate_gradient(net, image, lat, lon, bg.device)
    v_img = float(predict(bg.coords).mean())
    v_loc = float(bg.at(np.array([lat, lon])).mean())
    geo_main = v_loc - bg.v_empty
    interaction = y0 - v_img - v_loc + bg.v_empty
    return {
        "y0": y0, "grad_north": g_n, "grad_east": g_e, "grad_norm": math.hypot(g_n, g_e),
        "phi_loc": geo_main + interaction / 2, "geo_main": geo_main, "interaction": interaction,
        "ablation": y0 - v_img,
    }


# ---------------------------------------------------------------------------
# Comparison with SIMBA
# ---------------------------------------------------------------------------

ATTRIBUTIONS = {"Gradient |g|": "grad_norm", "GeoShapley |phi_loc|": "phi_loc", "Ablation |delta|": "ablation"}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def compare_with_simba(simba: pd.DataFrame, attr: pd.DataFrame, n_boot: int = 2000,
                       seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Per-distance agreement between SIMBA and the baselines, plus model-level magnitudes.

    Returns ``(per_distance, model_row)``:

    * per distance: ``grad_fidelity = mean gamma / mean gamma_grad`` (1 = SIMBA is just the
      gradient extrapolated; > 1 or < 1 = the surface is not locally linear at that scale), with a
      bootstrap CI over instances, and Spearman correlations of the per-instance ``gamma`` with
      each baseline's per-instance magnitude.
    * model row: RMS of each baseline in prediction units, used to rank models.
    """
    a = attr.set_index("image_name")
    g = simba.pivot_table(index="image_name", columns="distance_km", values="gamma")
    common = g.index.intersection(a.index)
    g, a = g.loc[common], a.loc[common]
    dists = g.columns.to_numpy(dtype=float)
    G = g.to_numpy()                                         # (N, D)
    grad2 = a["grad_norm"].to_numpy() ** 2                   # (N,)
    G_grad = grad2[:, None] * dists[None, :] ** 2 / 4        # (N, D)

    idx = np.random.default_rng(seed).integers(0, len(G), size=(n_boot, len(G)))
    with np.errstate(divide="ignore", invalid="ignore"):
        fid = G.mean(0) / G_grad.mean(0)
        fid_boot = G[idx].mean(1) / G_grad[idx].mean(1)       # (n_boot, D)

    rows = []
    for j, d in enumerate(dists):
        row = {"distance_km": d, "N": len(G), "gamma_mean": G[:, j].mean(), "gamma_grad_mean": G_grad[:, j].mean(),
               "grad_fidelity": fid[j]}
        lo, hi = (np.nanquantile(fid_boot[:, j], [0.025, 0.975]) if np.isfinite(fid[j]) else (np.nan, np.nan))
        row.update(fidelity_ci_low=lo, fidelity_ci_high=hi)
        for label, col in ATTRIBUTIONS.items():
            row[f"rho {label}"] = _spearman(G[:, j], np.abs(a[col].to_numpy()))
        rows.append(row)

    model = {"N": len(G),
             "rms_phi_loc": float(np.sqrt(np.mean(a["phi_loc"] ** 2))),
             "rms_geo_main": float(np.sqrt(np.mean(a["geo_main"] ** 2))),
             "rms_interaction": float(np.sqrt(np.mean(a["interaction"] ** 2))),
             "rms_ablation": float(np.sqrt(np.mean(a["ablation"] ** 2))),
             "rms_grad_per_km": float(np.sqrt(np.mean(grad2)))}
    return pd.DataFrame(rows), model
