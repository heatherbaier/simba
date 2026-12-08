"""Paper maps: one panel per model, each test instance coloured by its displacement-induced
prediction shift.

For each instance, the shift is sqrt(E[2 gamma(h)]) under a displacement scheme (default: DHS
rural, 0-5 km with 1% to 10 km), computed from its local variogram exactly as in the
``displacement_uncertainty`` table, and shown as % of that model's MAE. All panels in a figure
share one logarithmic colour scale, so models are directly comparable. Instances whose
prediction never changes (shift 0) are drawn as hollow grey circles. A run without SIMBA
results is drawn as a "not yet run" placeholder panel.

The basemap is Natural Earth admin-0 countries (public domain), read from a local GeoJSON or
downloaded once from the Natural Earth GitHub repository and cached in ~/.cache/simba. It is
drawn with plain matplotlib in an equirectangular projection with the aspect corrected for
latitude, which is accurate enough at regional scale; no cartopy or geopandas needed.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
from typing import Optional

import numpy as np
import pandas as pd

from .tables import (
    DEFAULT_DISPLACEMENTS, Displacement, Run, _alpha, _gamma_matrix, expected_sq_shift,
)

NE_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
          "ne_{res}_admin_0_countries.geojson")

# Sequential blue ramp, light -> dark (steps 100-700 of the reference palette).
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
LAND, LAND_EDGE = "#efefec", "#b4b3ae"
TEXT, TEXT_MUTED = "#1f1f1f", "#5f5e5a"
CONTEXT_PTS, ZERO_EDGE = "#a8a7a2", "#6f6e69"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def instance_shifts(run_dir: str, scheme: Displacement) -> Optional[pd.DataFrame]:
    """Per-instance lat, lon, shift and shift as % of MAE; None if the run has no SIMBA results."""
    p = os.path.join(run_dir, "simba", "local_results_bh.csv")
    if not os.path.exists(p):
        return None
    simba = pd.read_csv(p)
    dists, g = _gamma_matrix(simba)
    if scheme.max_km > dists[-1] + 1e-9:
        raise ValueError(f"{run_dir}: scheme needs SIMBA distances up to {scheme.max_km:g} km")
    first = simba.groupby("image_name").first().loc[g.index]
    mae = float((first["y0"] - first["label"]).abs().mean())
    shift = np.sqrt(expected_sq_shift(dists, g.to_numpy(), scheme))
    mean_g = g.to_numpy().mean(0)
    return pd.DataFrame({
        "lat": first["lat"].to_numpy(), "lon": first["lon"].to_numpy(), "shift": shift,
        "pct_mae": 100 * shift / mae if mae > 0 else np.nan,
    }, index=g.index).assign(
        rms_pct=100 * math.sqrt(np.mean(shift ** 2)) / mae if mae > 0 else np.nan,
        alpha=float(_alpha(np.log(dists), mean_g)[0]),
    )


def load_context_coords(path: Optional[str]) -> Optional[np.ndarray]:
    """All dataset locations from ``<prefix>_coords.json`` ({key: [lon, lat]}) as [N, 2] (lon, lat)."""
    if not path:
        return None
    with open(path) as f:
        return np.array(list(json.load(f).values()), dtype=float)


def load_countries(basemap: Optional[str] = None, resolution: str = "50m") -> list[np.ndarray]:
    """Country polygon rings as [K, 2] (lon, lat) arrays."""
    if basemap is None:
        cache = os.path.join(os.path.expanduser("~"), ".cache", "simba")
        os.makedirs(cache, exist_ok=True)
        basemap = os.path.join(cache, f"ne_{resolution}_admin_0_countries.geojson")
        if not os.path.exists(basemap):
            urllib.request.urlretrieve(NE_URL.format(res=resolution), basemap + ".part")
            os.replace(basemap + ".part", basemap)
    with open(basemap) as f:
        gj = json.load(f)
    rings = []
    for feat in gj["features"]:
        geom = feat.get("geometry") or {}
        polys = [geom["coordinates"]] if geom.get("type") == "Polygon" else geom.get("coordinates", [])
        if geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        for poly in polys:
            rings.append(np.asarray(poly[0], dtype=float))   # exterior ring; holes are negligible here
    return rings


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _extent(points: list[np.ndarray], pad_frac: float = 0.06):
    allp = np.vstack([p for p in points if p is not None and len(p)])
    lon0, lat0 = allp.min(0)
    lon1, lat1 = allp.max(0)
    px, py = (lon1 - lon0) * pad_frac + 0.3, (lat1 - lat0) * pad_frac + 0.3
    return lon0 - px, lon1 + px, lat0 - py, lat1 + py


def _deg(v, axis):
    hemi = ("E" if v >= 0 else "W") if axis == "x" else ("N" if v >= 0 else "S")
    return f"{abs(v):g}°{hemi}"


def make_map(runs: list[Run], out: str, scheme_spec: Optional[str] = None, coords_json: Optional[str] = None,
             basemap: Optional[str] = None, basemap_resolution: str = "50m", ncols: int = 3,
             title: Optional[str] = None, panel_width: float = 2.4, dpi: int = 300) -> list[str]:
    """Draw one map panel per run; writes ``out`` (its extension) plus a PDF and PNG alongside."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

    scheme = Displacement.parse(scheme_spec or DEFAULT_DISPLACEMENTS[1])
    data = [instance_shifts(r.path, scheme) for r in runs]
    context = load_context_coords(coords_json)
    if all(d is None for d in data) and context is None:
        raise ValueError("No run has SIMBA results and no --coords-json was given; nothing to map.")

    lon0, lon1, lat0, lat1 = _extent([context] + [d[["lon", "lat"]].to_numpy() for d in data if d is not None])
    aspect = 1 / math.cos(math.radians((lat0 + lat1) / 2))       # degrees of lat per degree of lon on screen
    panel_h = panel_width * (lat1 - lat0) * aspect / (lon1 - lon0)

    positive = np.concatenate([d["pct_mae"].to_numpy() for d in data if d is not None] or [np.array([])])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if len(positive):
        vmax = float(positive.max())
        vmin = max(float(np.quantile(positive, 0.01)), vmax * 1e-6)
    else:
        vmin, vmax = 1e-3, 1.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = LinearSegmentedColormap.from_list("simba_blue", BLUE_RAMP)

    n = len(runs)
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    # Layout in inches: [title] [panel titles + panels, rows apart] [x labels] [colour bar + legend]
    left_in, right_in, col_gap = 0.55, 0.1, 0.12
    head_in = 0.45 + (0.3 if title else 0)      # suptitle + first row's panel title/subtitle
    row_gap = 0.5                               # next row's panel title/subtitle
    foot_in = 1.05                              # x tick labels, colour bar, legend
    fig_w = left_in + ncols * panel_width + (ncols - 1) * col_gap + right_in
    fig_h = head_in + nrows * panel_h + (nrows - 1) * row_gap + foot_in
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)

    rings = [r for r in load_countries(basemap, basemap_resolution)
             if r[:, 0].max() >= lon0 - 5 and r[:, 0].min() <= lon1 + 5
             and r[:, 1].max() >= lat0 - 5 and r[:, 1].min() <= lat1 + 5]

    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        run, d = runs[k], data[k]
        ax.add_collection(PolyCollection(rings, facecolor=LAND, edgecolor=LAND_EDGE, linewidth=0.35, zorder=0))
        if context is not None:
            ax.scatter(context[:, 0], context[:, 1], s=0.35, c=CONTEXT_PTS, linewidths=0, alpha=0.45,
                       rasterized=True, zorder=1)
        if d is None:
            ax.text(0.5, 0.5, "Not yet run", transform=ax.transAxes, ha="center", va="center",
                    color=TEXT_MUTED, fontsize=8.5, style="italic",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=LAND_EDGE, lw=0.6))
            sub = ""
        else:
            zero = ~(d["pct_mae"] > 0)
            dz, dp = d[zero], d[~zero].sort_values("pct_mae")          # largest drawn on top
            if len(dz):
                ax.scatter(dz["lon"], dz["lat"], s=7, facecolors="none", edgecolors=ZERO_EDGE,
                           linewidths=0.5, zorder=2, rasterized=True)
            if len(dp):
                ax.scatter(dp["lon"], dp["lat"], s=8, c=dp["pct_mae"].clip(lower=vmin), cmap=cmap, norm=norm,
                           edgecolors="white", linewidths=0.25, zorder=3, rasterized=True)
            rms, alpha = d["rms_pct"].iloc[0], d["alpha"].iloc[0]
            if zero.all():
                sub = "no change at any distance"
            else:
                sub = f"RMS shift {rms:.3g}% of MAE · α = {alpha:.2f}" if np.isfinite(alpha) else f"RMS shift {rms:.3g}% of MAE"
        ax.set_title(run.model, loc="left", color=TEXT, fontweight="bold", pad=11)
        ax.text(0, 1.012, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color=TEXT_MUTED)
        ax.set_xlim(lon0, lon1)
        ax.set_ylim(lat0, lat1)
        ax.set_aspect(aspect)
        ax.set_facecolor("white")
        for side in ax.spines.values():
            side.set_color(LAND_EDGE)
            side.set_linewidth(0.6)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _deg(v, "x")))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _deg(v, "y")))
        ax.tick_params(length=2, width=0.5, color=LAND_EDGE, labelcolor=TEXT_MUTED, labelsize=6.3)
        row, col = divmod(k, ncols)
        if col != 0:
            ax.tick_params(labelleft=False)
        if row != nrows - 1 and k + ncols < n:
            ax.tick_params(labelbottom=False)

    fig.subplots_adjust(left=left_in / fig_w, right=1 - right_in / fig_w, bottom=foot_in / fig_h,
                        top=1 - head_in / fig_h, wspace=col_gap / panel_width, hspace=row_gap / panel_h)
    if title:
        fig.suptitle(title, x=left_in / fig_w, y=1 - 0.08 / fig_h, ha="left", va="top", fontsize=10,
                     color=TEXT, fontweight="bold")

    # colour bar (left half) and legend (right half) along the bottom
    cb_bottom = 0.2 / fig_h
    cax = fig.add_axes([left_in / fig_w, cb_bottom, 0.46 - left_in / fig_w, 0.1 / fig_h])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal",
                      extend="min" if len(positive) and positive.min() < vmin else "neither")
    cb.locator = LogLocator(base=10)
    cb.formatter = FuncFormatter(lambda v, _: f"{v:g}%")
    cb.update_ticks()
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.3, length=2, width=0.5, colors=TEXT_MUTED)
    cb.set_label(f"Prediction shift, % of model MAE\n({scheme.label} displacement)",
                 fontsize=6.8, color=TEXT, labelpad=3, linespacing=1.3)
    cb.ax.xaxis.set_label_position("top")

    handles = [Line2D([], [], ls="", marker="o", ms=4.2, mfc=BLUE_RAMP[8], mec="white", mew=0.4,
                      label="Test instance (colour = shift)"),
               Line2D([], [], ls="", marker="o", ms=4, mfc="none", mec=ZERO_EDGE, mew=0.6,
                      label="No change (shift = 0)")]
    if context is not None:
        handles.append(Line2D([], [], ls="", marker="o", ms=2, mfc=CONTEXT_PTS, mec="none",
                              label="All dataset locations"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.53, 0.08 / fig_h), frameon=False,
               fontsize=6.6, labelcolor=TEXT, handletextpad=0.3, borderaxespad=0, ncol=1)

    stem, ext = os.path.splitext(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    paths = []
    for e in dict.fromkeys([ext or ".png", ".pdf", ".png"]):
        fig.savefig(stem + e, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(stem + e)
    plt.close(fig)
    return paths
