"""Figures comparing SIMBA with the baselines (gradient, GeoShapley-style Shapley value).

* ``make_fidelity_plot``: gradient fidelity against distance, one panel per dataset, one line
  per model. Fidelity = measured mean gamma(h) / the gradient's prediction |grad f|^2 h^2 / 4
  (``baseline_agreement``), with a 95% bootstrap band over instances. 1 means the coordinate
  gradient predicts the displacement effect exactly; above 1 it understates it, below 1 it
  overstates it. The DHS displacement radii (urban 2 km, rural 5 km) are shaded.

* ``make_shapley_scatter``: per-instance location Shapley value against SIMBA, one panel per
  model. Both axes are % of the model's RMSE: |phi_loc| and the RMS shift sqrt(2 gamma) at one
  distance (default 5 km). That is a monotone transform of gamma, so Spearman rho (printed in
  each panel) equals the ``baseline_agreement`` rho, and the panels share one scale. The
  dashed diagonal marks equal size.

Both read ``<run>/simba/local_results_bh.csv`` (``explain``) and ``<run>/simba/baselines.csv``
(``baselines``). Models keep the colours and markers of the variograms figure.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import pandas as pd

from .tables import Run, explained_rmse, load_baselines
from .variogram_plot import FRAME, GRID, MARKERS, SERIES, TEXT, TEXT_MUTED, _spread_labels


def _load(run: Run) -> Optional[tuple[pd.DataFrame, pd.DataFrame]]:
    p = os.path.join(run.path, "simba", "local_results_bh.csv")
    attr = load_baselines(run)
    if not os.path.exists(p) or attr is None:
        return None
    return pd.read_csv(p), attr


def _styles(runs: list[Run]) -> dict:
    models = list(dict.fromkeys(r.model for r in runs))
    if len(models) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} models per figure; got {len(models)}")
    return {m: (SERIES[i], MARKERS[i]) for i, m in enumerate(models)}


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    return plt


def _style_ax(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FRAME)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(which="both", length=2, width=0.5, color=FRAME, labelcolor=TEXT_MUTED, labelsize=6.5)


def _save(plt, fig, out: str, dpi: int) -> list[str]:
    stem, ext = os.path.splitext(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    paths = []
    for e in dict.fromkeys([ext or ".png", ".pdf", ".png"]):
        fig.savefig(stem + e, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(stem + e)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Gradient fidelity against distance
# ---------------------------------------------------------------------------

def make_fidelity_plot(runs: list[Run], out: str, n_boot: int = 1000, seed: int = 0,
                       shade_km: tuple[float, float] = (2.0, 5.0),
                       panel_size: tuple[float, float] = (3.4, 3.0), dpi: int = 300) -> list[str]:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    from ..explain.baselines import compare_with_simba

    plt = _setup()
    style = _styles(runs)
    datasets = list(dict.fromkeys(r.dataset for r in runs))
    curves = {}
    for r in runs:
        data = _load(r)
        curves[(r.dataset, r.model)] = None if data is None else compare_with_simba(*data, n_boot=n_boot, seed=seed)[0]

    finite = np.concatenate([c[["grad_fidelity", "fidelity_ci_low", "fidelity_ci_high"]].to_numpy().ravel()
                             for c in curves.values() if c is not None] or [np.array([1.0])])
    finite = finite[np.isfinite(finite) & (finite > 0)]
    ylo = min(finite.min(), 1.0) / 1.6 if len(finite) else 0.5
    yhi = max(finite.max(), 1.0) * 1.6 if len(finite) else 2.0

    w, h = panel_size
    fig_w, fig_h = len(datasets) * (w + 0.75) + 0.55, h + 1.75
    fig, axes = plt.subplots(1, len(datasets), figsize=(fig_w, fig_h), squeeze=False, sharey=True)
    axes = axes[0]
    all_d = sorted({float(d) for c in curves.values() if c is not None for d in c["distance_km"]}) or [0.25, 15.0]
    xlo, xhi = all_d[0] / 1.35, all_d[-1] * 1.35

    for ax, ds in zip(axes, datasets):
        not_run, no_change, ends, n_inst = [], [], [], None
        # DHS displacement radii: darker up to the urban maximum, lighter up to the rural maximum
        ax.axvspan(xlo, shade_km[0], color="#f0efec", zorder=0, lw=0)
        ax.axvspan(shade_km[0], shade_km[1], color="#f7f6f3", zorder=0, lw=0)
        for x0, x1, lab in ((xlo, shade_km[0], f"DHS urban\n≤ {shade_km[0]:g} km"),
                            (shade_km[0], shade_km[1], f"DHS rural\n≤ {shade_km[1]:g} km")):
            ax.text(math.sqrt(max(x0, xlo) * x1), yhi / 1.12, lab, fontsize=5.6, color=TEXT_MUTED,
                    ha="center", va="top", linespacing=1.15, zorder=1)
        ax.axhline(1.0, color=TEXT_MUTED, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.text(xlo * 1.06, 1.0 / 1.06, "gradient exact", fontsize=5.6, color=TEXT_MUTED, ha="left", va="top",
                zorder=1)

        for r in (r for r in runs if r.dataset == ds):
            c = curves[(ds, r.model)]
            color, marker = style[r.model]
            if c is None:
                not_run.append(r.model)
                continue
            n_inst = int(c["N"].iloc[0])
            ok = np.isfinite(c["grad_fidelity"].to_numpy())
            if not ok.any():
                no_change.append(r.model)
                continue
            c = c[ok]
            ax.fill_between(c["distance_km"], c["fidelity_ci_low"].clip(lower=ylo), c["fidelity_ci_high"].clip(upper=yhi),
                            color=color, alpha=0.14, linewidth=0, zorder=2)
            ax.plot(c["distance_km"], c["grad_fidelity"], color=color, lw=1.4, marker=marker, ms=3.6,
                    mec="white", mew=0.5, zorder=3, solid_capstyle="round")
            ends.append((r.model, float(c["grad_fidelity"].iloc[-1]), float(c["distance_km"].iloc[-1])))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.xaxis.set_major_locator(FixedLocator(all_d))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
                                                 if ylo <= t <= yhi]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        _style_ax(ax)
        ax.set_xlabel("Displacement distance h (km)", color=TEXT, fontsize=7.2)

        if ends:
            span = math.log10(yhi / ylo)
            pos = _spread_labels([math.log10(v) for _, v, _ in ends], min_gap=0.055 * span)
            for (m, v, xe), py in zip(ends, pos):
                ax.annotate(m, xy=(xe, v), xytext=(xe * 1.12, 10 ** py), fontsize=6.2, color=TEXT,
                            va="center", ha="left", annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=FRAME, lw=0.4, shrinkA=0, shrinkB=2)
                            if abs(10 ** py / v - 1) > 0.15 else None)

        notes = []
        if no_change:
            notes.append("No change at any distance (not drawn): " + ", ".join(no_change))
        if not_run:
            notes.append("No SIMBA or baselines results: " + ", ".join(not_run))
        sub = f"{n_inst} test instances · bands: 95% bootstrap CI" if n_inst else "no results"
        ax.text(0, 1.015, "\n".join([sub, *notes]), transform=ax.transAxes, fontsize=6.4, color=TEXT_MUTED,
                va="bottom", linespacing=1.35)
        ax.set_title(ds, loc="left", color=TEXT, fontweight="bold", fontsize=8.5, pad=16 + 9.5 * len(notes))

    axes[0].set_ylabel("Measured γ ÷ gradient prediction |∇f|²h²/4", color=TEXT, fontsize=7.2)
    fig.subplots_adjust(left=0.55 / fig_w, right=1 - 0.75 / fig_w, bottom=0.95 / fig_h, top=1 - 0.8 / fig_h,
                        wspace=0.75 / w)
    models = list(style)
    handles = [Line2D([], [], color=style[m][0], marker=style[m][1], lw=1.4, ms=3.6, mec="white", mew=0.5,
                      label=m) for m in models]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.55 / fig_w, 0.05 / fig_h),
               ncol=min(len(models), 3), frameon=False, fontsize=6.6, labelcolor=TEXT, handlelength=2.2,
               columnspacing=1.6, borderaxespad=0)
    return _save(plt, fig, out, dpi)


# ---------------------------------------------------------------------------
# Shapley value against SIMBA, per instance
# ---------------------------------------------------------------------------

def shapley_points(simba: pd.DataFrame, attr: pd.DataFrame, distance_km: float) -> pd.DataFrame:
    """Per instance: |phi_loc| and RMS shift sqrt(2 gamma) at ``distance_km``, both % of RMSE."""
    g = simba[np.isclose(simba["distance_km"], distance_km)].set_index("image_name")["gamma"]
    if g.empty:
        raise ValueError(f"No SIMBA results at {distance_km:g} km")
    a = attr.set_index("image_name")["phi_loc"].abs()
    common = g.index.intersection(a.index)
    rmse = explained_rmse(simba)
    return pd.DataFrame({"gamma": g.loc[common], "abs_phi": a.loc[common],
                         "shift_pct": 100 * np.sqrt(2 * g.loc[common]) / rmse,
                         "phi_pct": 100 * a.loc[common] / rmse})


def make_shapley_scatter(runs: list[Run], out: str, distance_km: float = 5.0, ncols: int = 3,
                         panel_size: tuple[float, float] = (2.0, 1.9), dpi: int = 300) -> list[str]:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from scipy.stats import spearmanr

    plt = _setup()
    style = _styles(runs)
    datasets = list(dict.fromkeys(r.dataset for r in runs))
    groups = [[r for r in runs if r.dataset == ds] for ds in datasets]
    ncols = max(1, min(ncols, max(len(g) for g in groups)))
    group_rows = [math.ceil(len(g) / ncols) for g in groups]
    pts = {}
    for r in runs:
        data = _load(r)
        pts[(r.dataset, r.model)] = None if data is None else shapley_points(*data, distance_km)

    vals = np.concatenate([p[["shift_pct", "phi_pct"]].to_numpy().ravel() for p in pts.values() if p is not None]
                          or [np.array([1.0])])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    lo, hi = (vals.min() / 2, vals.max() * 2) if len(vals) else (1e-3, 100.0)

    w, h = panel_size
    gap_in, title_in = 0.55, 0.6                                 # between panel rows; above each dataset
    n_rows = sum(group_rows)
    fig_w = ncols * w + (ncols - 1) * 0.4 + 1.0
    fig_h = n_rows * h + (n_rows - len(datasets)) * gap_in + len(datasets) * (title_in + gap_in) + 0.55
    fig = plt.figure(figsize=(fig_w, fig_h))
    pct = FuncFormatter(lambda v, _: f"{v:g}%")
    left_in, bottom_in = 0.8, 0.55
    y_top = fig_h - 0.1

    for ds, grp, nr in zip(datasets, groups, group_rows):
        y_top -= title_in
        fig.text(left_in / fig_w, (y_top + 0.3) / fig_h, ds, color=TEXT, fontweight="bold", fontsize=8.5,
                 ha="left", va="bottom")
        for k, r in enumerate(grp):
            row, col = divmod(k, ncols)
            x0 = left_in + col * (w + 0.4)
            y0 = y_top - (row + 1) * h - row * gap_in
            ax = fig.add_axes([x0 / fig_w, y0 / fig_h, w / fig_w, h / fig_h])
            color = style[r.model][0]
            p = pts[(ds, r.model)]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.plot([lo, hi], [lo, hi], color=TEXT_MUTED, lw=0.6, ls=(0, (4, 2)), zorder=1)
            _style_ax(ax)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(base=10, numticks=5))
                axis.set_major_formatter(pct)
                axis.set_minor_formatter(NullFormatter())
            if col:
                ax.tick_params(labelleft=False)
            ax.set_title(r.model, loc="left", color=TEXT, fontweight="bold", fontsize=7.4, pad=3)
            if p is None or not (p["gamma"] > 0).any():
                msg = "No SIMBA or\nbaselines results" if p is None else "No change at\nany distance"
                ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", fontsize=6.4,
                        color=TEXT_MUTED)
                continue
            shown = p[(p["shift_pct"] > 0) & (p["phi_pct"] > 0)]
            # circles for every model: one model per panel (titled), and small filled shapes such as
            # "P" vanish at this size
            ax.scatter(shown["shift_pct"], shown["phi_pct"], s=4, color=color, marker="o", alpha=0.55,
                       linewidths=0, zorder=2, rasterized=True)
            ok = p["gamma"].nunique() > 1 and p["abs_phi"].nunique() > 1
            rho = spearmanr(p["gamma"], p["abs_phi"])[0] if ok else np.nan
            label = f"ρ = {rho:.2f}" if np.isfinite(rho) else "ρ undefined"
            dropped = len(p) - len(shown)
            if dropped:
                label += f"\n{dropped} at 0 not shown"
            ax.text(0.04, 0.96, label, transform=ax.transAxes, ha="left", va="top", fontsize=6.4, color=TEXT,
                    linespacing=1.3, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))
        y_top -= nr * h + (nr - 1) * gap_in + gap_in

    fig.text((left_in + (ncols * w + (ncols - 1) * 0.4) / 2) / fig_w, 0.12 / fig_h,
             f"RMS prediction shift at {distance_km:g} km (% of model RMSE)", color=TEXT, fontsize=7.2,
             ha="center", va="bottom")
    fig.text(0.12 / fig_w, 0.5, "|Location Shapley value| (% of model RMSE)", color=TEXT, fontsize=7.2,
             rotation=90, ha="left", va="center")
    fig.text(1 - 0.1 / fig_w, 0.12 / fig_h, "Dashed: equal size · ρ: Spearman, all instances",
             fontsize=6, color=TEXT_MUTED, ha="right", va="bottom")
    return _save(plt, fig, out, dpi)
