"""Global variogram figure: one panel per dataset, one line per model.

Each line is the RMS prediction shift sqrt(mean_i 2 gamma_i(h)) as % of the model's MAE
(the ``effect_size`` table), at each SIMBA distance, with a 95% bootstrap band over test
instances. Both axes are logarithmic, so a power-law variogram gamma ~ h^alpha is a straight
line of slope alpha / 2: slope 1 for a smooth prediction surface (alpha = 2), flatter for a
rough one. Two slope guides show this. Dotted verticals mark the DHS displacement maxima
(urban 2 km, rural 5 km). A model whose predictions never change cannot be drawn on a log
axis; it is named in the panel instead. Models keep the same colour and marker in every
panel; a model without SIMBA results on a dataset is listed as not yet run.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import pandas as pd

from .tables import Run, _gamma_matrix

# Categorical slots 1-6 of the reference palette, in fixed order (validated: adjacent CVD
# dE >= 11.8, normal-vision dE >= 20.5). Several sit below 3:1 contrast on white, so every
# line also gets a marker shape and a direct label.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, TEXT_MUTED, GRID, FRAME = "#1f1f1f", "#5f5e5a", "#ebeae6", "#b4b3ae"


def shift_curve(run_dir: str, n_boot: int = 1000, seed: int = 0) -> Optional[pd.DataFrame]:
    """distance_km, pct (RMS shift as % of MAE), lo, hi (95% bootstrap), N; None if no SIMBA results."""
    p = os.path.join(run_dir, "simba", "local_results_bh.csv")
    if not os.path.exists(p):
        return None
    simba = pd.read_csv(p)
    dists, g = _gamma_matrix(simba)
    first = simba.groupby("image_name").first().loc[g.index]
    mae = float((first["y0"] - first["label"]).abs().mean())
    G = g.to_numpy()
    pct = 100 * np.sqrt(np.mean(2 * G, axis=0)) / mae
    idx = np.random.default_rng(seed).integers(0, len(G), size=(n_boot, len(G)))
    boot = 100 * np.sqrt(np.mean(2 * G[idx], axis=1)) / mae            # [n_boot, n_dists]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return pd.DataFrame({"distance_km": dists, "pct": pct, "lo": lo, "hi": hi, "N": len(G)})


def _spread_labels(ys_log: list[float], min_gap: float) -> list[float]:
    """Nudge label positions (log10 units) apart by at least ``min_gap``, keeping order."""
    order = np.argsort(ys_log)
    pos = np.array(ys_log, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - np.array(ys_log)[order]).mean()                      # re-centre the stack
    pos -= max(0.0, shift)
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return list(out)


def make_variogram_plot(runs: list[Run], out: str, n_boot: int = 1000, seed: int = 0,
                        guides_km: tuple[float, ...] = (2.0, 5.0), sharey: bool = True,
                        panel_size: tuple[float, float] = (3.4, 3.0), dpi: int = 300) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    models = list(dict.fromkeys(r.model for r in runs))                # colour follows the model
    if len(models) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} models per figure; got {len(models)}")
    style = {m: (SERIES[i], MARKERS[i]) for i, m in enumerate(models)}
    datasets = list(dict.fromkeys(r.dataset for r in runs))
    curves = {(r.dataset, r.model): shift_curve(r.path, n_boot, seed) for r in runs}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    w, h = panel_size
    fig_w, fig_h = len(datasets) * (w + 0.75) + 0.55, h + 1.75
    fig, axes = plt.subplots(1, len(datasets), figsize=(fig_w, fig_h), squeeze=False, sharey=sharey)
    axes = axes[0]

    positive = [c[["lo", "pct"]].to_numpy().ravel() for c in curves.values() if c is not None]
    positive = np.concatenate(positive) if positive else np.array([1.0])
    positive = positive[positive > 0]
    ylo, yhi = (positive.min() / 2, positive.max() * 3) if len(positive) else (1e-3, 1.0)

    for ax, ds in zip(axes, datasets):
        ds_runs = [r for r in runs if r.dataset == ds]
        not_run, no_change, ends = [], [], []
        n_inst = None
        for r in ds_runs:
            c = curves[(ds, r.model)]
            color, marker = style[r.model]
            if c is None:
                not_run.append(r.model)
                continue
            n_inst = int(c["N"].iloc[0])
            if not (c["pct"] > 0).any():
                no_change.append(r.model)
                continue
            ax.fill_between(c["distance_km"], c["lo"].clip(lower=ylo), c["hi"], color=color, alpha=0.14,
                            linewidth=0, zorder=2)
            ax.plot(c["distance_km"], c["pct"], color=color, lw=1.4, marker=marker, ms=3.6,
                    mec="white", mew=0.5, zorder=3, solid_capstyle="round")
            ends.append((r.model, float(c["pct"].iloc[-1]), float(c["distance_km"].iloc[-1])))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(ylo, yhi) if sharey else None
        dmin = min((c["distance_km"].min() for c in curves.values() if c is not None), default=0.25)
        dmax = max((c["distance_km"].max() for c in curves.values() if c is not None), default=15)
        ax.set_xlim(dmin / 1.35, dmax * 1.35)
        ticks = sorted({float(d) for c in curves.values() if c is not None for d in c["distance_km"]}) or [dmin, dmax]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(FRAME)
            ax.spines[side].set_linewidth(0.6)
        ax.tick_params(which="both", length=2, width=0.5, color=FRAME, labelcolor=TEXT_MUTED, labelsize=6.5)
        ax.set_xlabel("Displacement distance h (km)", color=TEXT, fontsize=7.2)

        y0, y1 = ax.get_ylim()
        for g_km, lab in zip(guides_km, ["DHS urban max", "DHS rural max", "", ""]):
            ax.axvline(g_km, color=TEXT_MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
            if lab:
                ax.text(g_km * 1.04, y1 / 1.25, f"{lab}\n{g_km:g} km", fontsize=5.6, color=TEXT_MUTED,
                        va="top", ha="left", linespacing=1.15)

        # slope guides (log-log slope 1 = smooth, alpha 2; slope 0.5 = rough, alpha 1), bottom right
        gx0, gx1 = dmax / 6, dmax / 1.6
        gy0 = y0 * (y1 / y0) ** 0.06
        for s, lab in ((1.0, "α = 2 (smooth)"), (0.5, "α = 1 (rough)")):
            ax.plot([gx0, gx1], [gy0, gy0 * (gx1 / gx0) ** s], color=TEXT_MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
            ax.text(gx1 * 1.06, gy0 * (gx1 / gx0) ** s, lab, fontsize=5.6, color=TEXT_MUTED, va="center")

        # direct labels at line ends, in text colour, nudged apart
        if ends:
            span = math.log10(y1 / y0)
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
            notes.append("Not yet run: " + ", ".join(not_run))
        sub = (f"{n_inst} test instances · bands: 95% bootstrap CI" if n_inst else "no SIMBA results")
        sub = "\n".join([sub, *notes])
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=6.4, color=TEXT_MUTED, va="bottom",
                linespacing=1.35)
        ax.set_title(ds, loc="left", color=TEXT, fontweight="bold", fontsize=8.5, pad=16 + 9.5 * len(notes))

    axes[0].set_ylabel("RMS prediction shift (% of model MAE)", color=TEXT, fontsize=7.2)
    fig.subplots_adjust(left=0.55 / fig_w, right=1 - 0.75 / fig_w, bottom=0.95 / fig_h, top=1 - 0.8 / fig_h,
                        wspace=0.75 / w)
    handles = [Line2D([], [], color=style[m][0], marker=style[m][1], lw=1.4, ms=3.6, mec="white", mew=0.5,
                      label=m) for m in models]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.55 / fig_w, 0.05 / fig_h), ncol=min(len(models), 3),
               frameon=False, fontsize=6.6, labelcolor=TEXT, handlelength=2.2, columnspacing=1.6, borderaxespad=0)

    stem, ext = os.path.splitext(out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    paths = []
    for e in dict.fromkeys([ext or ".png", ".pdf", ".png"]):
        fig.savefig(stem + e, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(stem + e)
    plt.close(fig)
    return paths
