"""Fidelity and Shapley-vs-SIMBA figures on synthetic runs."""
import numpy as np
import pandas as pd
import pytest

from simba.analysis.baseline_plots import make_fidelity_plot, make_shapley_scatter, shapley_points
from simba.analysis.tables import Run

D = np.array([0.25, 1, 2, 5, 10, 15])


def fake_run(root, name, alpha=2.0, scale=1.0, n=60, seed=0):
    """gamma_i(h) = |g_i|^2 h^2 / 4 at 1 km, with exponent alpha (alpha = 2: gradient exact)."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.5, 2.0, n) * scale
    phi = rng.lognormal(0, 1, n) * scale
    rows = [{"image_name": f"i{i}", "lat": 10 + rng.random(), "lon": 120 + rng.random(), "label": 0.0,
             "y0": rng.normal(), "distance_km": h, "gamma": g[i] ** 2 / 4 * h ** alpha}
            for i in range(n) for h in D]
    d = root / name / "simba"
    d.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(d / "local_results_bh.csv", index=False)
    pd.DataFrame({"image_name": [f"i{i}" for i in range(n)], "grad_norm": g, "phi_loc": phi, "geo_main": phi,
                  "interaction": 0 * phi, "ablation": phi}).to_csv(d / "baselines.csv", index=False)
    return str(root / name)


def runs(tmp_path):
    return [Run("PHL", "Smooth", fake_run(tmp_path, "a")),
            Run("PHL", "Rough", fake_run(tmp_path, "b", alpha=1.0, seed=1)),
            Run("PHL", "Zero", fake_run(tmp_path, "z", scale=0.0)),
            Run("DHS", "Smooth", fake_run(tmp_path, "c", scale=0.1, seed=2)),
            Run("DHS", "Not run", str(tmp_path / "missing"))]


def test_shapley_points_units(tmp_path):
    p = fake_run(tmp_path, "a")
    simba = pd.read_csv(f"{p}/simba/local_results_bh.csv")
    attr = pd.read_csv(f"{p}/simba/baselines.csv")
    pts = shapley_points(simba, attr, 5.0)
    rmse = np.sqrt(np.mean(simba.groupby("image_name").first()["y0"] ** 2))
    np.testing.assert_allclose(pts["phi_pct"], 100 * pts["abs_phi"] / rmse)
    np.testing.assert_allclose(pts["shift_pct"], 100 * np.sqrt(2 * pts["gamma"]) / rmse)
    with pytest.raises(ValueError):
        shapley_points(simba, attr, 3.0)


def test_figures_write_png_and_pdf(tmp_path):
    rs = runs(tmp_path)
    for make, name in ((make_fidelity_plot, "fid.png"), (make_shapley_scatter, "shap.png")):
        kw = {"n_boot": 50} if make is make_fidelity_plot else {}
        paths = make(rs, str(tmp_path / "fig" / name), **kw)
        assert sorted(p.rsplit(".", 1)[1] for p in paths) == ["pdf", "png"]
