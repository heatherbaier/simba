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


def _with_preds(path, shuffled=True):
    import pathlib
    p = pathlib.Path(path)
    (p / "model_epoch1.torch").write_bytes(b"")
    df = pd.DataFrame({"label": [0.0, 0.0, 0.0, 0.0], "pred": [1.0, -1.0, 2.0, -2.0]})
    if shuffled:
        df["pred_shuffled"] = 2 * df["pred"]
    df.to_csv(p / "test_preds_epoch1.csv", index=False)
    return path


def test_paper_tables(tmp_path):
    from simba.analysis.tables import paper_tables

    smooth = _with_preds(fake_run(tmp_path, "s"))
    rough = _with_preds(fake_run(tmp_path, "r", alpha=1.0, seed=1), shuffled=False)
    no_base = _with_preds(fake_run(tmp_path, "n", seed=2))
    import os
    os.remove(f"{no_base}/simba/baselines.csv")
    t = paper_tables([Run("PHL", "Smooth", smooth), Run("PHL", "Rough", rough), Run("PHL", "NoBase", no_base)],
                     n_boot=50)
    t3 = t["paper_table3_accuracy"].set_index("Model")
    assert t3.loc["Smooth", "MAE"] == pytest.approx(1.5) and t3.loc["Smooth", "RMSE"] == pytest.approx(np.sqrt(2.5))
    assert t3.loc["Smooth", "MAE_shuffled_coords"] == pytest.approx(3.0)
    assert t3.loc["Smooth", "shuffle_mae_increase_pct"] == pytest.approx(100.0)
    assert np.isnan(t3.loc["Rough", "MAE_shuffled_coords"])

    t5 = t["paper_table5_shape"].set_index("Model")
    assert t5.loc["Smooth", "alpha"] == pytest.approx(2.0)
    for d in ("1", "2", "5"):
        assert t5.loc["Smooth", f"fidelity_{d}km"] == pytest.approx(1.0)
    assert t5.loc["Rough", "fidelity_5km"] == pytest.approx(1 / 5)        # gamma ~ h, gradient matched at 1 km
    assert np.isnan(t5.loc["NoBase", "fidelity_1km"]) and np.isfinite(t5.loc["NoBase", "alpha"])

    simba = pd.read_csv(f"{smooth}/simba/local_results_bh.csv")
    attr = pd.read_csv(f"{smooth}/simba/baselines.csv")
    rmse = np.sqrt(np.mean(simba.groupby("image_name").first()["y0"] ** 2))
    g5 = simba[simba["distance_km"] == 5]["gamma"]
    t6 = t["paper_table6_reliance"].set_index("Model")
    assert t6.loc["Smooth", "simba_shift_5km_pct"] == pytest.approx(100 * np.sqrt(np.mean(2 * g5)) / rmse)
    assert t6.loc["Smooth", "phi_loc_pct"] == pytest.approx(100 * np.sqrt(np.mean(attr["phi_loc"] ** 2)) / rmse)
    assert np.isnan(t6.loc["NoBase", "phi_loc_pct"])

    t4 = t["paper_table4_displacement"].set_index("Model")
    assert {"DHS urban (0-2 km): shift_pct", "DHS rural (0-5 km, 1% to 10 km): p90_pct"} <= set(t4.columns)
    assert (t4.loc["Smooth", "DHS urban (0-2 km): shift_pct"] < t4.loc["Smooth", "DHS rural (0-5 km, 1% to 10 km): shift_pct"])
