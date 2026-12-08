"""Tests for simba.analysis.tables on hand-built run folders."""
import numpy as np
import pandas as pd
import pytest

from simba.analysis.tables import Run, build_tables


def _make_run(tmp_path, name, gammas, y0, labels, sig_bh, preds, epoch=7):
    """One run folder with two instances (a, b) at distances 1 and 5 km."""
    run = tmp_path / name
    (run / "simba").mkdir(parents=True)
    (run / f"model_epoch{epoch}.torch").write_bytes(b"")
    (run / "model_epoch2.torch").write_bytes(b"")
    pd.DataFrame(preds, columns=["name", "key", "pred", "label"]).to_csv(run / f"test_preds_epoch{epoch}.csv", index=False)
    pd.DataFrame({"name": ["stale"], "key": ["stale"], "pred": [0.0], "label": [99.0]}).to_csv(run / "test_preds_epoch2.csv", index=False)
    rows = []
    for i, inst in enumerate("ab"):
        for j, d in enumerate([1.0, 5.0]):
            rows.append({"image_name": inst, "lat": 0, "lon": 0, "label": labels[i], "distance_km": d,
                         "y0": y0[i], "gamma": gammas[i][j], "null_mean": 0, "null_q95": 0,
                         "p_value": 0.5, "q_value": 0.5, "sig_raw": sig_bh[i][j], "sig_bh": sig_bh[i][j]})
    pd.DataFrame(rows).to_csv(run / "simba" / "local_results_bh.csv", index=False)
    return run


@pytest.fixture
def tables(tmp_path):
    r1 = _make_run(tmp_path, "m1", gammas=[[1.0, 4.0], [3.0, 8.0]], y0=[1.0, 2.0], labels=[0.0, 0.0],
                   sig_bh=[[True, True], [False, True]],
                   preds=[["a", "a", 1.0, 0.0], ["b", "b", 3.0, 2.0], ["c", "c", 2.0, 4.0]])
    r2 = _make_run(tmp_path, "m2", gammas=[[0.0, 0.0], [0.0, 0.0]], y0=[0.0, 0.0], labels=[1.0, 1.0],
                   sig_bh=[[False, False], [False, False]],
                   preds=[["a", "a", 0.0, 0.0], ["b", "b", 1.0, 1.0]])
    return build_tables([Run.parse(f"DS|Model 1|{r1}"), Run.parse(f"DS|Model 2|{r2}")])


def test_accuracy_uses_best_checkpoint_predictions(tables):
    t2 = tables["table2_accuracy"].set_index("Model")
    assert t2.loc["Model 1", "N"] == 3                      # not the stale epoch2 file
    assert t2.loc["Model 1", "MAE"] == pytest.approx(4 / 3)  # |1|, |1|, |2|
    assert t2.loc["Model 1", "MSE"] == pytest.approx(2.0)
    assert t2.loc["Model 2", "R2"] == pytest.approx(1.0)


def test_global_ps_and_pct_sig(tables):
    t3 = tables["table3_global_ps"].set_index("Model")
    assert list(t3.columns) == ["Dataset", "N", "1 km", "5 km"]
    assert t3.loc["Model 1", "1 km"] == pytest.approx(2.0) and t3.loc["Model 1", "5 km"] == pytest.approx(6.0)
    t4 = tables["table4_pct_sig"].set_index("Model")
    assert t4.loc["Model 1", "1 km"] == 50 and t4.loc["Model 1", "5 km"] == 100
    assert t4.loc["Model 2", "5 km"] == 0


def test_effect_size_and_spearman(tables):
    es = tables["effect_size"].set_index(["Model", "distance_km"])
    # Model 1 at 1 km: mean(2*gamma) = 4 -> RMS shift 2; errors 1, 2 -> RMSE sqrt(2.5)
    assert es.loc[("Model 1", 1.0), "rms_shift"] == pytest.approx(2.0)
    assert es.loc[("Model 1", 1.0), "shift_pct_of_rmse"] == pytest.approx(100 * 2 / np.sqrt(2.5))
    sp = tables["table5_spearman"].set_index(["Model", "distance_km"])
    assert sp.loc[("Model 1", 1.0), "spearman_rho"] == pytest.approx(1.0)  # larger gamma <-> larger error
    assert np.isnan(sp.loc[("Model 2", 1.0), "spearman_rho"])            # constant gamma: undefined


def test_bad_run_spec_and_missing_files(tmp_path):
    with pytest.raises(ValueError):
        Run.parse("only|two")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        build_tables([Run("DS", "M", str(tmp_path / "empty"))])


# ---------------------------------------------------------------------------
# Displacement propagation and roughness
# ---------------------------------------------------------------------------

from simba.analysis.tables import (  # noqa: E402
    Displacement, expected_sq_shift, interpolate_gamma, roughness_pair_row, roughness_row,
)

DISTS = np.array([0.25, 1, 2, 5, 10, 15])


def _simba_from_curves(curves, y0=1.0, label=0.0):
    """local_results_bh-style rows for instances with gamma curves at DISTS."""
    rows = [{"image_name": f"i{i}", "distance_km": d, "gamma": g, "y0": y0, "label": label}
            for i, c in enumerate(curves) for d, g in zip(DISTS, c)]
    return pd.DataFrame(rows)


def test_interpolation_is_exact_for_power_laws():
    h = np.array([0.1, 0.25, 0.7, 3.0, 12.0, 15.0])
    for a in (1.0, 1.5, 2.0):
        g = interpolate_gamma(DISTS, (3 * DISTS ** a)[None, :], h)
        np.testing.assert_allclose(g[0], 3 * h ** a, rtol=1e-9)
    with pytest.raises(ValueError, match="beyond"):
        interpolate_gamma(DISTS, DISTS[None, :] ** 2, np.array([16.0]))


def test_expected_shift_matches_closed_form_and_mixture():
    G = (0.5 * DISTS ** 2)[None, :]                     # gamma = c h^2, c = 0.5
    # E[2 c h^2], h ~ U(0, H) = 2 c H^2 / 3
    e = expected_sq_shift(DISTS, G, Displacement.parse("x|5"))
    assert e[0] == pytest.approx(2 * 0.5 * 25 / 3, rel=1e-6)
    mix = expected_sq_shift(DISTS, G, Displacement.parse("x|5:0.99,10:0.01"))
    assert mix[0] == pytest.approx(0.99 * 2 * 0.5 * 25 / 3 + 0.01 * 2 * 0.5 * 100 / 3, rel=1e-6)


def test_displacement_spec_parsing():
    d = Displacement.parse("DHS rural|5:0.99,10:0.01")
    assert d.label == "DHS rural" and d.components == [(5.0, 0.99), (10.0, 0.01)] and d.max_km == 10
    for bad in ("no-bar", "x|5:0.5", "x|0", "x|a"):
        with pytest.raises(ValueError):
            Displacement.parse(bad)


def test_roughness_recovers_exponent_and_pairs_differ():
    rng = np.random.default_rng(1)
    smooth = _simba_from_curves([c * DISTS ** 2 for c in rng.uniform(0.5, 2, 50)])
    rough = _simba_from_curves([c * DISTS ** 1.0 for c in rng.uniform(0.5, 2, 50)])
    r = roughness_row(smooth, n_boot=200, seed=0)
    assert r["alpha"] == pytest.approx(2.0) and r["alpha_ci_low"] <= 2.0 <= r["alpha_ci_high"]
    assert roughness_row(rough, n_boot=200, seed=0)["alpha"] == pytest.approx(1.0)
    pair = roughness_pair_row(smooth, rough, n_boot=200, seed=0)
    assert pair["alpha_diff"] == pytest.approx(1.0) and pair["p_boot"] < 0.05 and pair["N"] == 50


def test_zero_sensitivity_model():
    zero = _simba_from_curves([np.zeros(6)] * 5)
    assert np.isnan(roughness_row(zero, n_boot=50, seed=0)["alpha"])
    assert expected_sq_shift(DISTS, np.zeros((1, 6)), Displacement.parse("x|5"))[0] == 0


def test_build_tables_adds_displacement_and_roughness(tmp_path):
    # fixture runs only go to 5 km: the default DHS rural scheme (to 10 km) gets a note, not an error
    r1 = _make_run(tmp_path, "m1", gammas=[[1.0, 4.0], [3.0, 8.0]], y0=[1.0, 2.0], labels=[0.0, 0.0],
                   sig_bh=[[True, True], [False, True]], preds=[["a", "a", 1.0, 0.0], ["b", "b", 2.0, 0.0]])
    r2 = _make_run(tmp_path, "m2", gammas=[[1.0, 25.0], [2.0, 50.0]], y0=[1.0, 2.0], labels=[0.0, 0.0],
                   sig_bh=[[False, False], [False, False]], preds=[["a", "a", 1.0, 0.0], ["b", "b", 2.0, 0.0]])
    t = build_tables([Run.parse(f"DS|A|{r1}"), Run.parse(f"DS|B|{r2}")], n_boot=100)
    disp = t["displacement_uncertainty"]
    assert set(disp["scheme"]) == {"DHS urban (0-2 km)", "DHS rural (0-5 km, 1% to 10 km)"}
    assert disp.loc[disp["scheme"].str.startswith("DHS rural"), "note"].str.contains("10 km").all()
    assert (disp.loc[disp["scheme"].str.startswith("DHS urban"), "rms_shift"] > 0).all()
    rough = t["roughness"].set_index("Model")
    assert rough.loc["B", "alpha"] == pytest.approx(2.0)                 # 1 -> 25 over 1 -> 5 km
    assert list(t["roughness_pairs"][["Model A", "Model B"]].iloc[0]) == ["A", "B"]


def test_morans_i_clustered_vs_random():
    from simba.analysis.tables import knn_neighbours, morans_i, morans_rows

    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(5, 15, 400), rng.uniform(-10, 5, 400)
    nbrs = knn_neighbours(lat, lon, 8)
    assert nbrs.shape == (400, 8) and not (nbrs == np.arange(400)[:, None]).any()
    smooth = morans_i(lat + 0.5 * lon, nbrs, n_perm=199)          # smooth trend: strongly clustered
    noise = morans_i(rng.normal(size=400), nbrs, n_perm=199)      # independent noise: ~ E[I]
    assert smooth["morans_i"] > 0.8 and smooth["p_perm"] == 1 / 200
    assert abs(noise["morans_i"] - noise["expected_i"]) < 0.1 and noise["p_perm"] > 0.01
    # Through the SIMBA table: zero gamma everywhere -> NaN; positive gamma -> one row per distance.
    df = pd.DataFrame({"distance_km": np.repeat([1.0, 5.0], 400), "lat": np.tile(lat, 2), "lon": np.tile(lon, 2),
                       "gamma": np.r_[np.exp(lat), np.zeros(400)]})
    rows = morans_rows(df, n_perm=99)
    assert rows[0]["morans_i"] > 0.8 and np.isnan(rows[1]["morans_i"]) and rows[1]["N"] == 0
