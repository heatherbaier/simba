import numpy as np
import pandas as pd
import pytest

from simba.analysis.tables import (DEFAULT_DISPLACEMENTS, Displacement, Run, build_tables, expected_sq_shift,
                                   paper_tables, tradeoff_rows)

D = [0.25, 1.0, 2.0, 5.0, 10.0, 15.0]


def simba_frame(gammas):
    """gammas: n_instances x len(D) array of local semivariances."""
    return pd.DataFrame([{"image_name": f"i{i}", "lat": 0.0, "lon": 0.0, "label": 0.0, "y0": 0.0,
                          "distance_km": h, "gamma": gammas[i, j], "p_value": 0.5, "q_value": 0.5,
                          "sig_raw": False, "sig_bh": False}
                         for i in range(gammas.shape[0]) for j, h in enumerate(D)])


def test_pct_increase_formula_and_spot_check():
    # S = 100 * sqrt(2 gamma) / RMSE = 7.0% at 2 km  ->  100 (sqrt(1 + 0.07^2) - 1) = 0.245%
    rmse = 2.0
    gamma = (0.07 * rmse) ** 2 / 2
    adj, _ = tradeoff_rows(simba_frame(np.full((10, len(D)), gamma)), rmse, [])
    row = next(r for r in adj if r["distance_km"] == 2.0)
    assert row["pct_increase"] == pytest.approx(100 * (np.sqrt(1 + 0.07 ** 2) - 1))
    assert row["pct_increase"] == pytest.approx(0.245, abs=5e-4)
    assert row["RMSE_adj"] == pytest.approx(np.sqrt(rmse ** 2 + 2 * gamma))


def test_zero_sensitivity_gives_zero():
    schemes = [Displacement.parse(s) for s in DEFAULT_DISPLACEMENTS]
    adj, share = tradeoff_rows(simba_frame(np.zeros((5, len(D)))), 1.5, schemes)
    assert all(r["pct_increase"] == 0 for r in adj)
    assert all(r["pct_instances"] == 0 for r in share)
    assert {r["scheme"] for r in adj} == {""} | {s.label for s in schemes}


def test_share_moved_and_schemes():
    rmse = 1.0
    shifts = np.array([0.0, 0.06, 0.2, 0.3])               # per-instance sqrt(2 gamma), constant over h
    G = np.repeat((shifts ** 2 / 2)[:, None], len(D), axis=1)
    schemes = [Displacement.parse(s) for s in DEFAULT_DISPLACEMENTS]
    adj, share = tradeoff_rows(simba_frame(G), rmse, schemes, taus=(0.05, 0.1, 0.25))
    at1 = {r["tau_frac"]: r["pct_instances"] for r in share if r["distance_km"] == 1.0}
    assert at1 == {0.05: 75.0, 0.1: 50.0, 0.25: 25.0}
    sc = schemes[-1]
    e = expected_sq_shift(D, G, sc)
    row = next(r for r in adj if r["scheme"] == sc.label)
    assert np.isnan(row["distance_km"])
    assert row["RMSE_adj"] == pytest.approx(np.sqrt(1 + e.mean()))
    s_rows = {r["tau_frac"]: r["pct_instances"] for r in share if r["scheme"] == sc.label}
    assert s_rows[0.1] == pytest.approx(100 * np.mean(np.sqrt(e) > 0.1))


def _run(root, name, gamma, label="PHL"):
    d = root / name
    (d / "simba").mkdir(parents=True)
    simba_frame(np.full((6, len(D)), gamma)).to_csv(d / "simba" / "local_results_bh.csv", index=False)
    (d / "model_epoch1.torch").write_bytes(b"")
    pd.DataFrame({"label": [0.0] * 4, "pred": [1.0, -1.0, 1.0, -1.0]}).to_csv(d / "test_preds_epoch1.csv",
                                                                             index=False)
    return str(d)


def test_build_tables_and_table7(tmp_path):
    g = (0.07 ** 2) / 2                                     # test RMSE = 1 -> S = 7% at every h
    runs = [Run("PHL", "Zero", _run(tmp_path, "a", 0.0)), Run("PHL", "Rough", _run(tmp_path, "b", g)),
            Run("DHS", "Zero", _run(tmp_path, "c", 0.0)), Run("DHS", "Rough", _run(tmp_path, "d", g))]
    t = build_tables(runs[:2], n_boot=20)
    assert {"error_adjusted_rmse", "share_moved"} <= set(t)
    adj = t["error_adjusted_rmse"]
    assert adj.query("Model == 'Zero'")["pct_increase"].eq(0).all()
    assert len(t["share_moved"]) == 2 * (len(D) + 2) * 3

    t7 = paper_tables(runs, which=(7,))["paper_table7_tradeoff"]
    assert list(t7["Model"]) == ["Zero", "Rough"]
    cols = list(t7.columns)
    assert cols[1].startswith("PHL: ") and cols[-1].startswith("DHS: ")
    r = t7.set_index("Model")
    assert r.loc["Zero", "PHL: RMSE increase % (2 km)"] == 0
    assert r.loc["Rough", "PHL: RMSE increase % (2 km)"] == pytest.approx(0.245, abs=5e-4)
    assert r.loc["Rough", "PHL: P_tau=0.1 % (2 km)"] == 0      # 7% < 10% of RMSE
    rural = [c for c in cols if c.startswith("DHS: RMSE increase") and "rural" in c]
    assert len(rural) == 1 and r.loc["Zero", rural[0]] == 0
    assert r.loc["Rough", "PHL: RMSE"] == pytest.approx(1.0)
