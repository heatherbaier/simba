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
    # Model 1 at 1 km: mean(2*gamma) = 4 -> RMS shift 2; |y0 - label| = 1, 2 -> MAE 1.5
    assert es.loc[("Model 1", 1.0), "rms_shift"] == pytest.approx(2.0)
    assert es.loc[("Model 1", 1.0), "shift_pct_of_mae"] == pytest.approx(100 * 2 / 1.5)
    sp = tables["table5_spearman"].set_index(["Model", "distance_km"])
    assert sp.loc[("Model 1", 1.0), "spearman_rho"] == pytest.approx(1.0)  # larger gamma <-> larger error
    assert np.isnan(sp.loc[("Model 2", 1.0), "spearman_rho"])            # constant gamma: undefined


def test_bad_run_spec_and_missing_files(tmp_path):
    with pytest.raises(ValueError):
        Run.parse("only|two")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        build_tables([Run("DS", "M", str(tmp_path / "empty"))])
