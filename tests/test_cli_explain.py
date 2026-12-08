"""End-to-end check of `simba explain` on a tiny synthetic dataset (CPU, untrained models)."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from typer.testing import CliRunner

from simba.cli.main import app
from simba.models import GeoConvRegressor, LateFusionRegressor

runner = CliRunner()
ARGS = ["--prefix", "toy", "--distances", "1,5", "--m", "2", "--n-null", "5", "--device", "cpu"]


@pytest.fixture
def toy_run(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    coords, ys = {}, {}
    for i in range(20):
        name = f"{i:03d}.png"
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(data / name)
        coords[name] = [float(rng.uniform(120, 122)), float(rng.uniform(13, 15))]  # [lon, lat]
        ys[name] = float(rng.normal())
    (data / "toy_coords.json").write_text(json.dumps(coords))
    (data / "toy_ys.json").write_text(json.dumps(ys))

    def make_ckpt(wrapper, name):
        ckpt = tmp_path / name
        ckpt.mkdir()
        wrapper.build()
        wrapper.save(str(ckpt / "model_epoch3.torch"))
        (ckpt / "test_indices.txt").write_text("\n".join(sorted(coords)[:4]))
        (ckpt / "val_indices.txt").write_text("\n".join(sorted(coords)[4:6]))
        return ckpt

    return data, make_ckpt


def _run(model, data, ckpt, *extra):
    return runner.invoke(app, ["explain", "--model", model, "--ckpt-dir", str(ckpt),
                               "--data-root", str(data), *ARGS, *extra])


def test_explain_late_fusion_writes_results_and_resumes(toy_run):
    data, make_ckpt = toy_run
    ckpt = make_ckpt(LateFusionRegressor(pretrained=False), "lf")

    r = _run("r18_wc", data, ckpt, "--max-instances", "2")
    assert r.exit_code == 0, r.output
    local = pd.read_csv(ckpt / "simba" / "local_results.csv")
    assert local["image_name"].nunique() == 2 and len(local) == 4

    r = _run("r18_wc", data, ckpt)  # resume: finishes the 4 test instances without redoing the first 2
    assert r.exit_code == 0, r.output
    local = pd.read_csv(ckpt / "simba" / "local_results.csv")
    assert local["image_name"].nunique() == 4 and len(local) == 8
    assert set(local["image_name"]) == set((ckpt / "test_indices.txt").read_text().splitlines())

    bh = pd.read_csv(ckpt / "simba" / "local_results_bh.csv")
    assert {"q_value", "sig_raw", "sig_bh", "label", "y0"} <= set(bh.columns)
    assert ((bh["p_value"] >= 1 / 6 - 1e-9) & (bh["p_value"] <= 1)).all()
    summary = pd.read_csv(ckpt / "simba" / "global_summary.csv")
    assert list(summary["distance_km"]) == [1.0, 5.0] and (summary["n"] == 4).all()

    r = _run("r18_wc", data, ckpt, "--m", "3")  # different settings into the same folder are refused
    assert r.exit_code != 0


def test_validate_then_explain_then_tables(toy_run, tmp_path):
    data, make_ckpt = toy_run
    ckpt = make_ckpt(LateFusionRegressor(pretrained=False), "full")
    r = runner.invoke(app, ["validate", "--model", "r18_wc", "--data-root", str(data), "--prefix", "toy",
                            "--ckpt-dir", str(ckpt), "--device", "cpu"])
    assert r.exit_code == 0, r.output
    preds = pd.read_csv(ckpt / "test_preds_epoch3.csv")
    assert list(preds["key"]) == sorted((ckpt / "test_indices.txt").read_text().splitlines())
    # No augmentation: predicting twice gives identical results
    runner.invoke(app, ["validate", "--model", "r18_wc", "--data-root", str(data), "--prefix", "toy",
                        "--ckpt-dir", str(ckpt), "--device", "cpu"])
    assert pd.read_csv(ckpt / "test_preds_epoch3.csv")["pred"].equals(preds["pred"])

    assert _run("r18_wc", data, ckpt).exit_code == 0
    # explain's unperturbed prediction matches validate's prediction for the same image
    simba = pd.read_csv(ckpt / "simba" / "local_results.csv").drop_duplicates("image_name")
    merged = simba.merge(preds, left_on="image_name", right_on="key")
    assert np.allclose(merged["y0"], merged["pred"], atol=1e-5)

    out = tmp_path / "tables"
    r = runner.invoke(app, ["tables", "--run", f"Toy|Late Fusion|{ckpt}", "--out-dir", str(out)])
    assert r.exit_code == 0, r.output
    t3 = pd.read_csv(out / "table3_global_ps.csv")
    assert list(t3.columns) == ["Dataset", "Model", "N", "1 km", "5 km"] and t3["N"].iloc[0] == 4


def test_explain_geoconv_runs_unbatched(toy_run):
    data, make_ckpt = toy_run
    ckpt = make_ckpt(GeoConvRegressor(), "gc")
    r = _run("geoconv", data, ckpt, "--max-instances", "1")
    assert r.exit_code == 0, r.output
    assert len(pd.read_csv(ckpt / "simba" / "local_results.csv")) == 2


def test_explain_instance_by_coordinates(toy_run):
    data, make_ckpt = toy_run
    ckpt = make_ckpt(LateFusionRegressor(pretrained=False), "lf1")
    coords = json.loads((data / "toy_coords.json").read_text())
    lon, lat = coords["007.png"]
    r = runner.invoke(app, ["explain-instance", "--model", "r18_wc", "--ckpt-dir", str(ckpt),
                            "--data-root", str(data), "--input-coords", f"{lat},{lon}", *ARGS])
    assert r.exit_code == 0, r.output
    assert (ckpt / "simba" / "instances" / "007.csv").exists()
    assert (ckpt / "simba" / "instances" / "007.png").exists()


def test_validate_shuffle_coords_adds_column(toy_run):
    data, make_ckpt = toy_run
    ckpt = make_ckpt(LateFusionRegressor(pretrained=False), "val")
    res = runner.invoke(app, ["validate", "--model", "r18_wc", "--ckpt-dir", str(ckpt), "--data-root", str(data),
                              "--prefix", "toy", "--device", "cpu", "--shuffle-coords"])
    assert res.exit_code == 0, res.output
    df = pd.read_csv(ckpt / "test_preds_epoch3.csv")
    assert {"pred", "label", "pred_shuffled"} <= set(df.columns) and len(df) == 4
    assert "shuffled coordinates" in res.output


def test_evaluation_commands_turn_off_tf32(toy_run):
    import torch

    data, make_ckpt = toy_run
    ckpt = make_ckpt(LateFusionRegressor(pretrained=False), "tf32")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    r = _run("r18_wc", data, ckpt, "--max-instances", "1")
    assert r.exit_code == 0, r.output
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
