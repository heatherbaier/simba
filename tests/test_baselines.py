"""Gradient / GeoShapley-style / ablation baselines and their comparison with SIMBA."""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typer.testing import CliRunner

from simba.explain.baselines import KM_PER_DEG, Background, attribute_instance, compare_with_simba
from simba.explain.variogram import SimbaConfig, explain_instance, make_predict_fn


class Additive(nn.Module):
    """f(I, c) = mean(I) * s + a * lat + b * lon (+ k * mean(I) * lat if interact)."""

    def __init__(self, a=2.0, b=-1.0, s=3.0, k=0.0):
        super().__init__()
        self.a, self.b, self.s, self.k = a, b, s, k

    def forward(self, image, coords):
        m = image.mean(dim=(1, 2, 3))
        return (self.s * m + self.a * coords[:, 0] + self.b * coords[:, 1] + self.k * m * coords[:, 0])[:, None]


def _bg(net, n=8, seed=0):
    rng = np.random.default_rng(seed)
    imgs = [torch.from_numpy(rng.normal(size=(3, 4, 4)).astype(np.float32)) for _ in range(n)]
    coords = np.c_[rng.uniform(10, 12, n), rng.uniform(120, 122, n)]
    return Background(net, imgs, coords), imgs, coords


def test_gradient_units_per_km():
    net, lat = Additive(), 11.0
    img = torch.zeros(3, 4, 4)
    bg, _, _ = _bg(net)
    r = attribute_instance(net, img, lat, 121.0, bg, make_predict_fn(net, img))
    assert math.isclose(r["grad_north"], 2.0 / KM_PER_DEG, rel_tol=1e-5)
    assert math.isclose(r["grad_east"], -1.0 / (KM_PER_DEG * math.cos(math.radians(lat))), rel_tol=1e-5)


def test_shapley_additive_and_efficiency():
    img = torch.full((3, 4, 4), 0.7)
    lat, lon = 11.3, 121.4
    # Additive model: no interaction; phi_loc = ablation = location term minus its background mean.
    net = Additive()
    bg, _, coords = _bg(net)
    r = attribute_instance(net, img, lat, lon, bg, make_predict_fn(net, img))
    loc_term = 2.0 * lat - 1.0 * lon
    expect = loc_term - np.mean(2.0 * coords[:, 0] - 1.0 * coords[:, 1])
    assert abs(r["interaction"]) < 1e-3
    assert math.isclose(r["phi_loc"], expect, abs_tol=1e-3) and math.isclose(r["ablation"], expect, abs_tol=1e-3)
    # With an interaction, Shapley efficiency still holds: phi_img + phi_loc = f(I, c) - v(empty).
    net = Additive(k=5.0)
    bg, imgs, coords = _bg(net)
    r = attribute_instance(net, img, lat, lon, bg, make_predict_fn(net, img))
    v_img = make_predict_fn(net, img)(coords).mean()
    v_loc = bg.at(np.array([lat, lon])).mean()
    phi_img = (v_img - bg.v_empty) + r["interaction"] / 2
    assert abs(r["interaction"]) > 1e-2
    assert math.isclose(phi_img + r["phi_loc"], r["y0"] - bg.v_empty, abs_tol=1e-3)
    assert math.isclose(r["geo_main"], v_loc - bg.v_empty, abs_tol=1e-4)


def test_gradient_predicts_simba_on_a_linear_surface():
    """On a locally linear surface SIMBA's gamma equals |g|^2 h^2 / 4 (fidelity ~ 1)."""
    net = Additive(a=0.3, b=0.2)
    cfg = SimbaConfig(distances_km=[0.25, 1, 5], m=400, n_null=3)
    rng = np.random.default_rng(1)
    pool = np.c_[rng.uniform(5, 9, 50), rng.uniform(115, 119, 50)]
    bg, _, _ = _bg(net)
    simba, attr = [], []
    for i in range(10):
        img = torch.from_numpy(rng.normal(size=(3, 4, 4)).astype(np.float32))
        lat, lon = 11 + 0.1 * i, 121.0
        pred = make_predict_fn(net, img)
        res = explain_instance(pred, lat, lon, pool, cfg, np.random.default_rng(i))
        simba.append(res.assign(image_name=f"i{i}", label=0.0))
        attr.append({"image_name": f"i{i}", **attribute_instance(net, img, lat, lon, bg, pred)})
    per_d, model = compare_with_simba(pd.concat(simba), pd.DataFrame(attr), n_boot=50)
    np.testing.assert_allclose(per_d["grad_fidelity"], 1.0, atol=0.1)
    assert model["N"] == 10


def test_fidelity_detects_rough_surface():
    """gamma ~ h (alpha = 1) with the gradient matched at 0.25 km: fidelity falls as 1/h."""
    d = np.array([0.25, 1.0, 5.0])
    g = np.linspace(1, 2, 20)
    simba = pd.DataFrame([{"image_name": f"i{i}", "distance_km": h, "gamma": gi ** 2 * 0.25 * h / 4}
                          for i, gi in enumerate(g) for h in d])
    attr = pd.DataFrame({"image_name": [f"i{i}" for i in range(20)], "grad_norm": g, "phi_loc": g,
                         "geo_main": g, "interaction": 0 * g, "ablation": g})
    per_d, _ = compare_with_simba(simba, attr, n_boot=50)
    np.testing.assert_allclose(per_d["grad_fidelity"], 0.25 / d, rtol=1e-9)
    assert (per_d["rho Gradient |g|"] > 0.99).all()


def test_cli_baselines_then_tables(tmp_path):
    from simba.cli.main import app
    from simba.models import CoordConvRegressor
    import json
    from PIL import Image

    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    coords, ys = {}, {}
    for i in range(20):
        name = f"{i:03d}.png"
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(data / name)
        coords[name] = [float(rng.uniform(120, 122)), float(rng.uniform(13, 15))]
        ys[name] = float(rng.normal())
    (data / "toy_coords.json").write_text(json.dumps(coords))
    (data / "toy_ys.json").write_text(json.dumps(ys))
    ckpt = tmp_path / "cc"
    ckpt.mkdir()
    w = CoordConvRegressor(pretrained=False)
    w.build()
    w.save(str(ckpt / "model_epoch1.torch"))
    (ckpt / "test_indices.txt").write_text("\n".join(sorted(coords)[:4]))
    (ckpt / "val_indices.txt").write_text("\n".join(sorted(coords)[4:6]))

    runner = CliRunner()
    common = ["--model", "coordConv", "--ckpt-dir", str(ckpt), "--data-root", str(data), "--prefix", "toy",
              "--device", "cpu"]
    for cmd in (["validate", *common],
                ["explain", *common, "--distances", "1,5", "--m", "2", "--n-null", "5"],
                ["baselines", *common, "--n-background", "6", "--max-instances", "2"],
                ["baselines", *common, "--n-background", "6"]):  # second call resumes
        r = runner.invoke(app, cmd)
        assert r.exit_code == 0, r.output
    b = pd.read_csv(ckpt / "simba" / "baselines.csv")
    assert len(b) == 4 and b["image_name"].is_unique
    r = runner.invoke(app, ["baselines", *common, "--n-background", "7"])
    assert r.exit_code != 0  # different settings into the same folder are refused

    out = tmp_path / "tables"
    r = runner.invoke(app, ["tables", "--run", f"Toy|CoordConv|{ckpt}", "--out-dir", str(out), "--n-boot", "50"])
    assert r.exit_code == 0, r.output
    agree = pd.read_csv(out / "baseline_agreement.csv")
    assert list(agree["distance_km"]) == [1.0, 5.0] and (agree["N"] == 4).all()
    mags = pd.read_csv(out / "baseline_magnitudes.csv")
    assert {"phi_loc_pct_of_rmse", "ablation_pct_of_rmse", "grad_rms_per_km"} <= set(mags.columns)
