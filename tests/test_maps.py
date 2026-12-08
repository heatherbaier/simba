"""Smoke test for the map figure (offline: tiny hand-made basemap)."""
import json

import numpy as np
import pandas as pd

from simba.analysis.maps import instance_shifts, make_map
from simba.analysis.tables import Displacement, Run

D = [0.25, 1, 2, 5, 10, 15]


def _run(tmp_path, name, scale, n=20):
    rng = np.random.default_rng(0)
    (tmp_path / name / "simba").mkdir(parents=True)
    rows = [{"image_name": f"i{i}", "lat": 14 + rng.random(), "lon": 121 + rng.random(), "label": 0.0,
             "y0": 2.0, "distance_km": d, "gamma": scale * (i + 1) * d ** 2} for i in range(n) for d in D]
    pd.DataFrame(rows).to_csv(tmp_path / name / "simba" / "local_results_bh.csv", index=False)
    return tmp_path / name


def test_instance_shifts_match_displacement_formula(tmp_path):
    df = instance_shifts(str(_run(tmp_path, "a", 0.5)), Displacement.parse("x|5"))
    # gamma = c h^2 -> E[2 gamma] = 2 c 25 / 3 ; RMSE = 2
    c = 0.5 * np.arange(1, 21)
    np.testing.assert_allclose(df.loc[[f"i{i}" for i in range(20)], "shift"], np.sqrt(2 * c * 25 / 3), rtol=1e-5)
    assert abs(df["alpha"].iloc[0] - 2) < 1e-9
    assert instance_shifts(str(tmp_path / "missing"), Displacement.parse("x|5")) is None


def test_make_map_writes_png_and_pdf_with_placeholder_and_zero_panel(tmp_path):
    basemap = tmp_path / "land.geojson"
    basemap.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[120, 13], [123, 13], [123, 16], [120, 16], [120, 13]]]}}]}))
    coords = tmp_path / "toy_coords.json"
    coords.write_text(json.dumps({f"k{i}": [121 + i / 50, 14 + i / 50] for i in range(50)}))
    runs = [Run("PHL", "A", str(_run(tmp_path, "a", 0.5))), Run("PHL", "Zero", str(_run(tmp_path, "z", 0.0))),
            Run("PHL", "Not run", str(tmp_path / "nothing"))]
    paths = make_map(runs, str(tmp_path / "fig" / "map.png"), coords_json=str(coords), basemap=str(basemap), ncols=2)
    assert sorted(p.rsplit(".", 1)[1] for p in paths) == ["pdf", "png"]
    for p in paths:
        assert (tmp_path / "fig" / p.rsplit("/", 1)[1]).stat().st_size > 1000


def test_variogram_plot_curve_and_figure(tmp_path):
    from simba.analysis.variogram_plot import make_variogram_plot, shift_curve
    c = shift_curve(str(_run(tmp_path, "a", 0.5)), n_boot=100)
    # gamma_i = 0.5 i h^2 -> sqrt(mean 2 gamma) = h sqrt(mean(i)) ; RMSE = 2
    np.testing.assert_allclose(c["pct"], 100 * np.array(D) * np.sqrt(np.mean(np.arange(1, 21))) / 2, rtol=1e-9)
    assert (c["lo"] <= c["pct"]).all() and (c["pct"] <= c["hi"]).all()
    runs = [Run("PHL", "A", str(tmp_path / "a")), Run("PHL", "Zero", str(_run(tmp_path, "z", 0.0))),
            Run("DHS", "A", str(_run(tmp_path, "b", 1.0))), Run("DHS", "Not run", str(tmp_path / "none"))]
    paths = make_variogram_plot(runs, str(tmp_path / "v.png"), n_boot=50)
    assert sorted(p.rsplit(".", 1)[1] for p in paths) == ["pdf", "png"]
