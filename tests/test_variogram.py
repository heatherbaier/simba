"""Tests for simba.explain.variogram (location-randomized null)."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from simba.explain.variogram import (
    SimbaConfig, add_bh_correction, benjamini_hochberg, destination_points,
    empirical_pvalues, explain_instance, haversine_km, instance_rng,
    make_predict_fn, perturbation_coords, sample_null_locations, semivariance,
    summarize,
)


# --- geometry ---------------------------------------------------------------

@pytest.mark.parametrize("lat,lon", [(0.0, 0.0), (14.6, 121.0), (7.2, -10.7), (60.0, 179.99), (-45.0, -179.9)])
@pytest.mark.parametrize("h", [0.25, 2.0, 15.0])
def test_destination_points_are_exactly_h_away(lat, lon, h):
    bearings = np.linspace(0, 2 * np.pi, 37)
    plat, plon = destination_points(lat, lon, h, bearings)
    assert np.allclose(haversine_km(lat, lon, plat, plon), h, atol=1e-9)
    assert np.all((plon >= -180) & (plon < 180))


def test_bearing_convention_north_is_zero_east_is_half_pi():
    plat, plon = destination_points(10.0, 20.0, 5.0, np.array([0.0, np.pi / 2]))
    assert plat[0] > 10.0 and np.isclose(plon[0], 20.0)
    assert np.isclose(plat[1], 10.0, atol=1e-3) and plon[1] > 20.0


def test_perturbation_coords_shape_and_randomness():
    rng = np.random.default_rng(0)
    pc = perturbation_coords(14.6, 121.0, [1, 5], m=16, rng=rng)
    assert pc.shape == (2, 16, 2)
    assert np.allclose(haversine_km(14.6, 121.0, pc[1, :, 0], pc[1, :, 1]), 5.0)
    assert len(np.unique(np.round(pc[0, :, 0], 9))) == 16  # not 4 fixed directions


# --- statistics -------------------------------------------------------------

def test_semivariance_matches_eq4():
    assert semivariance(1.0, [1.0, 3.0]) == pytest.approx(0.5 * (0 + 4) / 2)


def test_empirical_pvalues_eq9():
    obs = np.array([1.0, 1.0])
    null = np.array([[0.5, 2.0], [0.5, 1.0], [0.5, 0.1], [0.5, 3.0]])  # R = 4
    # distance 0: no null >= obs -> 1/5 ; distance 1: three >= obs -> 4/5
    assert np.allclose(empirical_pvalues(obs, null), [1 / 5, 4 / 5])


def test_pvalue_never_zero_and_ties_are_not_significant():
    assert empirical_pvalues([10.0], np.zeros((99, 1)))[0] == pytest.approx(0.01)
    assert empirical_pvalues([0.0], np.zeros((99, 1)))[0] == 1.0


def test_benjamini_hochberg_reference_values():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = benjamini_hochberg(p)
    # sorted p: .005 .01 .03 .04 (n=4) -> .02 .02 .04 .04
    assert np.allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])


def test_null_locations_exclude_self_and_neighbourhood():
    pool = np.array([[0.0, 0.0], [0.0, 0.05], [0.0, 1.0], [1.0, 1.0]])  # 0.05 deg ~ 5.6 km
    rng = np.random.default_rng(0)
    locs = sample_null_locations(pool, 0.0, 0.0, 50, rng, exclude_km=10.0)
    assert set(map(tuple, locs)) <= {(0.0, 1.0), (1.0, 1.0)}
    with pytest.raises(ValueError):
        sample_null_locations(pool, 0.0, 0.0, 5, rng, exclude_km=1e5)


# --- end to end on synthetic predictors --------------------------------------

POOL = np.array([[lat, lon] for lat in np.linspace(5, 15, 21) for lon in np.linspace(-10, 10, 21)])
CFG = SimbaConfig(distances_km=[0.25, 1, 2, 5, 10, 15], m=16, n_null=99, seed=0)


def test_coordinate_independent_model_gives_zero_variogram_and_p_one():
    res = explain_instance(lambda c: np.full(len(c), 3.0), 10.0, 0.0, POOL, CFG, instance_rng(0, "a"))
    assert np.all(res["gamma"] == 0) and np.all(res["p_value"] == 1.0)
    assert np.all(res["y0"] == 3.0)


def test_baseline_is_the_unperturbed_prediction():
    """Regression test for the old bug where gamma was measured from a perturbed prediction."""
    a = 2.0
    f = lambda c: a * c[:, 0]  # linear in latitude
    res = explain_instance(f, 10.0, 0.0, POOL, CFG, instance_rng(0, "b"))
    assert res["y0"].iloc[0] == pytest.approx(20.0)
    # Linear surface: gamma(h) ~ 0.5 * a^2 * E[(h/111.2 * cos theta)^2] = a^2 h^2 / (4 * 111.2^2)
    expected = a ** 2 * np.array(CFG.distances_km) ** 2 / (4 * 111.195 ** 2)
    assert np.allclose(res["gamma"], expected, rtol=0.5)


def test_false_positive_rate_is_alpha_when_sensitivity_is_the_same_everywhere():
    """On a globally linear surface the observed point is exchangeable with the null
    points, so p is ~Uniform and P(p < 0.05) should be ~5%."""
    f = lambda c: 2.0 * c[:, 0] - 0.5 * c[:, 1]
    cfg = SimbaConfig(distances_km=[1, 5, 15], m=16, n_null=99)
    rng = np.random.default_rng(1)
    centers = POOL[rng.choice(len(POOL), 300, replace=False)]
    p = np.concatenate([explain_instance(f, la, lo, POOL, cfg, instance_rng(0, f"{la},{lo}"))["p_value"]
                        for la, lo in centers])
    assert 0.02 < np.mean(p < 0.05) < 0.09


def test_location_specific_bump_is_detected_here_and_not_elsewhere():
    """A 5 km-wide bump at the observed location is significant at every radius
    (the null surface is nearly flat), and a far-away instance is not."""
    c0 = np.array([10.0, 0.0])

    def f(c):
        d = haversine_km(c0[0], c0[1], c[:, 0], c[:, 1])
        return np.exp(-(d / 5.0) ** 2) + 1e-6 * c[:, 0]  # tiny global trend so the null is not exactly 0

    res = explain_instance(f, *c0, POOL, CFG, instance_rng(0, "c")).set_index("distance_km")
    assert res["p_value"].max() == pytest.approx(1 / 100)

    far = explain_instance(f, 5.0, -10.0, POOL, CFG, instance_rng(0, "d"))
    assert np.all(far["p_value"] > 0.05)


def test_results_are_reproducible_per_instance_key():
    f = lambda c: np.sin(c[:, 0] * 3) + np.cos(c[:, 1] * 2)
    r1 = explain_instance(f, 10.0, 0.0, POOL, CFG, instance_rng(0, "x"))
    r2 = explain_instance(f, 10.0, 0.0, POOL, CFG, instance_rng(0, "x"))
    r3 = explain_instance(f, 10.0, 0.0, POOL, CFG, instance_rng(1, "x"))
    assert r1.equals(r2) and not r1.equals(r3)


def test_bh_and_summary_per_distance():
    import pandas as pd
    df = pd.DataFrame({"distance_km": [1, 1, 1, 2, 2, 2], "gamma": [1, 2, 3, 4, 5, 6],
                       "null_mean": 0.0, "p_value": [0.01, 0.02, 0.5, 0.01, 0.01, 0.01]})
    out = add_bh_correction(df)
    assert list(out["sig_bh"]) == [True, True, False, True, True, True]
    s = summarize(out).set_index("distance_km")
    assert s.loc[1, "pct_sig_bh"] == pytest.approx(200 / 3) and s.loc[2, "gamma_mean"] == 5


# --- torch wrapper ----------------------------------------------------------

class _ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)

    def forward(self, image, coords):
        return self.lin(coords) + image.mean(dim=(1, 2, 3)).unsqueeze(1)


def test_predict_fn_chunking_is_consistent():
    torch.manual_seed(0)
    net = _ToyNet().eval()
    img = torch.randn(3, 8, 8)
    coords = np.random.default_rng(0).uniform(-10, 10, size=(37, 2))
    a = make_predict_fn(net, img, max_batch=1)(coords)
    b = make_predict_fn(net, img, max_batch=256)(coords)
    assert a.shape == (37,) and np.allclose(a, b, atol=1e-5)
