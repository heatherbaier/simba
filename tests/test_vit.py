"""ViT models and the SatCLIP location encoder (random weights; no downloads)."""
import math

import numpy as np
import pytest
import torch

pytest.importorskip("timm")

from simba.core.registries import ModelRegistry
import simba.models  # noqa: F401
from simba.explain.variogram import make_predict_fn
from simba.models.location_encoders import (
    SatCLIPLocationEncoder, read_satclip_checkpoint, spherical_harmonics,
)
from simba.training.trainer import Trainer, TrainConfig

VITS = ["vit_satclip_l10", "vit_satclip_l40", "vit_coordtoken"]
PHL = torch.tensor([[14.6, 121.0], [10.3, 123.9], [7.1, 125.6]])  # (lat, lon)


def _closed_form_reference(lonlat, L):
    """SatCLIP's closed-form spherical harmonics, as a plain loop."""
    def legendre(l, m, x):
        pmm = torch.ones_like(x)
        if m > 0:
            somx2, fact = torch.sqrt((1 - x) * (1 + x)), 1.0
            for _ in range(m):
                pmm, fact = pmm * (-fact) * somx2, fact + 2.0
        if l == m:
            return pmm
        pmmp1 = x * (2.0 * m + 1.0) * pmm
        if l == m + 1:
            return pmmp1
        for ll in range(m + 2, l + 1):
            pll = ((2.0 * ll - 1.0) * x * pmmp1 - (ll + m - 1.0) * pmm) / (ll - m)
            pmm, pmmp1 = pmmp1, pll
        return pll

    phi, theta = torch.deg2rad(lonlat[:, 0] + 180), torch.deg2rad(lonlat[:, 1] + 90)
    x, out = torch.cos(theta), []
    for l in range(L):
        for m in range(-l, l + 1):
            a = abs(m)
            k = math.sqrt((2 * l + 1) * math.factorial(l - a) / (4 * math.pi * math.factorial(l + a)))
            p = legendre(l, a, x)
            out.append(k * p if m == 0 else math.sqrt(2) * k * p * (torch.cos(a * phi) if m > 0 else torch.sin(a * phi)))
    return torch.stack(out, -1)


@pytest.mark.parametrize("L", [3, 10, 25])
def test_spherical_harmonics_match_satclip_closed_form(L):
    torch.manual_seed(0)
    lonlat = torch.stack([torch.rand(40, dtype=torch.float64) * 360 - 180,
                          torch.rand(40, dtype=torch.float64) * 170 - 85], 1)
    ours = spherical_harmonics(lonlat, L, "closed-form")
    assert ours.shape == (40, L * L)
    assert torch.allclose(ours, _closed_form_reference(lonlat, L), atol=1e-10)


def test_analytic_convention_differs_only_by_pi_and_phase():
    lonlat = torch.tensor([[121.0, 14.6]], dtype=torch.float64)
    a, c = spherical_harmonics(lonlat, 4, "analytic"), spherical_harmonics(lonlat, 4, "closed-form")
    i = 0
    for l in range(4):
        for m in range(-l, l + 1):
            factor = math.pi if m == 0 else (-1) ** abs(m)
            assert torch.allclose(a[:, i], factor * c[:, i])
            i += 1


def test_satclip_encoder_takes_lat_lon_and_swaps_internally():
    enc = SatCLIPLocationEncoder(legendre_polys=10)
    lonlat = PHL.flip(-1).double()
    expected = enc.nnet(spherical_harmonics(lonlat, 10, "analytic")).float()
    assert torch.allclose(enc(PHL), expected)
    assert not torch.allclose(enc(PHL), enc(PHL.flip(-1)))   # order matters


def test_satclip_encoder_is_frozen_and_stays_in_eval():
    net = ModelRegistry.get("vit_satclip_l10")(pretrained=False).build()
    net.train()
    assert not net.loc_encoder.training
    assert all(not p.requires_grad for p in net.loc_encoder.parameters())
    assert torch.equal(net.loc_encoder(PHL), net.loc_encoder(PHL))  # no dropout


def _fake_satclip_ckpt(path, L=10):
    enc = SatCLIPLocationEncoder(L)
    sd = {f"model.location.nnet.{k}": v for k, v in enc.nnet.state_dict().items()}
    sd.update({f"model.nnet.{k}": v for k, v in enc.nnet.state_dict().items()})  # SatCLIP stores both
    sd["model.visual.conv1.weight"] = torch.zeros(1)
    hp = {"le_type": "sphericalharmonics", "pe_type": "siren", "legendre_polys": L, "capacity": 256,
          "num_hidden_layers": 2, "embed_dim": 256, "harmonics_calculation": "analytic"}
    torch.save({"state_dict": sd, "hyper_parameters": hp}, path)
    return enc


def test_read_satclip_checkpoint(tmp_path):
    enc = _fake_satclip_ckpt(tmp_path / "s.ckpt")
    arch, sd = read_satclip_checkpoint(str(tmp_path / "s.ckpt"))
    assert arch == {"legendre_polys": 10, "capacity": 256, "num_hidden_layers": 2, "embed_dim": 256,
                    "harmonics_calculation": "analytic"}
    fresh = SatCLIPLocationEncoder(**arch)
    fresh.nnet.load_state_dict(sd, strict=True)
    assert torch.equal(fresh(PHL), enc(PHL))


@pytest.mark.parametrize("name", VITS)
def test_vit_forward_and_save_load(tmp_path, name):
    torch.manual_seed(0)
    mw = ModelRegistry.get(name)(pretrained=False)
    mw.build().eval()
    batch = {"image": torch.randn(3, 3, 224, 224), "coords": PHL, "label": torch.zeros(3)}
    before = mw.predict(batch)
    assert before.shape == (3, 1)
    mw.save(str(tmp_path / "m.torch"))
    fresh = ModelRegistry.get(name)()     # pretrained=True by default; load must not download
    fresh.load(str(tmp_path / "m.torch"))
    fresh.net.eval()
    assert torch.allclose(before, fresh.predict(batch), atol=1e-5)


@pytest.mark.parametrize("name", VITS)
def test_prediction_depends_on_coordinates(name):
    torch.manual_seed(0)
    net = ModelRegistry.get(name)(pretrained=False).build().eval()
    img = torch.randn(1, 3, 224, 224).expand(2, -1, -1, -1)
    with torch.no_grad():
        y = net(img, torch.tensor([[14.6, 121.0], [-30.0, 20.0]]))
    assert not torch.allclose(y[0], y[1])


@pytest.mark.parametrize("name", ["vit_satclip_l10", "vit_satclip_l40"])
def test_simba_cached_path_matches_full_forward(name):
    torch.manual_seed(0)
    net = ModelRegistry.get(name)(pretrained=False).build().eval()
    image = torch.randn(3, 224, 224)
    coords = np.array([[14.6, 121.0], [14.61, 121.0], [14.6, 121.05], [10.0, 123.0]], dtype=np.float32)
    cached = make_predict_fn(net, image, max_batch=3)(coords)
    with torch.no_grad():
        full = net(image.unsqueeze(0).expand(4, -1, -1, -1), torch.from_numpy(coords)).reshape(-1).double().numpy()
    np.testing.assert_allclose(cached, full, atol=1e-5)


def test_coordtoken_sh_encoder_option():
    net = ModelRegistry.get("vit_coordtoken")(pretrained=False, coord_encoder="sh", legendre_polys=10).build()
    assert net.loc_encoder.out_dim == 100
    assert sum(p.numel() for p in net.loc_encoder.parameters()) == 0


class _NoData:
    pass


def test_head_lr_groups_exclude_frozen_encoder():
    mw = ModelRegistry.get("vit_satclip_l10")(pretrained=False)
    tr = Trainer(mw, _NoData(), TrainConfig(lr=1e-5, head_lr=1e-4, device="cpu"), "vit_satclip_l10", 64)
    backbone_g, head_g = tr.opt.param_groups
    assert backbone_g["lr"] == 1e-5 and head_g["lr"] == 1e-4
    n_backbone = sum(p.numel() for p in tr.net.backbone.parameters())
    assert sum(p.numel() for p in backbone_g["params"]) == n_backbone
    frozen = {id(p) for p in tr.net.loc_encoder.parameters()}
    assert not any(id(p) in frozen for g in tr.opt.param_groups for p in g["params"])
