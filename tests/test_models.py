"""Model wrappers: registry names, save/load round-trip, strict loading, legacy GeoConv checkpoints."""
import pytest
import torch

from simba.core.registries import ModelRegistry
import simba.models  # noqa: F401  (registers models)
from simba.models import GeoConvRegressor, LateFusionRegressor

FAST = {"r18_wc": {"pretrained": False}, "coordConv": {"pretrained": False},
        "biasField": {"pretrained": False}, "geoconv": {}}


def _batch(n=2):
    torch.manual_seed(0)
    return {"image": torch.randn(n, 3, 64, 64), "coords": torch.tensor([[14.6, 121.0], [10.3, 123.9]][:n]),
            "label": torch.zeros(n)}


@pytest.mark.parametrize("name", list(FAST))
def test_save_load_reproduces_outputs(tmp_path, name):
    n = 1 if name == "geoconv" else 2
    mw = ModelRegistry.get(name)(**FAST[name])
    mw.build().eval()
    batch = _batch(n)
    before = mw.predict(batch)
    assert before.shape == (n, 1)
    mw.save(str(tmp_path / "m.torch"))

    fresh = ModelRegistry.get(name)()
    fresh.load(str(tmp_path / "m.torch"))
    fresh.net.eval()
    assert torch.allclose(before, fresh.predict(batch), atol=1e-6)


def test_strict_load_rejects_mismatched_checkpoint(tmp_path):
    mw = LateFusionRegressor(pretrained=False)
    mw.build()
    sd = mw.net.state_dict()
    sd.pop(next(k for k in sd if k.startswith("coord_head")))
    sd["not_a_layer.weight"] = torch.zeros(1)
    torch.save({"state_dict": sd, "cfg": dict(mw.cfg)}, tmp_path / "bad.torch")
    with pytest.raises(RuntimeError, match=r"(?s)missing \(1\).*unexpected \(1\)"):
        LateFusionRegressor().load(str(tmp_path / "bad.torch"))


def test_strict_load_rejects_wrong_shape(tmp_path):
    a = LateFusionRegressor(pretrained=False, coord_proj_dim=32)
    a.build()
    a.save(str(tmp_path / "a.torch"))
    ckpt = torch.load(tmp_path / "a.torch")
    ckpt["cfg"]["coord_proj_dim"] = 16  # cfg says 16 but weights are 32
    torch.save(ckpt, tmp_path / "a.torch")
    with pytest.raises(RuntimeError, match="wrong shape"):
        LateFusionRegressor().load(str(tmp_path / "a.torch"))


def test_legacy_geoconv_checkpoint_loads(tmp_path):
    mw = GeoConvRegressor()
    mw.build()
    torch.save({"state_dict": mw.net.state_dict(), "num_classes": 1}, tmp_path / "old.torch")
    GeoConvRegressor().load(str(tmp_path / "old.torch"))


def test_unknown_setting_raises():
    with pytest.raises(TypeError, match="unknown settings"):
        LateFusionRegressor(not_a_setting=1)
