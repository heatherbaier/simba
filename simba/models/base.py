"""Shared base and helpers for coordinate-conditioned regressors.

Every model in SIMBA is a single-output regressor ``f(image, coords)``:

* ``image``:  ``[B, 3, H, W]`` float tensor (ImageNet-normalized by the dataset)
* ``coords``: ``[B, 2]`` float tensor of ``(lat, lon)`` in degrees, in that order
* output:     ``[B, 1]``

To add a model, subclass ``CoordRegressor``, list its hyperparameters in
``DEFAULTS``, implement ``build_net`` and register it::

    @ModelRegistry.register("my_model")
    class MyModel(CoordRegressor):
        DEFAULTS = {"backbone": "vit_b_16", "pretrained": True}

        def build_net(self) -> nn.Module:
            return MyNet(**self.cfg)          # forward(image, coords) -> [B, 1]

Saving, loading, the loss and prediction come from the base class. Checkpoints
store the state dict plus ``cfg``; loading rebuilds the network from ``cfg``
and fails if any weight is missing or unexpected.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from ..core.base_model import BaseModelWrapper


class CoordRegressor(BaseModelWrapper):
    """Base wrapper: hyperparameters in ``cfg``, network in ``net``."""

    DEFAULTS: Dict[str, Any] = {}

    def __init__(self, **cfg):
        unknown = set(cfg) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"{type(self).__name__} got unknown settings {sorted(unknown)}; "
                            f"valid: {sorted(self.DEFAULTS)}")
        self.cfg: Dict[str, Any] = {**self.DEFAULTS, **cfg}
        self.net: nn.Module | None = None

    def build_net(self) -> nn.Module:
        raise NotImplementedError

    def build(self) -> nn.Module:
        self.net = self.build_net()
        return self.net

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        return self.net(batch["image"], batch["coords"])

    def compute_loss(self, pred: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        target = batch["label"].float().view(pred.size(0), -1)
        return F.l1_loss(pred.view(pred.size(0), -1), target)

    @torch.no_grad()
    def predict(self, batch: Dict[str, Any]) -> torch.Tensor:
        out = self.forward(batch)
        return out.view(out.size(0), -1)

    def save(self, path: str) -> None:
        assert self.net is not None, "build() or load() first"
        cfg = dict(self.cfg)
        if "pretrained" in cfg:
            cfg["pretrained"] = False  # weights come from the checkpoint; never re-download
        torch.save({"state_dict": self.net.state_dict(), "cfg": cfg}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        saved = {k: v for k, v in ckpt.get("cfg", {}).items() if k in self.DEFAULTS}
        self.cfg = {**self.DEFAULTS, **saved}
        if "pretrained" in self.cfg:
            self.cfg["pretrained"] = False
        self.build()
        load_state_dict_strict(self.net, ckpt["state_dict"], path)


def load_state_dict_strict(net: nn.Module, state_dict: Dict[str, torch.Tensor], path: str = "") -> None:
    """Load weights, raising a readable error if any are missing, unexpected or mis-shaped."""
    own = net.state_dict()
    missing = sorted(set(own) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(own))
    mis_shaped = sorted(k for k in set(own) & set(state_dict) if own[k].shape != state_dict[k].shape)
    if missing or unexpected or mis_shaped:
        def show(keys):
            return ", ".join(keys[:8]) + (f" ... (+{len(keys) - 8} more)" if len(keys) > 8 else "")
        raise RuntimeError(
            f"Checkpoint {path} does not match {type(net).__name__}.\n"
            f"  missing ({len(missing)}): {show(missing)}\n"
            f"  unexpected ({len(unexpected)}): {show(unexpected)}\n"
            f"  wrong shape ({len(mis_shaped)}): {show(mis_shaped)}")
    net.load_state_dict(state_dict, strict=True)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

_RESNETS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
}


def resnet_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """torchvision ResNet with ``fc`` replaced by Identity; returns ``(net, feature_dim)``."""
    try:
        ctor, weights = _RESNETS[name.lower()]
    except KeyError:
        raise ValueError(f"Unsupported backbone {name!r}; choose from {sorted(_RESNETS)}") from None
    net = ctor(weights=weights if pretrained else None)
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


def encode_coords(coords: torch.Tensor, encoding: str = "raw", norm: str = "global") -> torch.Tensor:
    """Encode ``[B, 2]`` (lat, lon) degrees as ``[B, K]`` features.

    * ``raw``:    K = 2, ``(lat/90, lon/180)`` clamped to [-1, 1] if ``norm="global"``,
                  unchanged degrees if ``norm="none"``
    * ``sincos``: K = 4, ``(sin lat, cos lat, sin lon, cos lon)``; ``norm`` is ignored
    """
    if coords.ndim != 2 or coords.size(1) != 2:
        raise ValueError(f"coords must be [B, 2] = (lat, lon), got {tuple(coords.shape)}")
    lat, lon = coords[:, 0], coords[:, 1]
    if encoding == "raw":
        if norm == "global":
            return torch.stack([torch.clamp(lat / 90.0, -1, 1), torch.clamp(lon / 180.0, -1, 1)], dim=1)
        if norm == "none":
            return torch.stack([lat, lon], dim=1)
        raise ValueError("norm must be 'global' or 'none'")
    if encoding == "sincos":
        lat_r, lon_r = torch.deg2rad(lat), torch.deg2rad(lon)
        return torch.stack([lat_r.sin(), lat_r.cos(), lon_r.sin(), lon_r.cos()], dim=1)
    raise ValueError("encoding must be 'raw' or 'sincos'")


def coord_dim(encoding: str) -> int:
    return {"raw": 2, "sincos": 4}[encoding]
