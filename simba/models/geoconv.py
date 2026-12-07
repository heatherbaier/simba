"""GeoConv (Baier & Runfola 2024): a ResNet-18 whose adaptive layers get their
convolution weights from a hypernetwork of (lat, lon); see ``adp_r18.py``.

The hypernetwork produces one set of weights per forward call, so a batch must
share a single coordinate: train with batch size 1 (the trainer accumulates
gradients) and explain with ``max_batch=1``.
"""
from __future__ import annotations

import torch.nn as nn

from ..core.registries import ModelRegistry
from .adp_r18 import BasicBlock, ResNet
from .base import CoordRegressor


@ModelRegistry.register("geoconv")
class GeoConvRegressor(CoordRegressor):
    DEFAULTS = {"normalize": False, "use_means": False}

    def build_net(self) -> nn.Module:
        return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=1,
                      normalize=self.cfg["normalize"], use_means=self.cfg["use_means"])
