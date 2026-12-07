"""BiasField: coordinates mapped to a bias added to the pooled image features.

    z_img = ResNet(image)                [B, D]
    b     = MLP(encode_coords(lat, lon)) [B, D]
    y     = Linear(z_img + alpha * b)    alpha learnable by default
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.registries import ModelRegistry
from .base import CoordRegressor, coord_dim, encode_coords, resnet_backbone


class BiasFieldNet(nn.Module):
    def __init__(self, backbone, img_head, coord_head, final, alpha_param: Optional[nn.Parameter],
                 alpha_const: float, encoding: str, norm: str, unit_norm: bool):
        super().__init__()
        self.backbone = backbone
        self.img_head = img_head
        self.coord_head = coord_head
        self.final = final
        self.alpha_param = alpha_param
        self.alpha_const = alpha_const
        self.encoding = encoding
        self.norm = norm
        self.unit_norm = unit_norm

    def forward(self, image: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        z_img = self.img_head(self.backbone(image))
        b = self.coord_head(encode_coords(coords, self.encoding, self.norm))
        if self.unit_norm:
            z_img, b = F.normalize(z_img, dim=1), F.normalize(b, dim=1)
        alpha = self.alpha_param if self.alpha_param is not None else self.alpha_const
        return self.final(z_img + alpha * b)


@ModelRegistry.register("biasField")
class BiasFieldRegressor(CoordRegressor):
    DEFAULTS = {
        "num_outputs": 1,
        "backbone": "resnet18",
        "pretrained": True,
        "coord_encoding": "raw",
        "coord_norm": "global",
        "coord_hidden": 64,
        "dropout": 0.1,
        "img_fc_dim": None,
        "unit_norm": False,     # L2-normalize z_img and b before adding
        "alpha_init": 1.0,
        "learn_alpha": True,
    }

    def build_net(self) -> nn.Module:
        c = self.cfg
        backbone, feat_dim = resnet_backbone(c["backbone"], c["pretrained"])
        if c["img_fc_dim"] is not None:
            img_head = nn.Sequential(nn.Linear(feat_dim, c["img_fc_dim"]), nn.ReLU(inplace=True), nn.Dropout(c["dropout"]))
            z_dim = c["img_fc_dim"]
        else:
            img_head, z_dim = nn.Identity(), feat_dim
        coord_head = nn.Sequential(
            nn.Linear(coord_dim(c["coord_encoding"]), c["coord_hidden"]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(c["dropout"]),
            nn.Linear(c["coord_hidden"], z_dim),
        )
        alpha = nn.Parameter(torch.tensor(float(c["alpha_init"]))) if c["learn_alpha"] else None
        return BiasFieldNet(backbone, img_head, coord_head, nn.Linear(z_dim, c["num_outputs"]), alpha,
                            float(c["alpha_init"]), c["coord_encoding"], c["coord_norm"], c["unit_norm"])
