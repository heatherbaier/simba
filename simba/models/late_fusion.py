"""LateFusion (paper) / ``r18_wc`` (CLI): image and coordinates fused before the last layer.

    z_img   = ResNet(image)                     [B, D]
    z_coord = MLP(lat, lon)                     [B, coord_proj_dim]
    y       = Linear([z_img, z_coord])

Coordinates enter the MLP as raw degrees (no normalization), as in the trained checkpoints.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.registries import ModelRegistry
from .base import CoordRegressor, resnet_backbone


class LateFusionNet(nn.Module):
    def __init__(self, backbone: nn.Module, coord_head: nn.Module, img_head: nn.Module, final: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.coord_head = coord_head
        self.img_head = img_head
        self.final = final

    def forward(self, image: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        z_img = self.img_head(self.backbone(image))
        z_coord = self.coord_head(coords)
        return self.final(torch.cat([z_img, z_coord], dim=1))


@ModelRegistry.register("r18_wc")
class LateFusionRegressor(CoordRegressor):
    DEFAULTS = {
        "num_outputs": 1,
        "backbone": "resnet18",
        "coord_proj_dim": 32,
        "pretrained": True,
        "dropout": 0.1,
        "img_fc_dim": None,   # optional bottleneck on image features
    }

    def build_net(self) -> nn.Module:
        c = self.cfg
        backbone, feat_dim = resnet_backbone(c["backbone"], c["pretrained"])
        coord_head = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(inplace=True),
            nn.Linear(64, c["coord_proj_dim"]), nn.ReLU(inplace=True),
            nn.Dropout(c["dropout"]),
        )
        if c["img_fc_dim"] is not None:
            img_head = nn.Sequential(nn.Linear(feat_dim, c["img_fc_dim"]), nn.ReLU(inplace=True), nn.Dropout(c["dropout"]))
            fused = c["img_fc_dim"] + c["coord_proj_dim"]
        else:
            img_head = nn.Identity()
            fused = feat_dim + c["coord_proj_dim"]
        return LateFusionNet(backbone, coord_head, img_head, nn.Linear(fused, c["num_outputs"]))
