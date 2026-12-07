"""CoordConv: coordinates as constant extra input channels to a ResNet.

The (lat, lon) encoding (``encode_coords``) is broadcast to full-resolution
planes and concatenated with RGB; ``conv1`` is widened to accept them, its new
channels initialized to the mean RGB kernel (``firstconv_init="avg"``) or zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.registries import ModelRegistry
from .base import CoordRegressor, coord_dim, encode_coords, resnet_backbone


def widen_first_conv(resnet: nn.Module, extra_in: int, init_mode: str = "avg") -> None:
    """Replace ``resnet.conv1`` with one taking ``3 + extra_in`` channels (RGB weights copied)."""
    old: nn.Conv2d = resnet.conv1
    new = nn.Conv2d(old.in_channels + extra_in, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, dilation=old.dilation, groups=old.groups,
                    bias=old.bias is not None, padding_mode=old.padding_mode)
    with torch.no_grad():
        new.weight[:, :old.in_channels] = old.weight
        if init_mode == "avg":
            new.weight[:, old.in_channels:] = old.weight.mean(dim=1, keepdim=True)
        else:
            new.weight[:, old.in_channels:] = 0.0
        if old.bias is not None:
            new.bias.copy_(old.bias)
    resnet.conv1 = new


class CoordConvNet(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module, encoding: str, norm: str):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.encoding = encoding
        self.norm = norm

    def forward(self, image: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, _, H, W = image.shape
        feats = encode_coords(coords, self.encoding, self.norm)
        planes = feats.view(B, -1, 1, 1).expand(B, feats.size(1), H, W)
        return self.head(self.backbone(torch.cat([image, planes], dim=1)))


@ModelRegistry.register("coordConv")
class CoordConvRegressor(CoordRegressor):
    DEFAULTS = {
        "num_outputs": 1,
        "backbone": "resnet18",
        "pretrained": True,
        "coord_encoding": "raw",    # raw | sincos
        "coord_norm": "global",     # global | none
        "firstconv_init": "avg",    # avg | zeros
        "dropout": 0.0,
        "img_fc_dim": None,
    }

    def build_net(self) -> nn.Module:
        c = self.cfg
        backbone, feat_dim = resnet_backbone(c["backbone"], c["pretrained"])
        widen_first_conv(backbone, coord_dim(c["coord_encoding"]), c["firstconv_init"])
        if c["img_fc_dim"] is not None:
            head = nn.Sequential(nn.Linear(feat_dim, c["img_fc_dim"]), nn.ReLU(inplace=True),
                                 nn.Dropout(c["dropout"]), nn.Linear(c["img_fc_dim"], c["num_outputs"]))
        else:
            head = nn.Linear(feat_dim, c["num_outputs"])
        return CoordConvNet(backbone, head, c["coord_encoding"], c["coord_norm"])
