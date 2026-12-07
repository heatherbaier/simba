"""Vision Transformer models: where the coordinate enters a pretrained ViT.

Both models use the same timm ViT backbone, input size (224, as for the CNNs) and
location encoder (frozen SatCLIP, by default L = 40), so they differ only in
where the location embedding enters:

* ``ViTSatCLIPLateFusion`` (``vit_satclip_l10`` / ``vit_satclip_l40``): at the head.

      z_img = ViT(image)[CLS]                          [B, 384]
      z_loc = SatCLIP(lat, lon)          (frozen)      [B, 256]
      y     = MLP([LN(z_img), LN(z_loc)])

* ``ViTCoordToken`` (``vit_coordtoken``): inside the transformer, as an extra token.

      LOC   = MLP(z_loc) + p_loc                       [B, 1, 384]
      y     = MLP(LN(ViT([CLS, LOC, patches])[CLS]))

  Every patch can attend to LOC in every layer. ``p_loc`` is a learned position
  embedding initialized from the CLS position embedding.

Images arrive ImageNet-normalized (as for the CNNs); each model converts them to
the normalization its timm weights were trained with. The ViT is fine-tuned; the
SatCLIP encoder stays frozen.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..core.registries import ModelRegistry
from ..data.adapters import IMAGENET_MEAN, IMAGENET_STD
from .base import CoordRegressor
from .location_encoders import (
    SatCLIPLocationEncoder, SphericalHarmonicsEncoder, read_satclip_checkpoint, satclip_checkpoint_path,
)


class Renormalize(nn.Module):
    """ImageNet-normalized input -> the normalization a timm model expects."""

    def __init__(self, mean, std):
        super().__init__()
        shape = (1, 3, 1, 1)
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN).view(shape), persistent=False)
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD).view(shape), persistent=False)
        self.register_buffer("out_mean", torch.tensor(mean).view(shape), persistent=False)
        self.register_buffer("out_std", torch.tensor(std).view(shape), persistent=False)

    def forward(self, x):
        return (x * self.in_std + self.in_mean - self.out_mean) / self.out_std


def vit_backbone(name: str, pretrained: bool):
    """timm ViT without a classifier, plus the input renormalization for its weights."""
    import timm

    vit = timm.create_model(name, pretrained=pretrained, num_classes=0)
    if getattr(vit, "global_pool", None) != "token" or vit.num_prefix_tokens != 1:
        raise ValueError(f"{name}: expected a ViT with one CLS token and global_pool='token'")
    cfg = vit.pretrained_cfg
    return vit, Renormalize(cfg["mean"], cfg["std"])


def regression_head(dim: int, hidden: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


def satclip_encoder(cfg: dict) -> SatCLIPLocationEncoder:
    """Build the frozen SatCLIP encoder; when ``cfg['pretrained']``, load the released weights.

    The architecture read from the checkpoint is written back into ``cfg`` so that saved
    model checkpoints rebuild the same encoder without the SatCLIP file.
    """
    if cfg["pretrained"]:
        arch, sd = read_satclip_checkpoint(satclip_checkpoint_path(cfg["legendre_polys"], cfg["satclip_ckpt"]))
        for k, v in arch.items():
            if k == "legendre_polys" and v != cfg[k]:
                raise ValueError(f"SatCLIP checkpoint has L={v}, model expects L={cfg[k]}")
            cfg[k] = v
        enc = SatCLIPLocationEncoder(**{k: cfg[k] for k in arch})
        enc.nnet.load_state_dict({k: v.double() for k, v in sd.items()}, strict=True)
        return enc
    return SatCLIPLocationEncoder(cfg["legendre_polys"], cfg["capacity"], cfg["num_hidden_layers"],
                                  cfg["embed_dim"], cfg["harmonics_calculation"])


SATCLIP_DEFAULTS = {
    "satclip_ckpt": None,          # local .ckpt; None downloads it from Hugging Face
    "capacity": 256,               # SIREN width   } read from the SatCLIP
    "num_hidden_layers": 2,        # SIREN depth   } checkpoint when pretrained;
    "embed_dim": 256,              # output dim    } these are the released values
    "harmonics_calculation": "analytic",
}


# ---------------------------------------------------------------------------
# Late fusion
# ---------------------------------------------------------------------------

class ViTSatCLIPLateFusionNet(nn.Module):
    def __init__(self, backbone, renorm, loc_encoder, head_hidden, dropout):
        super().__init__()
        self.backbone = backbone
        self.renorm = renorm
        self.loc_encoder = loc_encoder
        self.img_norm = nn.LayerNorm(backbone.embed_dim)
        self.loc_norm = nn.LayerNorm(loc_encoder.out_dim)
        self.head = regression_head(backbone.embed_dim + loc_encoder.out_dim, head_hidden, dropout)

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Image embedding; SIMBA computes it once per instance and reuses it (see variogram.py)."""
        return self.img_norm(self.backbone(self.renorm(image)))

    def predict_from_embeddings(self, z_img: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        z_loc = self.loc_norm(self.loc_encoder(coords))
        return self.head(torch.cat([z_img, z_loc], dim=1))

    def forward(self, image: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return self.predict_from_embeddings(self.encode_image(image), coords)


class _ViTSatCLIPLateFusion(CoordRegressor):
    DEFAULTS = {
        "backbone": "vit_small_patch16_224",
        "pretrained": True,         # ImageNet ViT weights and SatCLIP weights
        "legendre_polys": None,     # set by the registered variants
        "head_hidden": 256,
        "dropout": 0.1,
        **SATCLIP_DEFAULTS,
    }

    def build_net(self) -> nn.Module:
        c = self.cfg
        backbone, renorm = vit_backbone(c["backbone"], c["pretrained"])
        return ViTSatCLIPLateFusionNet(backbone, renorm, satclip_encoder(c), c["head_hidden"], c["dropout"])


@ModelRegistry.register("vit_satclip_l10")
class ViTSatCLIPL10(_ViTSatCLIPLateFusion):
    DEFAULTS = {**_ViTSatCLIPLateFusion.DEFAULTS, "legendre_polys": 10}


@ModelRegistry.register("vit_satclip_l40")
class ViTSatCLIPL40(_ViTSatCLIPLateFusion):
    DEFAULTS = {**_ViTSatCLIPLateFusion.DEFAULTS, "legendre_polys": 40}


# ---------------------------------------------------------------------------
# Coordinate token
# ---------------------------------------------------------------------------

class ViTCoordTokenNet(nn.Module):
    def __init__(self, backbone, renorm, loc_encoder, head_hidden, dropout):
        super().__init__()
        self.backbone = backbone
        self.renorm = renorm
        self.loc_encoder = loc_encoder
        d = backbone.embed_dim
        self.loc_proj = nn.Sequential(nn.Linear(loc_encoder.out_dim, d), nn.GELU(), nn.Linear(d, d))
        self.loc_pos = nn.Parameter(backbone.pos_embed[:, :1].detach().clone())
        self.head = nn.Sequential(nn.LayerNorm(d), regression_head(d, head_hidden, dropout))

    def forward(self, image: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        vit = self.backbone
        x = vit.patch_embed(self.renorm(image))
        x = vit._pos_embed(x)                                   # [CLS, patches] + position embeddings
        loc = self.loc_proj(self.loc_encoder(coords)).unsqueeze(1) + self.loc_pos
        x = torch.cat([x[:, :1], loc, x[:, 1:]], dim=1)          # [CLS, LOC, patches]
        x = vit.norm_pre(vit.patch_drop(x))
        x = vit.norm(vit.blocks(x))
        return self.head(x[:, 0])


@ModelRegistry.register("vit_coordtoken")
class ViTCoordToken(CoordRegressor):
    DEFAULTS = {
        "backbone": "vit_small_patch16_224",
        "pretrained": True,
        "coord_encoder": "satclip",   # "satclip" (frozen, as in vit_satclip_*) or "sh" (fixed harmonics)
        "legendre_polys": 40,         # SatCLIP L, or the harmonics degree for "sh"
        "head_hidden": 256,
        "dropout": 0.1,
        **SATCLIP_DEFAULTS,
    }

    def build_net(self) -> nn.Module:
        c = self.cfg
        backbone, renorm = vit_backbone(c["backbone"], c["pretrained"])
        if c["coord_encoder"] == "satclip":
            enc = satclip_encoder(c)
        elif c["coord_encoder"] == "sh":
            enc = SphericalHarmonicsEncoder(c["legendre_polys"], c["harmonics_calculation"])
        else:
            raise ValueError("coord_encoder must be 'satclip' or 'sh'")
        return ViTCoordTokenNet(backbone, renorm, enc, c["head_hidden"], c["dropout"])
