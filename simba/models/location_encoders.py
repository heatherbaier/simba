"""Location encoders: spherical harmonics and the pretrained SatCLIP location encoder.

SatCLIP (Klemmer et al. 2025, "SatCLIP: Global, General-Purpose Location
Embeddings with Satellite Imagery") encodes (lon, lat) as real spherical
harmonics up to degree L (L^2 features) followed by a SIREN network. Only that
location encoder is used here; SatCLIP's image encoder is not.

The two pieces are re-implemented from github.com/microsoft/satclip (MIT
licence; vendored from commit f02e1cddd49a4322b3667cfc6a936f766cde6456) so the
repo, PyTorch Lightning and einops are not dependencies:

* ``spherical_harmonics`` computes the same functions as SatCLIP's
  ``SphericalHarmonics`` in either of its conventions ("analytic", the
  default its checkpoints were trained with, or "closed-form"), vectorized so
  it costs O(L^2) cheap tensor ops instead of O(L^3). Checked against both
  SatCLIP implementations (commit above): the closed form agrees to 1e-14 at
  L = 10 and 40; the analytic one agrees to 1e-12 at L = 10, and at L = 40 to
  3e-9 over the Philippines and West Africa. Larger gaps (up to ~0.5) appear
  only at high degree near the poles, where SatCLIP's expanded polynomials
  lose floating-point precision and the recurrence used here does not.
  ``tests/test_vit.py`` keeps a check against the closed-form formula.
* ``SirenNet`` matches SatCLIP's ``SirenNet`` parameter names, so checkpoint
  weights load unchanged.

Coordinates: everything in SIMBA passes ``(lat, lon)``; SatCLIP takes
``(lon, lat)``. ``SatCLIPLocationEncoder.forward`` takes ``(lat, lon)`` and
swaps internally. SatCLIP runs in float64; outputs are cast to float32.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Released checkpoints (huggingface.co/microsoft/SatCLIP-ViT16-L10, -L40).
SATCLIP_HF = {
    10: ("microsoft/SatCLIP-ViT16-L10", "satclip-vit16-l10.ckpt"),
    40: ("microsoft/SatCLIP-ViT16-L40", "satclip-vit16-l40.ckpt"),
}


# ---------------------------------------------------------------------------
# Spherical harmonics
# ---------------------------------------------------------------------------

def spherical_harmonics(lonlat: torch.Tensor, L: int, calculation: str = "analytic") -> torch.Tensor:
    """Real spherical harmonics of degree 0..L-1 at ``lonlat`` [B, 2] (degrees) -> [B, L^2].

    Same angles and feature order as SatCLIP: phi = lon + 180, theta = lat + 90
    (in radians), features ordered by l, then m = -l..l.

    SatCLIP's two implementations differ by convention, so ``calculation`` picks one:

    * ``"closed-form"``: orthonormal, with the Condon-Shortley phase (-1)^m.
    * ``"analytic"`` (SatCLIP's default; the loader reads each checkpoint's own setting):
      no (-1)^m phase, and the m = 0 terms are multiplied by pi.
    """
    if calculation not in ("analytic", "closed-form"):
        raise ValueError("calculation must be 'analytic' or 'closed-form'")
    analytic = calculation == "analytic"
    phi = torch.deg2rad(lonlat[:, 0] + 180)
    theta = torch.deg2rad(lonlat[:, 1] + 90)
    x = torch.cos(theta)
    somx2 = torch.sqrt((1 - x) * (1 + x))
    dt, dev = lonlat.dtype, lonlat.device

    # P[l][:, m] = associated Legendre P_l^m(x) for m <= l (Condon-Shortley phase), built by
    # the standard recurrences, vectorized over m.
    ms = torch.arange(L, device=dev, dtype=dt)
    double_fact = torch.cumprod(torch.cat([torch.ones(1, device=dev, dtype=dt), -(2 * ms[1:] - 1)]), 0)
    pmm = double_fact * somx2[:, None] ** ms                       # P_m^m, [B, L]
    P = []
    for l in range(L):
        row = torch.zeros_like(pmm)
        row[:, l] = pmm[:, l]
        if l >= 1:
            row[:, l - 1] = x * (2 * (l - 1) + 1) * pmm[:, l - 1]
        if l >= 2:
            m = ms[: l - 1]
            row[:, : l - 1] = ((2 * l - 1) * x[:, None] * P[l - 1][:, : l - 1]
                               - (l + m - 1) * P[l - 2][:, : l - 1]) / (l - m)
        P.append(row)

    cos_m = torch.cos(ms * phi[:, None])
    sin_m = torch.sin(ms * phi[:, None])
    feats = []
    for l in range(L):
        for m in range(-l, l + 1):
            a = abs(m)
            norm = math.sqrt((2 * l + 1) * math.factorial(l - a) / (4 * math.pi * math.factorial(l + a)))
            if analytic:
                norm *= math.pi if m == 0 else (-1) ** a
            if m == 0:
                feats.append(norm * P[l][:, 0])
            elif m > 0:
                feats.append(math.sqrt(2) * norm * cos_m[:, a] * P[l][:, a])
            else:
                feats.append(math.sqrt(2) * norm * sin_m[:, a] * P[l][:, a])
    return torch.stack(feats, dim=-1)


class SphericalHarmonicsEncoder(nn.Module):
    """Fixed (unlearned) spherical-harmonic features of ``(lat, lon)``: [B, 2] -> [B, L^2] float32."""

    def __init__(self, L: int, calculation: str = "analytic"):
        super().__init__()
        self.L = L
        self.calculation = calculation
        self.out_dim = L * L

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        lonlat = coords.flip(-1).double()
        return spherical_harmonics(lonlat, self.L, self.calculation).float()


# ---------------------------------------------------------------------------
# SIREN (parameter names match SatCLIP so checkpoints load as-is)
# ---------------------------------------------------------------------------

class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class Siren(nn.Module):
    def __init__(self, dim_in, dim_out, w0=1.0, c=6.0, is_first=False, activation=None, dropout=False):
        super().__init__()
        self.dropout = dropout
        w_std = (1 / dim_in) if is_first else (math.sqrt(c / dim_in) / w0)
        self.weight = nn.Parameter(torch.empty(dim_out, dim_in).uniform_(-w_std, w_std))
        self.bias = nn.Parameter(torch.empty(dim_out).uniform_(-w_std, w_std))
        self.activation = Sine(w0) if activation is None else activation

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.dropout:
            out = F.dropout(out, training=self.training)
        return self.activation(out)


class SirenNet(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers, w0=1.0, w0_initial=30.0):
        super().__init__()
        self.layers = nn.ModuleList([
            Siren(dim_in if i == 0 else dim_hidden, dim_hidden, w0=w0_initial if i == 0 else w0,
                  is_first=i == 0, dropout=True)
            for i in range(num_layers)
        ])
        self.last_layer = Siren(dim_hidden, dim_out, w0=w0, activation=nn.Identity(), dropout=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.last_layer(x)


# ---------------------------------------------------------------------------
# SatCLIP location encoder (always frozen)
# ---------------------------------------------------------------------------

class SatCLIPLocationEncoder(nn.Module):
    """Frozen SatCLIP location encoder: ``(lat, lon)`` [B, 2] -> [B, embed_dim] float32.

    Weights are frozen and the module stays in eval mode even when its parent is put in
    train mode (SatCLIP's SIREN has dropout, which must stay off).
    """

    def __init__(self, legendre_polys: int, capacity: int = 256, num_hidden_layers: int = 2,
                 embed_dim: int = 256, harmonics_calculation: str = "analytic"):
        super().__init__()
        self.L = legendre_polys
        self.calculation = harmonics_calculation
        self.out_dim = embed_dim
        self.nnet = SirenNet(legendre_polys ** 2, capacity, embed_dim, num_hidden_layers).double()
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        lonlat = coords.flip(-1).double()
        return self.nnet(spherical_harmonics(lonlat, self.L, self.calculation)).float()


SATCLIP_ARCH_KEYS = ("legendre_polys", "capacity", "num_hidden_layers", "embed_dim")
SATCLIP_DEFAULTS = {"harmonics_calculation": "analytic"}  # SatCLIPLightningModule's default


def read_satclip_checkpoint(path: str) -> tuple[Dict[str, int], Dict[str, torch.Tensor]]:
    """Return ``(arch, nnet_state_dict)`` from a released SatCLIP Lightning checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    if hp.get("le_type") != "sphericalharmonics" or hp.get("pe_type") != "siren":
        raise ValueError(f"{path}: expected a spherical-harmonics + SIREN SatCLIP checkpoint, "
                         f"got le_type={hp.get('le_type')!r}, pe_type={hp.get('pe_type')!r}")
    arch = {k: int(hp[k]) for k in SATCLIP_ARCH_KEYS}
    arch["harmonics_calculation"] = hp.get("harmonics_calculation", SATCLIP_DEFAULTS["harmonics_calculation"])
    prefix = "model.location.nnet."
    sd = {k[len(prefix):]: v for k, v in ckpt["state_dict"].items() if k.startswith(prefix)}
    if not sd:
        raise ValueError(f"{path}: no '{prefix}*' weights found")
    return arch, sd


def satclip_checkpoint_path(legendre_polys: int, path: Optional[str] = None) -> str:
    """Local path to a SatCLIP checkpoint: ``path`` if given, else download from Hugging Face."""
    if path:
        return path
    if legendre_polys not in SATCLIP_HF:
        raise ValueError(f"No released SatCLIP-ViT16 checkpoint for L={legendre_polys}; pass satclip_ckpt")
    from huggingface_hub import hf_hub_download
    repo, fname = SATCLIP_HF[legendre_polys]
    return hf_hub_download(repo, fname)
