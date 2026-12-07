"""Image + coordinate + label datasets read from two JSON files.

``<prefix>_ys.json``:     ``{image_key: label}``
``<prefix>_coords.json``: ``{image_key: [lon, lat]}``

An image key is the image's path, absolute or relative to ``data_root``. An
instance is every key present in both files; keys in only one file are ignored.
Items are sorted by key, and ``JSONGeoAdapter`` splits them 80/10/10 with a
fixed seed, so the split is the same on every run.
"""
from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ..core.base_dataset import BaseDatasetAdapter

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _ensure_rgb(path: str) -> Image.Image:
    img = Image.open(path)
    return img if img.mode == "RGB" else img.convert("RGB")


def resolve_json_paths(data_root: str, prefix: str) -> Tuple[str, str]:
    """Paths of ``<prefix>_ys.json`` and ``<prefix>_coords.json`` in ``data_root``."""
    ys = os.path.join(data_root, f"{prefix}_ys.json")
    coords = os.path.join(data_root, f"{prefix}_coords.json")
    missing = [p for p in (ys, coords) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")
    return ys, coords


def build_transform(img_size: Tuple[int, int], normalize: bool, augment: bool,
                    use_random_resized_crop: bool = False) -> transforms.Compose:
    """Training augmentation (``augment=True``) or the deterministic eval pipeline."""
    if augment:
        resize = (transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1))
                  if use_random_resized_crop else transforms.Resize(img_size))
        tf = [
            resize,
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
            transforms.ToTensor(),
        ]
        if normalize:
            tf.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        tf.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.08), ratio=(0.3, 3.3)))
    else:
        tf = [transforms.Resize(img_size), transforms.ToTensor()]
        if normalize:
            tf.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(tf)


class SimbaJSONDataset(Dataset):
    """One item per image key in both JSONs.

    Each item is ``{"image": [3, H, W], "coords": [lat, lon], "label": scalar,
    "image_name": path}``. ``coords`` is returned as (lat, lon) although the
    JSON stores [lon, lat].

    ``train`` and ``augment`` must both be True for augmentation. With
    ``validate=True`` the items are restricted to ``<ckpt_dir>/test_indices.txt``.

    Note: construction calls ``random.seed(seed)`` and ``torch.manual_seed(seed)``.
    Training builds its datasets before the model, so this also fixes the
    model's weight initialization; keep it to reproduce earlier runs.
    """

    def __init__(
        self,
        root_dir: str,
        ys_path: str,
        coords_path: str,
        split_indices: Optional[List[int]] = None,
        img_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        seed: int = 1337,
        train: bool = True,
        augment: bool = True,
        use_random_resized_crop: bool = False,
        validate: bool = False,
        ckpt_dir: Optional[str] = None,
    ):
        super().__init__()
        self.root = root_dir
        self.ys = _load_json(ys_path)
        self.coords = _load_json(coords_path)
        self.items = sorted(set(self.ys) & set(self.coords))

        if not self.items:
            raise ValueError(
                f"No image key is in both {ys_path} ({len(self.ys)} keys) and {coords_path} "
                f"({len(self.coords)} keys). Examples: {next(iter(self.ys), 'EMPTY')!r}, "
                f"{next(iter(self.coords), 'EMPTY')!r}")
        if validate:
            with open(os.path.join(ckpt_dir, "test_indices.txt"), "r") as f:
                self.items = sorted(set(self.items) & set(f.read().splitlines()))

        self.tf = build_transform(img_size, normalize, augment=train and augment,
                                  use_random_resized_crop=use_random_resized_crop)

        if split_indices is not None:
            self.items = [self.items[i] for i in split_indices]

        random.seed(seed)
        torch.manual_seed(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel = self.items[idx]
        img_path = rel if os.path.isabs(rel) else os.path.join(self.root, rel)
        lon, lat = self.coords[rel]
        try:
            y = float(self.ys[rel])
        except (TypeError, ValueError):
            raise ValueError(f"Label for {rel} must be a number, got {self.ys[rel]!r}") from None
        return {
            "image": self.tf(_ensure_rgb(img_path)),
            "coords": torch.tensor([float(lat), float(lon)], dtype=torch.float32),
            "label": torch.tensor(y, dtype=torch.float32),
            "image_name": img_path,
        }


class JSONGeoAdapter(BaseDatasetAdapter):
    """Train/val/test loaders from a seeded 80/10/10 split of ``SimbaJSONDataset``.

    Writes ``val_indices.txt`` and ``test_indices.txt`` (image keys) to ``ckpt_dir``;
    ``validate`` and ``explain`` read them later. All three splits use the
    training transform (augmented); checkpoint selection on augmented validation
    images is kept so new models are selected the same way as the existing ones.
    """

    def __init__(
        self,
        root_dir: str,
        ys_path: str,
        coords_path: str,
        ckpt_dir: str,
        batch_size: int = 16,
        img_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        shuffle_train: bool = True,
        num_workers: int = 0,
        seed: int = 1337,
    ):
        def make(indices):
            return SimbaJSONDataset(root_dir, ys_path, coords_path, split_indices=indices,
                                    img_size=img_size, normalize=normalize, seed=seed)

        n = len(make(None))
        idxs = list(range(n))
        random.Random(seed).shuffle(idxs)
        n_train, n_val = int(split[0] * n), int(split[1] * n)
        self._train = make(idxs[:n_train])
        self._val = make(idxs[n_train:n_train + n_val])
        self._test = make(idxs[n_train + n_val:])

        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(ckpt_dir, "val_indices.txt"), "w") as f:
            f.write("\n".join(map(str, self._val.items)))
        with open(os.path.join(ckpt_dir, "test_indices.txt"), "w") as f:
            f.write("\n".join(map(str, self._test.items)))

        self.bs = batch_size
        self.shuffle_train = shuffle_train
        self.num_workers = num_workers

    def train_loader(self) -> DataLoader:
        return DataLoader(self._train, batch_size=self.bs, shuffle=self.shuffle_train, num_workers=self.num_workers)

    def val_loader(self) -> DataLoader:
        return DataLoader(self._val, batch_size=self.bs, shuffle=False, num_workers=self.num_workers)

    def test_loader(self) -> DataLoader:
        return DataLoader(self._test, batch_size=self.bs, shuffle=False, num_workers=self.num_workers)

    @property
    def spatial_crs(self) -> str:
        return "EPSG:4326"
