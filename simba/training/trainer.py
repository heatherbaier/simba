"""Training loop: Adam, L1 loss, checkpoint whenever validation loss improves.

Each improvement saves ``<ckpt_dir>/model_epoch<N>.torch``, so the highest
epoch number is the best checkpoint (``highest_epoch`` relies on this).
Per-epoch losses are appended to ``<ckpt_dir>/records.txt``.
"""
import os
from dataclasses import dataclass

import torch
import tqdm

from ..core.base_dataset import BaseDatasetAdapter
from ..core.base_model import BaseModelWrapper


@dataclass
class TrainConfig:
    epochs: int = 3
    lr: float = 1e-5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir: str = "artifacts/checkpoints"


class Trainer:
    def __init__(self, model_wrapper: BaseModelWrapper, dataset_adapter: BaseDatasetAdapter, cfg: TrainConfig,
                 model_name: str, batch_size: int):
        """``batch_size`` is the effective batch size; for GeoConv the loader runs at batch 1
        and gradients are accumulated over ``batch_size`` steps."""
        self.mw = model_wrapper
        self.ds = dataset_adapter
        self.cfg = cfg
        self.net = self.mw.build().to(cfg.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.model_name = model_name
        self.batch_size = batch_size

    def _log(self, text: str) -> None:
        with open(os.path.join(self.cfg.ckpt_dir, "records.txt"), "a") as f:
            f.write(text)

    def _to_device(self, batch):
        return {k: (v.to(self.cfg.device) if hasattr(v, "to") else v) for k, v in batch.items()}

    def fit(self) -> None:
        os.makedirs(self.cfg.ckpt_dir, exist_ok=True)
        best_loss = float("inf")
        for ep in range(self.cfg.epochs):
            self._log(f"Epoch {ep}/{self.cfg.epochs - 1}\n----------\n")

            # Training
            self.net.train()
            train_loader = self.ds.train_loader()
            running_train = 0.0
            pbar = tqdm.tqdm(train_loader, desc=f"epoch {ep + 1}/{self.cfg.epochs}")
            for c, batch in enumerate(pbar):
                batch = self._to_device(batch)
                loss = self.mw.compute_loss(self.mw.forward(batch), batch)
                loss.backward()
                # GeoConv runs at batch 1: step once every `batch_size` samples.
                if self.model_name != "geoconv" or (c % self.batch_size == 0 and c != 0):
                    self.opt.step()
                    self.opt.zero_grad(set_to_none=True)
                pbar.set_postfix(loss=float(loss))
                running_train += loss.item()

            # Validation
            self.net.eval()
            val_loader = self.ds.val_loader()
            running_val = 0.0
            with torch.no_grad():
                for batch in tqdm.tqdm(val_loader, desc=f"val {ep + 1}/{self.cfg.epochs}"):
                    batch = self._to_device(batch)
                    running_val += self.mw.compute_loss(self.mw.forward(batch), batch).item()

            train_loss = running_train / len(train_loader)
            val_loss = running_val / len(val_loader)
            self._log(f"Training Loss: {train_loss:.4f}\nValidation Loss: {val_loss:.4f}\n")

            if val_loss < best_loss:
                best_loss = val_loss
                self.mw.save(os.path.join(self.cfg.ckpt_dir, f"model_epoch{ep}.torch"))

        print(f"Checkpoints in {self.cfg.ckpt_dir}")
