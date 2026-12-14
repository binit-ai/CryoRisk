"""PyTorch Dataset for multi-sensor glacier boundary segmentation with geospatial augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from cryorisk.ingestion.preprocessing import normalize_multimodal_stack, select_modality_channels


class GlacierSegmentationDataset(Dataset):
    """Loads .npz multimodal tiles (S2 + S1 + DEM) and binary glacier masks."""

    def __init__(
        self,
        split_dir: str | Path,
        modality: Literal["s2_only", "s2_s1", "s2_s1_dem"] = "s2_s1_dem",
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.modality = modality
        self.augment = augment
        self.files = sorted(self.split_dir.glob("*.npz"))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = np.load(self.files[idx])
        raw_stack = data["image"].astype(np.float32)
        mask = (data["mask"] > 0).astype(np.float32)

        norm_stack = normalize_multimodal_stack(raw_stack)
        x = select_modality_channels(norm_stack, self.modality)

        if self.augment:
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if self.rng.random() < 0.5:
                x = np.flip(x, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            k = int(self.rng.integers(0, 4))
            if k > 0:
                x = np.rot90(x, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
            # Mild radiometric jitter on optical/SAR channels
            jitter = self.rng.normal(0.0, 0.015, size=(x.shape[0], 1, 1)).astype(np.float32)
            x = np.clip(x + jitter, 0.0, 1.0)

        x_tensor = torch.from_numpy(np.ascontiguousarray(x))
        y_tensor = torch.from_numpy(np.ascontiguousarray(mask[None, ...]))
        return x_tensor, y_tensor
