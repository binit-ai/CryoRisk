"""Training loop and sensor-modality ablation runner for DeepLabV3+ glacier segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.preprocessing import MODALITY_CHANNELS
from cryorisk.segmentation.dataset import GlacierSegmentationDataset
from cryorisk.segmentation.model import DiceBCELoss, build_deeplabv3plus, compute_binary_metrics


@dataclass(slots=True)
class TrainResult:
    """Summary of a completed DeepLabV3+ training run."""

    modality: str
    checkpoint_path: Path
    best_val_iou: float
    best_val_dice: float
    history: list[dict[str, float]]


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_deeplabv3plus(
    seg_dataset_dir: str | Path,
    config: CryoRiskConfig,
    modality: Literal["s2_only", "s2_s1", "s2_s1_dem"] | None = None,
    checkpoint_path: str | Path | None = None,
    epochs: int | None = None,
) -> TrainResult:
    """Fine-tune DeepLabV3+ on multimodal glacier tiles and save the best checkpoint."""
    seg_dir = Path(seg_dataset_dir)
    chosen_modality = modality or config.segmentation.modality
    num_epochs = epochs if epochs is not None else config.segmentation.epochs
    ckpt_path = Path(checkpoint_path or config.segmentation.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = GlacierSegmentationDataset(seg_dir / "train", modality=chosen_modality, augment=True)
    val_dir = seg_dir / "val"
    val_ds = GlacierSegmentationDataset(val_dir, modality=chosen_modality, augment=False)
    if len(val_ds) == 0:
        val_ds = GlacierSegmentationDataset(seg_dir / "train", modality=chosen_modality, augment=False)

    if len(train_ds) == 0:
        raise RuntimeError(f"No segmentation training tiles found in {seg_dir / 'train'}.")

    # DeepLabV3+ ASPP BatchNorm requires batch size >= 2 during training
    effective_bs = min(max(2, config.segmentation.batch_size), len(train_ds))
    drop_last = len(train_ds) > effective_bs and (len(train_ds) % effective_bs == 1)

    train_loader = DataLoader(train_ds, batch_size=effective_bs, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=min(effective_bs, len(val_ds)), shuffle=False)

    in_channels = len(MODALITY_CHANNELS[chosen_modality])
    device = _select_device()
    model = build_deeplabv3plus(
        in_channels=in_channels,
        encoder_name=config.segmentation.encoder_name,
        encoder_weights=config.segmentation.encoder_weights,
    ).to(device)

    criterion = DiceBCELoss(
        dice_weight=config.segmentation.dice_weight,
        bce_weight=config.segmentation.bce_weight,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.segmentation.learning_rate,
        weight_decay=config.segmentation.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs))

    best_iou = -1.0
    best_dice = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            if x.shape[0] < 2:
                # Duplicate single-sample tail batch to satisfy ASPP BatchNorm2d
                x = torch.cat([x, x], dim=0)
                y = torch.cat([y, y], dim=0)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        # Validation pass
        model.eval()
        val_losses = []
        val_ious = []
        val_dices = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_losses.append(float(loss.item()))
                metrics = compute_binary_metrics(
                    torch.sigmoid(logits), y, threshold=config.segmentation.threshold
                )
                val_ious.append(metrics["iou"])
                val_dices.append(metrics["dice"])

        mean_val_iou = float(np.mean(val_ious))
        mean_val_dice = float(np.mean(val_dices))
        record = {
            "epoch": float(epoch),
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_iou": mean_val_iou,
            "val_dice": mean_val_dice,
        }
        history.append(record)

        if mean_val_iou >= best_iou:
            best_iou = mean_val_iou
            best_dice = mean_val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "modality": chosen_modality,
                    "in_channels": in_channels,
                    "encoder_name": config.segmentation.encoder_name,
                    "val_iou": best_iou,
                    "val_dice": best_dice,
                },
                ckpt_path,
            )

    return TrainResult(
        modality=chosen_modality,
        checkpoint_path=ckpt_path,
        best_val_iou=best_iou,
        best_val_dice=best_dice,
        history=history,
    )


def run_modality_ablation(
    seg_dataset_dir: str | Path,
    output_dir: str | Path,
    config: CryoRiskConfig,
    epochs: int = 3,
) -> list[dict[str, float | str]]:
    """Run NDSI baseline vs. S2-only vs. S2+S1 vs. S2+S1+DEM DeepLabV3+ ablation study."""
    seg_dir = Path(seg_dataset_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, float | str]] = []

    # 1. Optical NDSI-only threshold baseline (highlights debris-covered ice limitation)
    eval_split = seg_dir / ("val" if any((seg_dir / "val").glob("*.npz")) else "train")
    ndsi_ious, ndsi_dices = [], []
    for fpath in sorted(eval_split.glob("*.npz")):
        d = np.load(fpath)
        ndsi = d["image"][6]
        gt = d["mask"] > 0
        pred = ndsi >= config.labeling.ndsi_glacier_threshold
        m = compute_binary_metrics(pred.astype(np.float32), gt.astype(np.float32))
        ndsi_ious.append(m["iou"])
        ndsi_dices.append(m["dice"])
    results.append(
        {
            "model": "NDSI_Threshold_Baseline",
            "modality": "ndsi_only",
            "val_iou": float(np.mean(ndsi_ious)) if ndsi_ious else 0.0,
            "val_dice": float(np.mean(ndsi_dices)) if ndsi_dices else 0.0,
        }
    )

    # 2. DeepLabV3+ across progressively richer sensor stacks
    for mod in ("s2_only", "s2_s1", "s2_s1_dem"):
        ckpt = out_dir / f"deeplabv3plus_{mod}.pt"
        res = train_deeplabv3plus(
            seg_dataset_dir=seg_dir,
            config=config,
            modality=mod,
            checkpoint_path=ckpt,
            epochs=epochs,
        )
        results.append(
            {
                "model": f"DeepLabV3+ ({mod})",
                "modality": mod,
                "val_iou": res.best_val_iou,
                "val_dice": res.best_val_dice,
            }
        )
    return results
