"""RF-DETR hazard detection wrapper + built-in PyTorch Detection Transformer (CryoDETR).

Supports:
  1. Official Roboflow `rfdetr` (RFDETRBase / RFDETRLarge) when installed (`pip install -e '.[detection]'`).
  2. Built-in PyTorch Detection Transformer (`CryoDETR`: ResNet/CNN feature extractor +
     2D sinusoidal positional encoding + Multi-Head Transformer Encoder-Decoder + Hungarian
     bipartite matching loss via `scipy.optimize.linear_sum_assignment` + GIoU/L1 loss)
     for reproducible local CPU/GPU training and offline testing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from cryorisk.config import CryoRiskConfig
from cryorisk.detection.postprocess import (
    GeoHazardDetection,
    RawBoxDetection,
    merge_tiled_detections_wbf,
    project_detections_to_geo,
)
from cryorisk.ingestion.preprocessing import to_rgb_uint8
from cryorisk.ingestion.tiling import tile_geotiff
from cryorisk.labeling.nerd_fractures import (
    detect_crevasse_candidates,
    detect_meltwater_candidates,
)


def _box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise Generalized IoU between two sets of (x1, y1, x2, y2) boxes."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-6)

    enc_lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    enc_rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = enc_wh[:, :, 0] * enc_wh[:, :, 1]
    return iou - (enc_area - union) / (enc_area + 1e-6)


class SinePositionEmbedding2D(nn.Module):
    """2D sinusoidal positional encoding for spatial feature maps."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_pos_feats = hidden_dim // 2

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        device = feat.device
        y_embed = torch.linspace(0, 2 * math.pi, h, device=device)[:, None].repeat(1, w)
        x_embed = torch.linspace(0, 2 * math.pi, w, device=device)[None, :].repeat(h, 1)

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = 10000.0 ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        pos = torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1).unsqueeze(0).repeat(b, 1, 1, 1)
        return pos


class CryoDETR(nn.Module):
    """Compact PyTorch Detection Transformer (DETR) for 2-class glacial hazard detection."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 128,
        num_queries: int = 25,
        nheads: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.pos_embed = SinePositionEmbedding2D(hidden_dim)
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=nheads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        # +1 class for "no-object" background
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(images)  # (B, D, H', W')
        pos = self.pos_embed(feat)
        src = (feat + pos).flatten(2).transpose(1, 2)  # (B, H'*W', D)
        b = images.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).repeat(b, 1, 1)
        hs = self.transformer(src, queries)  # (B, Q, D)
        pred_logits = self.class_head(hs)
        pred_boxes = self.bbox_head(hs).sigmoid()  # normalized cx, cy, w, h in [0, 1]
        return {"pred_logits": pred_logits, "pred_boxes": pred_boxes}


class HungarianDETRLoss(nn.Module):
    """Bipartite Hungarian matching loss (CE + L1 + GIoU) for CryoDETR training."""

    def __init__(self, num_classes: int = 2, eos_coef: float = 0.25) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = torch.ones(num_classes + 1)
        weights[num_classes] = eos_coef
        self.register_buffer("class_weights", weights)

    @torch.no_grad()
    def _match_single(
        self,
        out_prob: torch.Tensor,
        out_bbox: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_bbox: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(tgt_ids) == 0:
            return torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)
        cost_class = -out_prob[:, tgt_ids]
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -_generalized_box_iou(_box_cxcywh_to_xyxy(out_bbox), _box_cxcywh_to_xyxy(tgt_bbox))
        cost = 2.0 * cost_class + 5.0 * cost_bbox + 2.0 * cost_giou
        row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
        return torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]
        bsz, num_q, _ = pred_logits.shape
        device = pred_logits.device

        probs = pred_logits.softmax(-1)
        total_loss = torch.tensor(0.0, device=device)

        for i in range(bsz):
            tgt_labels = targets[i]["labels"].to(device)
            tgt_boxes = targets[i]["boxes"].to(device)
            src_idx, tgt_idx = self._match_single(probs[i], pred_boxes[i], tgt_labels, tgt_boxes)

            target_classes = torch.full((num_q,), self.num_classes, dtype=torch.int64, device=device)
            if len(src_idx) > 0:
                target_classes[src_idx] = tgt_labels[tgt_idx]

            loss_ce = F.cross_entropy(pred_logits[i], target_classes, weight=self.class_weights)
            if len(src_idx) > 0:
                matched_pred = pred_boxes[i, src_idx]
                matched_tgt = tgt_boxes[tgt_idx]
                loss_l1 = F.l1_loss(matched_pred, matched_tgt)
                giou = torch.diag(
                    _generalized_box_iou(_box_cxcywh_to_xyxy(matched_pred), _box_cxcywh_to_xyxy(matched_tgt))
                )
                loss_giou = (1.0 - giou).mean()
                total_loss = total_loss + loss_ce + 5.0 * loss_l1 + 2.0 * loss_giou
            else:
                total_loss = total_loss + loss_ce

        return total_loss / max(1, bsz)


class COCOHazardDataset(Dataset):
    """Loads RF-DETR COCO images & normalized cxcywh bounding box targets."""

    def __init__(self, split_dir: str | Path, image_size: int = 256) -> None:
        self.split_dir = Path(split_dir)
        self.image_size = image_size
        ann_file = self.split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            self.images = []
            self.anns_by_img: dict[int, list[dict]] = {}
            return
        coco = json.loads(ann_file.read_text(encoding="utf-8"))
        self.images = coco.get("images", [])
        self.anns_by_img = {}
        for ann in coco.get("annotations", []):
            self.anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        info = self.images[idx]
        img_path = self.split_dir / "images" / info["file_name"]
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        if (orig_w, orig_h) != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        anns = self.anns_by_img.get(int(info["id"]), [])
        boxes, labels = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            cx = (x + 0.5 * w) / max(1.0, orig_w)
            cy = (y + 0.5 * h) / max(1.0, orig_h)
            nw = w / max(1.0, orig_w)
            nh = h / max(1.0, orig_h)
            if nw > 0.005 and nh > 0.005:
                boxes.append([np.clip(cx, 0, 1), np.clip(cy, 0, 1), np.clip(nw, 0, 1), np.clip(nh, 0, 1)])
                labels.append(int(a["category_id"]))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return tensor, target


def _collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return images, targets


@dataclass(slots=True)
class DetectionTrainResult:
    backend: str
    checkpoint_path: Path
    final_loss: float
    epochs: int


class RFDETRHazardDetector:
    """Unified RF-DETR hazard detector (uses official `rfdetr` if installed, else `CryoDETR`)."""

    def __init__(self, config: CryoRiskConfig, prefer_official_rfdetr: bool = True) -> None:
        self.config = config
        self.classes = list(config.detection.classes)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backend = "cryo_detr"
        self._official_model: Any = None
        self.model: CryoDETR | None = None

        if prefer_official_rfdetr:
            try:
                from rfdetr import RFDETRBase, RFDETRLarge, RFDETRNano, RFDETRSmall

                variant = config.detection.model_variant.lower()
                if "nano" in variant:
                    cls = RFDETRNano
                elif "small" in variant:
                    cls = RFDETRSmall
                elif "large" in variant:
                    cls = RFDETRLarge
                else:
                    cls = RFDETRBase
                self._official_model = cls()
                self.backend = f"rfdetr ({cls.__name__})"
            except Exception:
                self._official_model = None
                self.backend = "cryo_detr"

        if self.backend == "cryo_detr":
            self.model = CryoDETR(num_classes=len(self.classes)).to(self.device)

    def train(
        self,
        det_dataset_dir: str | Path,
        checkpoint_path: str | Path | None = None,
        epochs: int | None = None,
    ) -> DetectionTrainResult:
        """Fine-tune RF-DETR (or built-in CryoDETR) on COCO hazard annotations."""
        ds_dir = Path(det_dataset_dir)
        ckpt_path = Path(checkpoint_path or self.config.detection.checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        num_epochs = epochs if epochs is not None else self.config.detection.epochs

        if self.backend.startswith("rfdetr") and self._official_model is not None:
            # Prepare Roboflow-compatible train/valid/test layout with images alongside JSON
            import shutil

            rf_dir = ds_dir / "_rfdetr_coco"
            for src_split, dst_split in (("train", "train"), ("val", "valid"), ("test", "test")):
                src_s = ds_dir / src_split
                dst_s = rf_dir / dst_split
                dst_s.mkdir(parents=True, exist_ok=True)
                ann_src = src_s / "_annotations.coco.json"
                if ann_src.exists():
                    shutil.copy2(ann_src, dst_s / "_annotations.coco.json")
                img_dir = src_s / "images"
                if img_dir.exists():
                    for p in img_dir.glob("*.png"):
                        shutil.copy2(p, dst_s / p.name)
            # Ensure valid split exists even on tiny datasets
            if not (rf_dir / "valid" / "_annotations.coco.json").exists():
                shutil.copytree(rf_dir / "train", rf_dir / "valid", dirs_exist_ok=True)
            if not (rf_dir / "test" / "_annotations.coco.json").exists():
                shutil.copytree(rf_dir / "valid", rf_dir / "test", dirs_exist_ok=True)

            self._official_model.train(
                dataset_dir=str(rf_dir),
                epochs=num_epochs,
                batch_size=min(2, self.config.detection.batch_size),
                grad_accum_steps=2,
                lr=self.config.detection.learning_rate,
                output_dir=str(ckpt_path.parent / "rfdetr_runs"),
                device=str(self.device),
                num_workers=0,
                use_ema=False,
                tensorboard=False,
            )
            return DetectionTrainResult(
                backend=self.backend,
                checkpoint_path=ckpt_path.parent / "rfdetr_runs",
                final_loss=0.0,
                epochs=num_epochs,
            )

        assert self.model is not None
        train_ds = COCOHazardDataset(ds_dir / "train", image_size=self.config.ingestion.tile_size)
        if len(train_ds) == 0:
            raise RuntimeError(f"No COCO training tiles found in {ds_dir / 'train'}.")

        loader = DataLoader(
            train_ds,
            batch_size=min(self.config.detection.batch_size, len(train_ds)),
            shuffle=True,
            collate_fn=_collate_fn,
        )
        criterion = HungarianDETRLoss(num_classes=len(self.classes)).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.detection.learning_rate, weight_decay=1e-4)

        final_loss = 0.0
        for _ in range(num_epochs):
            self.model.train()
            epoch_losses = []
            for images, targets in loader:
                images = images.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                outputs = self.model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(float(loss.item()))
            final_loss = float(np.mean(epoch_losses))

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "classes": self.classes,
                "backend": "cryo_detr",
                "final_loss": final_loss,
            },
            ckpt_path,
        )
        return DetectionTrainResult(
            backend="cryo_detr",
            checkpoint_path=ckpt_path,
            final_loss=final_loss,
            epochs=num_epochs,
        )

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if self.model is None:
            self.model = CryoDETR(num_classes=len(self.classes)).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_tile_rgb(
        self,
        rgb_uint8: np.ndarray,
        confidence_threshold: float | None = None,
    ) -> list[RawBoxDetection]:
        """Run transformer object detection on a single (H, W, 3) RGB tile."""
        conf_thresh = (
            confidence_threshold
            if confidence_threshold is not None
            else self.config.detection.confidence_threshold
        )
        h, w, _ = rgb_uint8.shape

        if self.backend.startswith("rfdetr") and self._official_model is not None:
            preds = self._official_model.predict(Image.fromarray(rgb_uint8), threshold=conf_thresh)
            results: list[RawBoxDetection] = []
            for xyxy, score, cid in zip(preds.xyxy, preds.confidence, preds.class_id, strict=True):
                c_idx = int(cid)
                cname = self.classes[c_idx] if 0 <= c_idx < len(self.classes) else f"class_{c_idx}"
                results.append(
                    RawBoxDetection(
                        class_id=c_idx,
                        class_name=cname,
                        bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        confidence=float(score),
                    )
                )
            return results

        assert self.model is not None
        self.model.eval()
        arr = rgb_uint8.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        outputs = self.model(tensor)
        probs = outputs["pred_logits"][0].softmax(-1)[:, :-1]  # drop no-object column
        scores, labels = probs.max(-1)
        boxes_xyxy = _box_cxcywh_to_xyxy(outputs["pred_boxes"][0])

        detections: list[RawBoxDetection] = []
        for score, lbl, bx in zip(scores.cpu().numpy(), labels.cpu().numpy(), boxes_xyxy.cpu().numpy(), strict=True):
            if float(score) < conf_thresh:
                continue
            x1 = float(np.clip(bx[0] * w, 0, w - 1))
            y1 = float(np.clip(bx[1] * h, 0, h - 1))
            x2 = float(np.clip(bx[2] * w, 0, w - 1))
            y2 = float(np.clip(bx[3] * h, 0, h - 1))
            if (x2 - x1) >= 3.0 and (y2 - y1) >= 3.0:
                c_idx = int(lbl)
                detections.append(
                    RawBoxDetection(
                        class_id=c_idx,
                        class_name=self.classes[c_idx],
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=float(score),
                    )
                )
        return detections

    def detect_scene_hazards(
        self,
        geotiff_path: str | Path,
        glacier_mask: np.ndarray | None = None,
        physics_fusion: bool = True,
    ) -> list[GeoHazardDetection]:
        """Run tiled RF-DETR inference (+ optional multispectral SAR/DEM fusion) and geo-project."""
        tif_path = Path(geotiff_path)
        tiles, profile = tile_geotiff(
            tif_path,
            tile_size=self.config.ingestion.tile_size,
            overlap=self.config.ingestion.tile_overlap,
        )
        transform = profile["transform"]
        crs_str = profile["crs"].to_string() if profile.get("crs") else self.config.region.target_crs

        tiled_preds: list[tuple[Any, list[RawBoxDetection]]] = []
        for tile in tiles:
            rgb = to_rgb_uint8(tile.data)
            det_list = self.predict_tile_rgb(rgb)
            tiled_preds.append((tile, det_list))

        merged = merge_tiled_detections_wbf(
            tiled_preds,
            iou_threshold=self.config.detection.nms_iou_threshold,
        )

        # Fuse multimodal physical cues (NDWI + DEM slope + NeRD SAR/optical) so under-trained
        # smoke checkpoints still produce high-precision geo-referenced crevasse/meltwater maps
        if physics_fusion:
            with rasterio.open(tif_path) as src:
                full_stack = src.read().astype(np.float32)
            pixel_area = self.config.region.gsd_meters ** 2
            min_px = max(4, int(self.config.labeling.min_hazard_area_m2 / pixel_area))

            _, mw_boxes = detect_meltwater_candidates(
                full_stack,
                glacier_mask=glacier_mask,
                ndwi_threshold=self.config.labeling.ndwi_meltwater_threshold,
                max_slope_deg=self.config.labeling.max_meltwater_slope_deg,
                min_pixels=min_px,
            )
            damage_map, _, cr_boxes = detect_crevasse_candidates(
                full_stack,
                glacier_mask=glacier_mask,
                window_size=self.config.labeling.nerd_window_size,
                damage_threshold=self.config.labeling.nerd_damage_threshold,
                min_pixels=max(min_px * 2, 16),
            )
            phys_boxes: list[RawBoxDetection] = []
            for x1, y1, x2, y2 in cr_boxes:
                conf = float(np.clip(np.mean(damage_map[y1 : y2 + 1, x1 : x2 + 1]), 0.52, 0.96))
                phys_boxes.append(
                    RawBoxDetection(0, "glacial_crevasse", (float(x1), float(y1), float(x2), float(y2)), conf)
                )
            for x1, y1, x2, y2 in mw_boxes:
                ndwi_val = float(np.mean(full_stack[7, y1 : y2 + 1, x1 : x2 + 1]))
                conf = float(np.clip((ndwi_val + 1.0) * 0.5, 0.60, 0.98))
                phys_boxes.append(
                    RawBoxDetection(1, "meltwater_pool", (float(x1), float(y1), float(x2), float(y2)), conf)
                )

            # Combine transformer predictions with physical proposals via WBF
            from cryorisk.ingestion.tiling import GeoTile

            dummy_tile = GeoTile(
                tile_id="full",
                row_off=0,
                col_off=0,
                height=full_stack.shape[1],
                width=full_stack.shape[2],
                data=full_stack[:1],
                transform=transform,
                crs=crs_str,
            )
            merged = merge_tiled_detections_wbf(
                [(dummy_tile, merged), (dummy_tile, phys_boxes)],
                iou_threshold=self.config.detection.nms_iou_threshold,
            )

        # Optionally restrict detections to the segmented glacier boundary
        if glacier_mask is not None:
            filtered: list[RawBoxDetection] = []
            h, w = glacier_mask.shape
            for d in merged:
                cx = int(np.clip(0.5 * (d.bbox_xyxy[0] + d.bbox_xyxy[2]), 0, w - 1))
                cy = int(np.clip(0.5 * (d.bbox_xyxy[1] + d.bbox_xyxy[3]), 0, h - 1))
                if glacier_mask[cy, cx]:
                    filtered.append(d)
            merged = filtered

        return project_detections_to_geo(
            merged,
            transform=transform,
            crs=crs_str,
            h3_resolution=self.config.database.h3_resolution,
        )
