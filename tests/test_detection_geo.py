"""Unit tests for RF-DETR / CryoDETR transformer detector, WBF merging, geo-projection & COCO mAP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from rasterio.transform import from_origin

from cryorisk.config import CryoRiskConfig
from cryorisk.detection.evaluate import evaluate_coco_detections
from cryorisk.detection.postprocess import (
    RawBoxDetection,
    merge_tiled_detections_wbf,
    project_detections_to_geo,
)
from cryorisk.detection.rf_detr import CryoDETR, HungarianDETRLoss, RFDETRHazardDetector
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.ingestion.tiling import GeoTile
from cryorisk.labeling.dataset_builder import build_training_datasets


def test_cryo_detr_forward_and_hungarian_loss() -> None:
    model = CryoDETR(num_classes=2, hidden_dim=64, num_queries=12)
    imgs = torch.rand(2, 3, 128, 128)
    out = model(imgs)
    assert out["pred_logits"].shape == (2, 12, 3)
    assert out["pred_boxes"].shape == (2, 12, 4)

    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[0.3, 0.4, 0.15, 0.25], [0.7, 0.7, 0.1, 0.1]]), "labels": torch.tensor([0, 1])},
    ]
    loss = HungarianDETRLoss(num_classes=2)(out, targets)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0


def test_wbf_merging_geo_projection_and_coco_eval() -> None:
    tf = from_origin(482000.0, 3098000.0, 10.0, 10.0)
    t1 = GeoTile("t1", 0, 0, 128, 128, np.zeros((1, 128, 128)), tf, "EPSG:32645")
    t2 = GeoTile("t2", 0, 64, 128, 128, np.zeros((1, 128, 128)), tf, "EPSG:32645")

    # Duplicate meltwater box detected across overlapping tiles at global x=[70..90], y=[40..60]
    d1 = RawBoxDetection(1, "meltwater_pool", (70.0, 40.0, 90.0, 60.0), 0.90)
    d2 = RawBoxDetection(1, "meltwater_pool", (7.0, 41.0, 27.0, 61.0), 0.80)  # +64 col_off -> 71..91
    merged = merge_tiled_detections_wbf([(t1, [d1]), (t2, [d2])], iou_threshold=0.45)
    assert len(merged) == 1

    geo = project_detections_to_geo(merged, transform=tf, crs="EPSG:32645", h3_resolution=8)
    assert len(geo) == 1
    assert abs(geo[0].area_m2 - 40000.0) < 2000.0  # 20x20 pixels at 10 m = 40,000 m^2
    assert len(geo[0].h3_index) > 5

    report = evaluate_coco_detections(
        predictions=[RawBoxDetection(0, "glacial_crevasse", (10, 10, 40, 40), 0.9), d1],
        ground_truths=[RawBoxDetection(0, "glacial_crevasse", (11, 10, 41, 40), 1.0), d1],
    )
    assert report.map_50 > 0.95


def test_rfdetr_train_and_scene_detection(tmp_path: Path) -> None:
    cfg = CryoRiskConfig()
    cfg.ingestion.tile_size = 128
    cfg.ingestion.tile_overlap = 16
    artifacts, gts = generate_sample_time_series(tmp_path / "raw", height=256, width=256, dates=["2025-10-15"])
    ds = build_training_datasets(
        scene_paths=[artifacts[0].geotiff_path],
        output_dir=tmp_path / "ds",
        config=cfg,
        rgi_mask_map={k: v.rgi_mask for k, v in gts.items()},
        prefer_sam2=False,
    )
    det = RFDETRHazardDetector(cfg, prefer_official_rfdetr=False)
    ckpt = tmp_path / "rfdetr_test.pt"
    train_res = det.train(ds.det_dir, checkpoint_path=ckpt, epochs=2)
    assert ckpt.exists()
    assert train_res.final_loss > 0.0

    geo_hazards = det.detect_scene_hazards(
        artifacts[0].geotiff_path,
        glacier_mask=gts[artifacts[0].scene_id].glacier_mask,
        physics_fusion=True,
    )
    types = {h.hazard_type for h in geo_hazards}
    assert "meltwater_pool" in types
    assert "glacial_crevasse" in types
