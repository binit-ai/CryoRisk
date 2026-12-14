"""Unit tests for NeRD crevasse detection, shadow-free meltwater filtering, and dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.labeling.dataset_builder import build_training_datasets
from cryorisk.labeling.nerd_fractures import detect_crevasse_candidates, detect_meltwater_candidates
from cryorisk.labeling.sam2_annotator import SAM2GlacierAnnotator


def test_slope_filtered_meltwater_rejects_steep_mountain_shadows(tmp_path: Path) -> None:
    artifacts, gts = generate_sample_time_series(tmp_path, height=256, width=256, dates=["2025-10-15"])
    sid = artifacts[0].scene_id
    gt = gts[sid]
    with rasterio.open(artifacts[0].geotiff_path) as src:
        stack = src.read()

    # Run WITHOUT glacier mask to verify steep off-glacier dark shadows are rejected by DEM slope + SAR
    mw_mask, mw_boxes = detect_meltwater_candidates(
        stack, glacier_mask=None, ndwi_threshold=0.25, max_slope_deg=6.0, min_pixels=4
    )
    assert len(mw_boxes) >= 2
    # Shadow trap resides at xn > 0.72 & slope > 22 deg; zero false positives allowed there
    steep_false_positives = int(np.logical_and(mw_mask, stack[11] > 15.0).sum())
    assert steep_false_positives == 0
    # Strong overlap with true supraglacial meltwater pools
    overlap = int(np.logical_and(mw_mask, gt.meltwater_mask).sum())
    assert overlap > 0.5 * int(gt.meltwater_mask.sum())


def test_nerd_detects_crevasse_fields_and_dataset_builder_exports_coco(tmp_path: Path) -> None:
    cfg = CryoRiskConfig()
    cfg.ingestion.tile_size = 128
    cfg.ingestion.tile_overlap = 16

    artifacts, gts = generate_sample_time_series(
        tmp_path / "raw", height=256, width=256, dates=["2024-10-15", "2025-10-15"]
    )
    sid = artifacts[0].scene_id
    with rasterio.open(artifacts[0].geotiff_path) as src:
        stack = src.read()

    damage_map, cr_mask, cr_boxes = detect_crevasse_candidates(
        stack, glacier_mask=gts[sid].glacier_mask, window_size=24, damage_threshold=0.35
    )
    assert damage_map.shape == (256, 256)
    assert len(cr_boxes) >= 1

    annotator = SAM2GlacierAnnotator(cfg, prefer_sam2=False)
    res = annotator.annotate_scene(stack, rgi_prior_mask=gts[sid].rgi_mask)
    assert res.glacier_mask.sum() > 1000
    assert len(res.hazards) >= 3

    summary = build_training_datasets(
        scene_paths=[a.geotiff_path for a in artifacts],
        output_dir=tmp_path / "ds",
        config=cfg,
        rgi_mask_map={k: v.rgi_mask for k, v in gts.items()},
        prefer_sam2=False,
    )
    assert summary.split_counts["train"] > 0
    assert summary.total_hazard_boxes > 0
    train_coco = json.loads((summary.det_dir / "train" / "_annotations.coco.json").read_text())
    assert len(train_coco["categories"]) == 2
    assert len(train_coco["images"]) == summary.split_counts["train"]
