"""Unit tests for multi-channel DeepLabV3+, RGI 7.0 IoU benchmark, and AlphaEarth probe."""

from __future__ import annotations

from pathlib import Path

import rasterio
import torch

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.labeling.dataset_builder import build_training_datasets
from cryorisk.segmentation.alphaearth_baseline import evaluate_alphaearth_baseline
from cryorisk.segmentation.infer import predict_scene_glacier_boundary
from cryorisk.segmentation.model import DiceBCELoss, build_deeplabv3plus
from cryorisk.segmentation.rgi_benchmark import benchmark_against_rgi
from cryorisk.segmentation.train import train_deeplabv3plus


def test_deeplabv3plus_multimodal_forward_and_loss() -> None:
    for channels in (8, 10, 12):
        model = build_deeplabv3plus(in_channels=channels, encoder_name="resnet18", encoder_weights=None)
        x = torch.randn(2, channels, 64, 64)
        y = torch.randint(0, 2, (2, 1, 64, 64)).float()
        logits = model(x)
        assert logits.shape == (2, 1, 64, 64)
        loss = DiceBCELoss()(logits, y)
        assert torch.isfinite(loss)


def test_segmentation_train_infer_rgi_and_alphaearth(tmp_path: Path) -> None:
    cfg = CryoRiskConfig()
    cfg.ingestion.tile_size = 128
    cfg.ingestion.tile_overlap = 16
    cfg.segmentation.encoder_name = "resnet18"
    cfg.segmentation.batch_size = 2

    artifacts, gts = generate_sample_time_series(
        tmp_path / "raw", height=192, width=192, dates=["2024-10-15", "2025-10-15"]
    )
    ds = build_training_datasets(
        scene_paths=[a.geotiff_path for a in artifacts],
        output_dir=tmp_path / "ds",
        config=cfg,
        rgi_mask_map={k: v.rgi_mask for k, v in gts.items()},
        prefer_sam2=False,
    )

    ckpt = tmp_path / "deeplab_test.pt"
    train_res = train_deeplabv3plus(ds.seg_dir, cfg, modality="s2_s1_dem", checkpoint_path=ckpt, epochs=2)
    assert ckpt.exists()
    assert 0.0 <= train_res.best_val_iou <= 1.0

    pred = predict_scene_glacier_boundary(artifacts[-1].geotiff_path, ckpt, cfg)
    assert pred.binary_mask.shape == (192, 192)

    rgi_rep = benchmark_against_rgi(
        pred.geometry_utm,
        rgi_path=artifacts[0].rgi_baseline_path,  # type: ignore[arg-type]
        scene_id=artifacts[-1].scene_id,
        target_crs=cfg.region.target_crs,
    )
    assert 0.0 <= rgi_rep.iou <= 1.0
    assert rgi_rep.rgi_area_km2 > 0.0

    with rasterio.open(artifacts[0].geotiff_path) as s0, rasterio.open(artifacts[-1].geotiff_path) as s1:
        ae_metrics = evaluate_alphaearth_baseline(
            s0.read(), gts[artifacts[0].scene_id].glacier_mask,
            s1.read(), gts[artifacts[-1].scene_id].glacier_mask,
        )
    assert ae_metrics["val_iou"] > 0.75
