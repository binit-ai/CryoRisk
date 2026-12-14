"""Unit tests for multimodal preprocessing, sample scene generation, and geo-referenced tiling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from cryorisk.ingestion.preprocessing import (
    BAND_NAMES,
    apply_s2_scl_cloud_mask,
    compute_ndsi,
    compute_ndwi,
    compute_slope_deg,
    lee_speckle_filter,
    normalize_multimodal_stack,
    select_modality_channels,
)
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.ingestion.tiling import stitch_probability_tiles, tile_geotiff


def test_spectral_indices_and_cloud_mask() -> None:
    green = np.array([[0.8, 0.25], [0.2, 0.7]], dtype=np.float32)
    swir = np.array([[0.1, 0.25], [0.4, 0.05]], dtype=np.float32)
    nir = np.array([[0.7, 0.05], [0.3, 0.65]], dtype=np.float32)

    ndsi = compute_ndsi(green, swir)
    ndwi = compute_ndwi(green, nir)
    assert ndsi[0, 0] > 0.7
    assert ndwi[0, 1] > 0.6

    scl = np.array([[11, 9], [6, 3]], dtype=np.uint8)
    s2 = np.stack([green, nir], axis=0)
    masked, valid = apply_s2_scl_cloud_mask(s2, scl)
    assert valid[0, 0] and valid[1, 0]
    assert not valid[0, 1] and not valid[1, 1]
    assert np.isnan(masked[0, 0, 1])


def test_lee_speckle_and_dem_slope() -> None:
    rng = np.random.default_rng(0)
    noisy_sar = -10.0 + rng.normal(0.0, 2.5, (64, 64)).astype(np.float32)
    filtered = lee_speckle_filter(noisy_sar, window_size=5)
    assert float(np.std(filtered)) < float(np.std(noisy_sar))

    # Planar 45-degree ramp: elevation increases 10 m per 10 m pixel
    yy, _ = np.mgrid[0:32, 0:32].astype(np.float32)
    ramp = yy * 10.0
    slope = compute_slope_deg(ramp, gsd_meters=10.0)
    assert abs(float(np.median(slope)) - 45.0) < 0.5


def test_sample_geotiff_and_tiling_stitch_roundtrip(tmp_path: Path) -> None:
    artifacts, gts = generate_sample_time_series(tmp_path, height=192, width=192, dates=["2024-10-15", "2025-04-15"])
    assert len(artifacts) == 2
    assert artifacts[0].rgi_baseline_path is not None and artifacts[0].rgi_baseline_path.exists()

    with rasterio.open(artifacts[0].geotiff_path) as src:
        assert src.count == len(BAND_NAMES)
        stack = src.read()

    norm = normalize_multimodal_stack(stack)
    assert select_modality_channels(norm, "s2_only").shape[0] == 8
    assert select_modality_channels(norm, "s2_s1").shape[0] == 10
    assert select_modality_channels(norm, "s2_s1_dem").shape[0] == 12

    tiles, profile = tile_geotiff(artifacts[0].geotiff_path, tile_size=128, overlap=32)
    assert len(tiles) == 4

    # Stitching constant 0.75 probability maps must reconstruct 0.75 seamlessly across overlaps
    const_probs = [(t, np.full((128, 128), 0.75, dtype=np.float32)) for t in tiles]
    stitched = stitch_probability_tiles(const_probs, full_height=profile["height"], full_width=profile["width"])
    assert stitched.shape == (192, 192)
    assert np.allclose(stitched, 0.75, atol=1e-4)


def test_glaciers_yaml_verified_splits() -> None:
    from cryorisk.config import load_glaciers_config

    glaciers = load_glaciers_config("configs/glaciers.yaml")
    assert len(glaciers) == 9
    assert sum(1 for g in glaciers if g.split == "train") == 6
    assert sum(1 for g in glaciers if g.split == "val") == 1
    assert sum(1 for g in glaciers if g.split == "test") == 2

