"""Unit tests for sub-pixel cross-correlation, 2D strain rates, and 3-layer velocity validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio

from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.velocity.correlator import VelocityField, estimate_surface_velocity
from cryorisk.velocity.filtering import filter_velocity_field
from cryorisk.velocity.strain_rate import compute_strain_rate_field
from cryorisk.velocity.validation import (
    cross_validate_with_reference_velocity,
    evaluate_stable_terrain_bias,
    run_synthetic_displacement_benchmark,
)


def test_synthetic_subpixel_validation_fft_and_ncc() -> None:
    rep_fft = run_synthetic_displacement_benchmark(method="fft_upsampled")
    assert rep_fft.overall_passed, f"FFT validation failed: {rep_fft.to_dict()}"
    # Uniform sub-pixel shift should easily achieve < 0.08 px RMSE with Upsampled-DFT
    assert rep_fft.scenarios[0].rmse_px < 0.08

    rep_ncc = run_synthetic_displacement_benchmark(method="ncc_parabolic")
    assert rep_ncc.overall_passed, f"NCC parabolic validation failed: {rep_ncc.to_dict()}"


def test_analytical_2d_strain_rate_tensor() -> None:
    # Linear stretching velocity field: vx = 0.02 * x (exx = 0.02 /yr), vy = -0.01 * y (eyy = -0.01 /yr)
    grid_spacing = 100.0
    ny, nx = 16, 16
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32) * grid_spacing
    vx = 0.02 * xx
    vy = -0.01 * yy
    field = VelocityField(
        rows=np.arange(ny, dtype=np.int32) * 10,
        cols=np.arange(nx, dtype=np.int32) * 10,
        dx_px=np.zeros((ny, nx), dtype=np.float32),
        dy_px=np.zeros((ny, nx), dtype=np.float32),
        vx_m_yr=vx,
        vy_m_yr=vy,
        speed_m_yr=np.hypot(vx, vy),
        bearing_deg=np.zeros((ny, nx), dtype=np.float32),
        snr=np.full((ny, nx), 5.0, dtype=np.float32),
        correlation=np.full((ny, nx), 0.9, dtype=np.float32),
        valid_mask=np.ones((ny, nx), dtype=bool),
        on_glacier=np.ones((ny, nx), dtype=bool),
        grid_spacing_m=grid_spacing,
        gsd_meters=10.0,
        dt_days=365.25,
    )
    strain = compute_strain_rate_field(field, smoothing_sigma=0.0)
    # Interior points must match exact analytical derivatives
    assert abs(float(np.median(strain.exx_yr[2:-2, 2:-2])) - 0.02) < 1e-4
    assert abs(float(np.median(strain.eyy_yr[2:-2, 2:-2])) - (-0.01)) < 1e-4
    assert abs(float(np.median(strain.dilatation_yr[2:-2, 2:-2])) - 0.01) < 1e-4
    assert abs(float(np.median(strain.max_principal_strain_yr[2:-2, 2:-2])) - 0.02) < 1e-4


def test_khumbu_sample_bedrock_zero_check_and_reference_cross_val(tmp_path: Path) -> None:
    artifacts, gts = generate_sample_time_series(
        tmp_path, height=256, width=256, dates=["2024-10-15", "2025-04-15"]
    )
    with rasterio.open(artifacts[0].geotiff_path) as s1, rasterio.open(artifacts[1].geotiff_path) as s2:
        img1, img2 = s1.read(4), s2.read(4)
        tf = s1.transform

    gt1, gt2 = gts[artifacts[0].scene_id], gts[artifacts[1].scene_id]
    raw = estimate_surface_velocity(
        img1,
        img2,
        dt_days=182.0,
        gsd_meters=10.0,
        chip_size=32,
        search_radius=8,
        step_size=10,
        method="fft_upsampled",
        glacier_mask=gt1.glacier_mask,
        transform=tf,
    )
    filt = filter_velocity_field(raw, min_correlation=0.35, min_snr=1.8)

    # Layer 2 validation: Solid bedrock outside glacier must show ~0 m/yr
    bedrock = evaluate_stable_terrain_bias(filt, max_median_speed_m_yr=3.0)
    assert bedrock.bedrock_samples > 20
    assert bedrock.passed, f"Bedrock check failed: {bedrock}"

    # Layer 3 validation: Strong correlation against known true surface speed
    true_speed = np.hypot(gt2.true_dx_px - gt1.true_dx_px, gt2.true_dy_px - gt1.true_dy_px) * 10.0 * (365.25 / 182.0)
    xval = cross_validate_with_reference_velocity(filt, true_speed)
    assert xval.n_matched > 20
    assert xval.pearson_r > 0.85
    assert xval.rmse_m_yr < 12.0
