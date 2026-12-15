"""Quality filtering and local median outlier rejection for glacier surface velocity fields."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from cryorisk.velocity.correlator import VelocityField


def filter_velocity_field(
    field: VelocityField,
    min_correlation: float = 0.35,
    min_snr: float = 1.8,
    max_speed_m_yr: float = 500.0,
    median_size: int = 3,
    mad_sigma: float = 3.5,
) -> VelocityField:
    """Filter noisy velocity matches using correlation, SNR, speed cap, and local MAD outlier check."""
    valid = (
        field.valid_mask
        & (field.correlation >= min_correlation)
        & (field.snr >= min_snr)
        & (field.speed_m_yr <= max_speed_m_yr)
    )

    vx_filled = np.where(valid, field.vx_m_yr, 0.0)
    vy_filled = np.where(valid, field.vy_m_yr, 0.0)

    if median_size >= 3 and min(vx_filled.shape) >= median_size:
        med_vx = median_filter(vx_filled, size=median_size)
        med_vy = median_filter(vy_filled, size=median_size)
        resid = np.hypot(vx_filled - med_vx, vy_filled - med_vy)
        if np.any(valid):
            mad = float(np.median(resid[valid])) + 1e-3
            # Generous floor so smooth near-zero bedrock areas aren't falsely flagged
            thresh = max(mad_sigma * 1.4826 * mad, 15.0)
            valid &= resid <= thresh

    return VelocityField(
        rows=field.rows,
        cols=field.cols,
        dx_px=np.where(valid, field.dx_px, np.nan).astype(np.float32),
        dy_px=np.where(valid, field.dy_px, np.nan).astype(np.float32),
        vx_m_yr=np.where(valid, field.vx_m_yr, np.nan).astype(np.float32),
        vy_m_yr=np.where(valid, field.vy_m_yr, np.nan).astype(np.float32),
        speed_m_yr=np.where(valid, field.speed_m_yr, np.nan).astype(np.float32),
        bearing_deg=np.where(valid, field.bearing_deg, np.nan).astype(np.float32),
        snr=field.snr,
        correlation=field.correlation,
        valid_mask=valid,
        on_glacier=field.on_glacier,
        grid_spacing_m=field.grid_spacing_m,
        gsd_meters=field.gsd_meters,
        dt_days=field.dt_days,
        transform=field.transform,
        crs=field.crs,
    )


def correct_stable_terrain_shift(field: VelocityField, min_bedrock_samples: int = 20) -> VelocityField:
    """Subtract median off-glacier bedrock shift to remove satellite orbit co-registration bias."""
    bedrock = field.valid_mask & (~field.on_glacier) & np.isfinite(field.vx_m_yr) & np.isfinite(field.vy_m_yr)
    if int(bedrock.sum()) < min_bedrock_samples:
        return field

    med_dx = float(np.nanmedian(field.dx_px[bedrock]))
    med_dy = float(np.nanmedian(field.dy_px[bedrock]))
    med_vx = float(np.nanmedian(field.vx_m_yr[bedrock]))
    med_vy = float(np.nanmedian(field.vy_m_yr[bedrock]))

    vx_corr = (field.vx_m_yr - med_vx).astype(np.float32)
    vy_corr = (field.vy_m_yr - med_vy).astype(np.float32)
    speed_corr = np.hypot(vx_corr, vy_corr).astype(np.float32)
    bearing_corr = (np.degrees(np.arctan2(vx_corr, -vy_corr)) % 360.0).astype(np.float32)

    return VelocityField(
        rows=field.rows,
        cols=field.cols,
        dx_px=(field.dx_px - med_dx).astype(np.float32),
        dy_px=(field.dy_px - med_dy).astype(np.float32),
        vx_m_yr=vx_corr,
        vy_m_yr=vy_corr,
        speed_m_yr=speed_corr,
        bearing_deg=bearing_corr,
        snr=field.snr,
        correlation=field.correlation,
        valid_mask=field.valid_mask,
        on_glacier=field.on_glacier,
        grid_spacing_m=field.grid_spacing_m,
        gsd_meters=field.gsd_meters,
        dt_days=field.dt_days,
        transform=field.transform,
        crs=field.crs,
    )
