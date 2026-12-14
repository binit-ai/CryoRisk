"""Sub-pixel cross-correlation feature tracking (NCC parabolic + Upsampled-DFT phase refinement)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from rasterio.transform import Affine
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation


@dataclass(slots=True)
class VelocityField:
    """Gridded sub-pixel displacement and velocity estimates between two scenes (t1 -> t2)."""

    rows: np.ndarray            # (Ny,) pixel row centers
    cols: np.ndarray            # (Nx,) pixel col centers
    dx_px: np.ndarray           # (Ny, Nx) sub-pixel shift in +x (columns)
    dy_px: np.ndarray           # (Ny, Nx) sub-pixel shift in +y (rows)
    vx_m_yr: np.ndarray         # (Ny, Nx) Easting velocity (m/yr)
    vy_m_yr: np.ndarray         # (Ny, Nx) Southing/row-direction velocity (m/yr)
    speed_m_yr: np.ndarray      # (Ny, Nx) magnitude (m/yr)
    bearing_deg: np.ndarray     # (Ny, Nx) compass azimuth [0, 360)
    snr: np.ndarray             # (Ny, Nx) peak-to-sidelobe SNR
    correlation: np.ndarray     # (Ny, Nx) peak normalized correlation
    valid_mask: np.ndarray      # (Ny, Nx) bool quality mask
    on_glacier: np.ndarray      # (Ny, Nx) bool inside glacier boundary
    grid_spacing_m: float
    gsd_meters: float
    dt_days: float
    transform: Affine | None = None
    crs: str = "EPSG:32645"


def _highpass_normalize(img: np.ndarray) -> np.ndarray:
    """Wallis-style local high-pass & contrast normalization (matches autoRIFT/COSI-Corr).

    Equalizes surface texture contrast across bright clean snow, dark debris-covered tongues,
    and shadow edges so static brightness boundaries do not lock cross-correlation peaks.
    """
    arr = np.nan_to_num(img.astype(np.float32), nan=0.0)
    local_mean = gaussian_filter(arr, sigma=3.0)
    hp = arr - local_mean
    local_var = gaussian_filter(hp * hp, sigma=4.0)
    global_std = float(np.std(hp)) + 1e-6
    local_std = np.sqrt(np.maximum(local_var, 0.0)) + 0.35 * global_std
    return np.clip(hp / local_std, -4.0, 4.0).astype(np.float32)


def _parabolic_subpixel_offset(corr_map: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """2D quadratic interpolation around correlation peak (py, px)."""
    h, w = corr_map.shape
    sub_x, sub_y = 0.0, 0.0
    if 0 < px < w - 1:
        left, mid, right = float(corr_map[py, px - 1]), float(corr_map[py, px]), float(corr_map[py, px + 1])
        denom = left - 2.0 * mid + right
        if abs(denom) > 1e-9:
            sub_x = float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
    if 0 < py < h - 1:
        up, mid, down = float(corr_map[py - 1, px]), float(corr_map[py, px]), float(corr_map[py + 1, px])
        denom = up - 2.0 * mid + down
        if abs(denom) > 1e-9:
            sub_y = float(np.clip(0.5 * (up - down) / denom, -0.5, 0.5))
    return sub_x, sub_y


def _peak_snr(corr_map: np.ndarray, py: int, px: int, peak_val: float, excl_radius: int = 2) -> float:
    """Peak-to-sidelobe ratio excluding immediate neighborhood around the main peak."""
    h, w = corr_map.shape
    mask = np.ones((h, w), dtype=bool)
    r0, r1 = max(0, py - excl_radius), min(h, py + excl_radius + 1)
    c0, c1 = max(0, px - excl_radius), min(w, px + excl_radius + 1)
    mask[r0:r1, c0:c1] = False
    bg = corr_map[mask]
    if bg.size < 4:
        return 1.0
    bg_mean = float(np.mean(bg))
    bg_std = float(np.std(bg)) + 1e-6
    return float(max(0.0, (peak_val - bg_mean) / bg_std))


def match_chip_subpixel(
    img1_norm: np.ndarray,
    img2_norm: np.ndarray,
    row_center: int,
    col_center: int,
    chip_size: int = 32,
    search_radius: int = 10,
    method: Literal["ncc_parabolic", "fft_upsampled"] = "fft_upsampled",
    upsample_factor: int = 16,
) -> tuple[float, float, float, float]:
    """Estimate sub-pixel displacement (dx, dy) of chip from img1 to img2, plus (corr, snr).

    Positive dx means rightward (+col) motion; positive dy means downward (+row) motion.
    """
    half = chip_size // 2
    r0, r1 = row_center - half, row_center + half
    c0, c1 = col_center - half, col_center + half

    sr0, sr1 = r0 - search_radius, r1 + search_radius
    sc0, sc1 = c0 - search_radius, c1 + search_radius

    h, w = img1_norm.shape
    if sr0 < 0 or sc0 < 0 or sr1 > h or sc1 > w:
        return np.nan, np.nan, 0.0, 0.0

    template = img1_norm[r0:r1, c0:c1]
    search_win = img2_norm[sr0:sr1, sc0:sc1]

    if float(np.std(template)) < 1e-4 or float(np.std(search_win)) < 1e-4:
        return np.nan, np.nan, 0.0, 0.0

    # Stage 1: Integer normalized cross-correlation (immune to FFT wrap-around)
    corr_map = cv2.matchTemplate(search_win, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(corr_map)
    px, py = int(max_loc[0]), int(max_loc[1])
    snr = _peak_snr(corr_map, py, px, float(max_val))

    int_dx = float(px - search_radius)
    int_dy = float(py - search_radius)

    if method == "ncc_parabolic":
        sub_x, sub_y = _parabolic_subpixel_offset(corr_map, py, px)
        return int_dx + sub_x, int_dy + sub_y, float(max_val), snr

    # Stage 2: Upsampled-DFT phase cross-correlation on integer-aligned chip pair
    ir0 = r0 + int(round(int_dy))
    ic0 = c0 + int(round(int_dx))
    ir1 = ir0 + chip_size
    ic1 = ic0 + chip_size
    if ir0 < 0 or ic0 < 0 or ir1 > h or ic1 > w:
        sub_x, sub_y = _parabolic_subpixel_offset(corr_map, py, px)
        return int_dx + sub_x, int_dy + sub_y, float(max_val), snr

    aligned_chip2 = img2_norm[ir0:ir1, ic0:ic1]
    # Locally zero-mean before Hann windowing to remove DC pedestal bias in sub-pixel DFT
    win1d = np.hanning(chip_size).astype(np.float32)
    win2d = np.outer(win1d, win1d)
    t_zm = (template - float(np.mean(template))) * win2d
    c_zm = (aligned_chip2 - float(np.mean(aligned_chip2))) * win2d
    shift_yx, _, _ = phase_cross_correlation(
        c_zm,
        t_zm,
        upsample_factor=upsample_factor,
        normalization=None,
    )
    # phase_cross_correlation(ref, moving) returns shift required to move `moving` onto `ref`
    sub_dy = float(np.clip(shift_yx[0], -1.0, 1.0))
    sub_dx = float(np.clip(shift_yx[1], -1.0, 1.0))
    return int_dx + sub_dx, int_dy + sub_dy, float(max_val), snr


def estimate_surface_velocity(
    image_t1: np.ndarray,
    image_t2: np.ndarray,
    dt_days: float,
    gsd_meters: float = 10.0,
    chip_size: int = 32,
    search_radius: int = 10,
    step_size: int = 8,
    method: Literal["ncc_parabolic", "fft_upsampled"] = "fft_upsampled",
    upsample_factor: int = 16,
    glacier_mask: np.ndarray | None = None,
    transform: Affine | None = None,
    crs: str = "EPSG:32645",
) -> VelocityField:
    """Compute a dense 2D sub-pixel surface velocity field between images at t1 and t2."""
    if image_t1.shape != image_t2.shape:
        raise ValueError(f"Image shapes must match: {image_t1.shape} vs {image_t2.shape}.")
    if dt_days <= 0:
        raise ValueError(f"dt_days must be positive, got {dt_days}.")

    norm1 = _highpass_normalize(image_t1)
    norm2 = _highpass_normalize(image_t2)
    h, w = norm1.shape

    margin = (chip_size // 2) + search_radius
    rows = np.arange(margin, h - margin + 1, step_size, dtype=np.int32)
    cols = np.arange(margin, w - margin + 1, step_size, dtype=np.int32)
    ny, nx = len(rows), len(cols)

    dx_px = np.full((ny, nx), np.nan, dtype=np.float32)
    dy_px = np.full((ny, nx), np.nan, dtype=np.float32)
    corr = np.zeros((ny, nx), dtype=np.float32)
    snr = np.zeros((ny, nx), dtype=np.float32)
    on_glacier = np.ones((ny, nx), dtype=bool)

    for iy, r in enumerate(rows):
        for ix, c in enumerate(cols):
            if glacier_mask is not None:
                on_glacier[iy, ix] = bool(glacier_mask[r, c])
            dx, dy, cval, sval = match_chip_subpixel(
                norm1,
                norm2,
                row_center=int(r),
                col_center=int(c),
                chip_size=chip_size,
                search_radius=search_radius,
                method=method,
                upsample_factor=upsample_factor,
            )
            dx_px[iy, ix] = dx
            dy_px[iy, ix] = dy
            corr[iy, ix] = cval
            snr[iy, ix] = sval

    # Convert pixel displacement to meters/year
    scale_m_yr = gsd_meters * (365.25 / dt_days)
    vx_m_yr = (dx_px * scale_m_yr).astype(np.float32)
    vy_m_yr = (dy_px * scale_m_yr).astype(np.float32)
    speed_m_yr = np.hypot(vx_m_yr, vy_m_yr).astype(np.float32)
    # Geographic bearing (0=North, 90=East, 180=South, 270=West; +row is South in north-up rasters)
    bearing_deg = (np.degrees(np.arctan2(vx_m_yr, -vy_m_yr)) % 360.0).astype(np.float32)
    valid_mask = np.isfinite(dx_px) & np.isfinite(dy_px)

    return VelocityField(
        rows=rows,
        cols=cols,
        dx_px=dx_px,
        dy_px=dy_px,
        vx_m_yr=vx_m_yr,
        vy_m_yr=vy_m_yr,
        speed_m_yr=speed_m_yr,
        bearing_deg=bearing_deg,
        snr=snr,
        correlation=corr,
        valid_mask=valid_mask,
        on_glacier=on_glacier,
        grid_spacing_m=step_size * gsd_meters,
        gsd_meters=gsd_meters,
        dt_days=dt_days,
        transform=transform,
        crs=crs,
    )
