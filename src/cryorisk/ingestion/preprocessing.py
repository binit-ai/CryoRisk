"""Multimodal satellite preprocessing: Sentinel-2 optical, Sentinel-1 SAR, and Copernicus DEM."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import uniform_filter

BAND_NAMES: tuple[str, ...] = (
    "B2_blue",
    "B3_green",
    "B4_red",
    "B8_nir",
    "B11_swir1",
    "B12_swir2",
    "NDSI",
    "NDWI",
    "S1_VV",
    "S1_VH",
    "DEM_elev",
    "DEM_slope",
)

BAND_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(BAND_NAMES)}

MODALITY_CHANNELS: dict[str, list[int]] = {
    "s2_only": [0, 1, 2, 3, 4, 5, 6, 7],
    "s2_s1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "s2_s1_dem": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
}


def compute_ndsi(green_b3: np.ndarray, swir1_b11: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Difference Snow Index: (B3 - B11) / (B3 + B11)."""
    g = green_b3.astype(np.float32)
    s = swir1_b11.astype(np.float32)
    return np.clip((g - s) / (g + s + eps), -1.0, 1.0)


def compute_ndwi(green_b3: np.ndarray, nir_b8: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """McFeeters Normalized Difference Water Index: (B3 - B8) / (B3 + B8)."""
    g = green_b3.astype(np.float32)
    n = nir_b8.astype(np.float32)
    return np.clip((g - n) / (g + n + eps), -1.0, 1.0)


def apply_s2_scl_cloud_mask(
    s2_bands: np.ndarray,
    scl: np.ndarray,
    invalid_classes: tuple[int, ...] = (0, 1, 3, 8, 9, 10),
) -> tuple[np.ndarray, np.ndarray]:
    """Mask cloud, shadow, cirrus, and saturated pixels using Sentinel-2 SCL band.

    SCL classes masked by default:
      0=no_data, 1=saturated/defective, 3=cloud_shadow,
      8=cloud_medium_prob, 9=cloud_high_prob, 10=thin_cirrus.
    """
    valid_mask = ~np.isin(scl, invalid_classes)
    masked = np.where(valid_mask[None, ...], s2_bands, np.nan).astype(np.float32)
    return masked, valid_mask


def lee_speckle_filter(sar_band: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply an edge-preserving Lee filter to reduce Sentinel-1 SAR speckle noise."""
    img = sar_band.astype(np.float64)
    local_mean = uniform_filter(img, size=window_size)
    local_sq_mean = uniform_filter(img**2, size=window_size)
    local_var = np.maximum(local_sq_mean - local_mean**2, 0.0)
    overall_var = float(np.var(img)) + 1e-12
    weights = local_var / (local_var + overall_var)
    filtered = local_mean + weights * (img - local_mean)
    return filtered.astype(np.float32)


def compute_slope_deg(elevation_m: np.ndarray, gsd_meters: float = 10.0) -> np.ndarray:
    """Compute terrain slope in degrees from a DEM raster."""
    dz_dy, dz_dx = np.gradient(elevation_m.astype(np.float32), gsd_meters)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    return np.degrees(slope_rad).astype(np.float32)


def compute_hillshade(
    elevation_m: np.ndarray,
    gsd_meters: float = 10.0,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> np.ndarray:
    """Compute analytical hillshade [0, 1] from DEM elevation."""
    dz_dy, dz_dx = np.gradient(elevation_m.astype(np.float32), gsd_meters)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(-dz_dx, dz_dy)
    az = np.radians(azimuth_deg)
    alt = np.radians(altitude_deg)
    shaded = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shaded, 0.0, 1.0).astype(np.float32)


def select_modality_channels(
    stack: np.ndarray,
    modality: Literal["s2_only", "s2_s1", "s2_s1_dem"] = "s2_s1_dem",
) -> np.ndarray:
    """Slice a 12-channel CryoRisk stack (C, H, W) to the requested sensor modality."""
    if modality not in MODALITY_CHANNELS:
        raise ValueError(f"Unknown modality '{modality}'. Choose from {list(MODALITY_CHANNELS)}.")
    idx = MODALITY_CHANNELS[modality]
    if stack.shape[0] < max(idx) + 1:
        raise ValueError(
            f"Stack has {stack.shape[0]} channels, but modality '{modality}' needs >= {max(idx) + 1}."
        )
    return stack[idx]


def normalize_multimodal_stack(stack: np.ndarray) -> np.ndarray:
    """Normalize CryoRisk 12-channel stack (C, H, W) to stable neural-network ranges."""
    out = np.nan_to_num(stack.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    # Optical reflectance bands B2..B12 expected in [0, 1] (scale down if uint16 0..10000)
    for ch in range(min(6, out.shape[0])):
        if np.nanmax(out[ch]) > 2.0:
            out[ch] = np.clip(out[ch] / 10000.0, 0.0, 1.0)
        else:
            out[ch] = np.clip(out[ch], 0.0, 1.0)
    # NDSI, NDWI in [-1, 1] -> [0, 1]
    for ch in (6, 7):
        if ch < out.shape[0]:
            out[ch] = np.clip((out[ch] + 1.0) * 0.5, 0.0, 1.0)
    # Sentinel-1 VV/VH dB [-30, 5] -> [0, 1]
    for ch in (8, 9):
        if ch < out.shape[0]:
            if np.nanmin(out[ch]) < -1.0:
                out[ch] = np.clip((out[ch] + 30.0) / 35.0, 0.0, 1.0)
            else:
                out[ch] = np.clip(out[ch], 0.0, 1.0)
    # DEM elevation (meters) -> scaled by [0, 8850m]
    if out.shape[0] > 10:
        if np.nanmax(out[10]) > 2.0:
            out[10] = np.clip(out[10] / 8850.0, 0.0, 1.0)
    # DEM slope (degrees 0..90) -> [0, 1]
    if out.shape[0] > 11:
        if np.nanmax(out[11]) > 1.5:
            out[11] = np.clip(out[11] / 90.0, 0.0, 1.0)
    return out


def to_rgb_uint8(
    stack: np.ndarray,
    bands: tuple[int, int, int] = (2, 1, 0),
    percentile_clip: tuple[float, float] = (2.0, 98.0),
) -> np.ndarray:
    """Convert a (C, H, W) multispectral stack into a display/detector-ready (H, W, 3) uint8 RGB."""
    rgb = np.stack([stack[b] for b in bands], axis=-1).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0)
    lo, hi = np.percentile(rgb, percentile_clip)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    rgb = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)
    return (rgb * 255.0).round().astype(np.uint8)
