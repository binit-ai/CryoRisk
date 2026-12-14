"""NeRD (Normalised Radon Transform Damage) crevasse detector and slope-filtered meltwater detector."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, gaussian_filter, label
from skimage.transform import radon


def compute_nerd_damage_map(
    intensity_image: np.ndarray,
    glacier_mask: np.ndarray | None = None,
    window_size: int = 24,
    step: int = 6,
    num_angles: int = 18,
) -> np.ndarray:
    """Compute a Normalized Radon Transform Damage (NeRD) score map in [0, 1].

    Highlights oriented linear crevasse/fracture patterns by measuring directional
    sinogram peak prominence across angles inside sliding windows, normalized by
    background signal level (inspired by Izeboud & Lhermitte, 2023).
    """
    img = np.nan_to_num(intensity_image.astype(np.float32), nan=0.0)
    # High-pass enhance sharp fracture edges relative to smooth glacier albedo
    smooth = gaussian_filter(img, sigma=2.5)
    highpass = np.abs(img - smooth)

    h, w = img.shape
    half = window_size // 2
    theta = np.linspace(0.0, 180.0, num_angles, endpoint=False)

    # Circular window mask to prevent square corner bias in the Radon transform
    yy, xx = np.ogrid[-half : window_size - half, -half : window_size - half]
    circle = (xx * xx + yy * yy) <= (half * half)

    damage = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    for r in range(half, h - half, step):
        for c in range(half, w - half, step):
            if glacier_mask is not None and not glacier_mask[r, c]:
                continue
            patch = highpass[r - half : r - half + window_size, c - half : c - half + window_size]
            if patch.shape != circle.shape:
                continue
            masked_patch = patch * circle
            patch_energy = float(np.mean(masked_patch))
            if patch_energy < 1e-4:
                continue

            sinogram = radon(masked_patch, theta=theta, circle=True)
            # Linear crevasses produce strong peak-to-peak contrast along one projection angle
            col_span = np.max(sinogram, axis=0) - np.min(sinogram, axis=0)
            best_span = float(np.max(col_span))
            median_span = float(np.median(col_span)) + 1e-6
            # Combine anisotropy ratio with absolute edge contrast
            anisotropy = max(0.0, (best_span / median_span) - 1.0)
            score = anisotropy * patch_energy * 4.0

            r0, r1 = max(0, r - step), min(h, r + step)
            c0, c1 = max(0, c - step), min(w, c + step)
            damage[r0:r1, c0:c1] += score
            counts[r0:r1, c0:c1] += 1.0

    valid = counts > 0
    damage[valid] /= counts[valid]
    if glacier_mask is not None:
        damage = np.where(glacier_mask, damage, 0.0)

    # Smooth and normalize robustly to [0, 1]
    damage = gaussian_filter(damage, sigma=2.0)
    scale = float(np.percentile(damage[damage > 0], 98)) if np.any(damage > 0) else 1.0
    if scale > 1e-6:
        damage = np.clip(damage / scale, 0.0, 1.0)
    return damage.astype(np.float32)


def _extract_component_boxes(
    binary_mask: np.ndarray,
    min_pixels: int = 8,
    pad_px: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Extract (x1, y1, x2, y2) bounding boxes from connected components."""
    h, w = binary_mask.shape
    labeled, n_comp = label(binary_mask)
    boxes: list[tuple[int, int, int, int]] = []
    for comp_id in range(1, n_comp + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(ys) < min_pixels:
            continue
        x1 = max(0, int(xs.min()) - pad_px)
        y1 = max(0, int(ys.min()) - pad_px)
        x2 = min(w - 1, int(xs.max()) + pad_px)
        y2 = min(h - 1, int(ys.max()) + pad_px)
        if (x2 - x1) >= 3 and (y2 - y1) >= 3:
            boxes.append((x1, y1, x2, y2))
    return boxes


def detect_crevasse_candidates(
    stack: np.ndarray,
    glacier_mask: np.ndarray | None = None,
    window_size: int = 24,
    damage_threshold: float = 0.35,
    min_pixels: int = 16,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Combine optical NIR/Green contrast + Sentinel-1 VV backscatter for NeRD crevasse detection.

    Returns (damage_map, binary_crevasse_zone_mask, candidate_boxes_xyxy).
    """
    # Fuse optical NIR band (index 3) and normalized SAR VV roughness (index 8)
    nir = stack[3].astype(np.float32)
    s1_vv = stack[8].astype(np.float32)
    s1_norm = np.clip((s1_vv + 30.0) / 35.0, 0.0, 1.0) if np.nanmin(s1_vv) < -1.0 else s1_vv
    fused = 0.65 * nir + 0.35 * s1_norm

    # Erode glacier mask slightly so the high-contrast glacier/rock perimeter isn't flagged as a crevasse
    interior_mask = (
        binary_erosion(glacier_mask, structure=np.ones((11, 11)))
        if glacier_mask is not None
        else None
    )
    damage_map = compute_nerd_damage_map(
        fused,
        glacier_mask=interior_mask,
        window_size=window_size,
    )
    raw_mask = damage_map >= damage_threshold
    cleaned = binary_opening(raw_mask, structure=np.ones((3, 3)))
    cleaned = binary_closing(cleaned, structure=np.ones((5, 5)))
    if interior_mask is not None:
        cleaned &= interior_mask

    boxes = _extract_component_boxes(cleaned, min_pixels=min_pixels, pad_px=2)
    return damage_map, cleaned.astype(bool), boxes


def detect_meltwater_candidates(
    stack: np.ndarray,
    glacier_mask: np.ndarray | None = None,
    ndwi_threshold: float = 0.25,
    max_slope_deg: float = 6.0,
    max_s1_vv_db: float = -15.0,
    min_pixels: int = 4,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Identify meltwater pools via NDWI + flat DEM slope + low SAR specular backscatter.

    Rejects dark mountain shadows on steep terrain (> max_slope_deg) that fool optical-only NDWI.
    """
    ndwi = stack[7].astype(np.float32)
    s1_vv = stack[8].astype(np.float32)
    dem_slope = stack[11].astype(np.float32)

    optical_water = ndwi >= ndwi_threshold
    flat_terrain = dem_slope <= max_slope_deg
    # Apply SAR specular check when Sentinel-1 is in dB units
    if float(np.nanmin(s1_vv)) < -1.0:
        sar_water = s1_vv <= max_s1_vv_db
        candidate = optical_water & flat_terrain & sar_water
    else:
        candidate = optical_water & flat_terrain

    if glacier_mask is not None:
        candidate &= glacier_mask

    cleaned = binary_closing(candidate, structure=np.ones((3, 3)))
    cleaned = binary_opening(cleaned, structure=np.ones((2, 2)))
    boxes = _extract_component_boxes(cleaned, min_pixels=min_pixels, pad_px=2)
    return cleaned.astype(bool), boxes
