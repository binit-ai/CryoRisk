"""2D glacier surface strain-rate tensor derived from sub-pixel velocity gradients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from cryorisk.velocity.correlator import VelocityField


@dataclass(slots=True)
class StrainRateField:
    """2D ice deformation rates (1/yr) quantifying stretching, shear, and crevasse-opening stress."""

    exx_yr: np.ndarray                  # dvx / dx
    eyy_yr: np.ndarray                  # dvy / dy
    exy_yr: np.ndarray                  # 0.5 * (dvx/dy + dvy/dx)
    dilatation_yr: np.ndarray           # exx + eyy (> 0 means stretching / opening)
    max_principal_strain_yr: np.ndarray # largest eigenvalue (tensile strain driving crevasses)
    effective_strain_yr: np.ndarray     # sqrt(0.5*(exx^2 + eyy^2) + exy^2)


def _smooth_nan_field(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian smoothing that ignores NaN entries without zero-bleed."""
    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    if sigma <= 0.0:
        return filled
    num = gaussian_filter(filled, sigma=sigma)
    den = gaussian_filter(valid, sigma=sigma)
    return np.where(den > 1e-4, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def compute_strain_rate_field(
    field: VelocityField,
    smoothing_sigma: float = 1.0,
) -> StrainRateField:
    """Compute the 2D strain-rate tensor (1/yr) from gridded (vx_m_yr, vy_m_yr) velocities."""
    vx = _smooth_nan_field(field.vx_m_yr, sigma=smoothing_sigma)
    vy = _smooth_nan_field(field.vy_m_yr, sigma=smoothing_sigma)
    ds = float(field.grid_spacing_m)

    # np.gradient returns [d/drow (y), d/dcol (x)]
    dvx_dy, dvx_dx = np.gradient(vx, ds)
    dvy_dy, dvy_dx = np.gradient(vy, ds)

    exx = dvx_dx.astype(np.float32)
    eyy = dvy_dy.astype(np.float32)
    exy = (0.5 * (dvx_dy + dvy_dx)).astype(np.float32)

    dilatation = (exx + eyy).astype(np.float32)
    mean_normal = 0.5 * (exx + eyy)
    shear_radius = np.sqrt((0.5 * (exx - eyy)) ** 2 + exy**2)
    max_principal = (mean_normal + shear_radius).astype(np.float32)
    effective = np.sqrt(0.5 * (exx**2 + eyy**2) + exy**2).astype(np.float32)

    # Mask out invalid velocity nodes
    invalid = ~field.valid_mask
    for arr in (exx, eyy, exy, dilatation, max_principal, effective):
        arr[invalid] = np.nan

    return StrainRateField(
        exx_yr=exx,
        eyy_yr=eyy,
        exy_yr=exy,
        dilatation_yr=dilatation,
        max_principal_strain_yr=max_principal,
        effective_strain_yr=effective,
    )
