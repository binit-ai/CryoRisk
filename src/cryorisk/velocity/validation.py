"""3-Layer Velocity Validation: (1) Synthetic Sub-Pixel Shifts, (2) Bedrock 0-Check, (3) ITS_LIVE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import fourier_shift, gaussian_filter, map_coordinates

from cryorisk.velocity.correlator import VelocityField, estimate_surface_velocity
from cryorisk.velocity.filtering import filter_velocity_field


@dataclass(slots=True)
class SyntheticTestMetrics:
    scenario: str
    rmse_px: float
    mae_px: float
    bias_dx_px: float
    bias_dy_px: float
    valid_ratio: float
    passed: bool


@dataclass(slots=True)
class SyntheticValidationReport:
    method: str
    scenarios: list[SyntheticTestMetrics]
    overall_passed: bool

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "overall_passed": self.overall_passed,
            "scenarios": [
                {
                    "scenario": s.scenario,
                    "rmse_px": round(s.rmse_px, 4),
                    "mae_px": round(s.mae_px, 4),
                    "bias_dx_px": round(s.bias_dx_px, 4),
                    "bias_dy_px": round(s.bias_dy_px, 4),
                    "valid_ratio": round(s.valid_ratio, 4),
                    "passed": s.passed,
                }
                for s in self.scenarios
            ],
        }


@dataclass(slots=True)
class StableTerrainReport:
    """Off-glacier bedrock validation: true velocity on solid rock is 0 m/yr."""

    bedrock_samples: int
    median_speed_m_yr: float
    rmse_speed_m_yr: float
    bias_vx_m_yr: float
    bias_vy_m_yr: float
    passed: bool


@dataclass(slots=True)
class VelocityCrossValidationReport:
    """Comparison between CryoRisk velocities and NASA ITS_LIVE / reference ground truth."""

    n_matched: int
    r2: float
    pearson_r: float
    rmse_m_yr: float
    mae_m_yr: float
    bias_m_yr: float


def _generate_textured_surface(height: int = 192, width: int = 192, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fine = gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=1.0)
    medium = gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=2.5)
    return (0.65 * fine + 0.35 * medium).astype(np.float32)


def _evaluate_against_truth(
    field: VelocityField,
    true_dx_grid: np.ndarray,
    true_dy_grid: np.ndarray,
    scenario: str,
    max_rmse_px: float,
) -> SyntheticTestMetrics:
    valid = field.valid_mask & np.isfinite(field.dx_px) & np.isfinite(field.dy_px)
    valid_ratio = float(valid.mean())
    if not np.any(valid):
        return SyntheticTestMetrics(scenario, float("inf"), float("inf"), float("nan"), float("nan"), 0.0, False)

    err_x = field.dx_px[valid] - true_dx_grid[valid]
    err_y = field.dy_px[valid] - true_dy_grid[valid]
    err_mag = np.hypot(err_x, err_y)
    rmse = float(np.sqrt(np.mean(err_mag**2)))
    mae = float(np.mean(err_mag))
    bias_x = float(np.mean(err_x))
    bias_y = float(np.mean(err_y))
    return SyntheticTestMetrics(
        scenario=scenario,
        rmse_px=rmse,
        mae_px=mae,
        bias_dx_px=bias_x,
        bias_dy_px=bias_y,
        valid_ratio=valid_ratio,
        passed=(rmse <= max_rmse_px and valid_ratio >= 0.70),
    )


def run_synthetic_displacement_benchmark(
    method: Literal["ncc_parabolic", "fft_upsampled"] = "fft_upsampled",
    seed: int = 123,
) -> SyntheticValidationReport:
    """Validate sub-pixel correlator accuracy against three known ground-truth displacement tests."""
    rng = np.random.default_rng(seed)
    base = _generate_textured_surface(192, 192, seed=seed)
    scenarios: list[SyntheticTestMetrics] = []

    # Scenario 1: Exact uniform sub-pixel Fourier shift (+1.37 px in x, -2.64 px in y)
    shift_x, shift_y = 1.37, -2.64
    shifted_uniform = np.fft.ifftn(fourier_shift(np.fft.fftn(base), shift=(shift_y, shift_x))).real.astype(
        np.float32
    )
    field_u = estimate_surface_velocity(
        base, shifted_uniform, dt_days=182.5, chip_size=32, search_radius=8, step_size=12, method=method
    )
    field_u = filter_velocity_field(field_u, min_correlation=0.3, min_snr=1.5)
    scenarios.append(
        _evaluate_against_truth(
            field_u,
            np.full_like(field_u.dx_px, shift_x),
            np.full_like(field_u.dy_px, shift_y),
            scenario="uniform_subpixel_fourier_shift",
            max_rmse_px=0.15,
        )
    )

    # Scenario 2: Spatially varying parabolic glacier channel flow (0 at walls, 3.25 px at center)
    h, w = base.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w / 2.0) / (w * 0.38)
    true_dy_full = (3.25 * np.clip(1.0 - xn**2, 0.0, 1.0)).astype(np.float32)
    true_dx_full = (0.45 * np.sin(np.pi * yy / h) * np.clip(1.0 - xn**2, 0.0, 1.0)).astype(np.float32)
    src_y = np.clip(yy - true_dy_full, 0.0, h - 1.0)
    src_x = np.clip(xx - true_dx_full, 0.0, w - 1.0)
    warped_flow = map_coordinates(base, [src_y, src_x], order=3, mode="nearest").astype(np.float32)

    field_f = estimate_surface_velocity(
        base, warped_flow, dt_days=182.5, chip_size=32, search_radius=8, step_size=12, method=method
    )
    field_f = filter_velocity_field(field_f, min_correlation=0.3, min_snr=1.5)
    grid_rows, grid_cols = np.meshgrid(field_f.rows, field_f.cols, indexing="ij")
    scenarios.append(
        _evaluate_against_truth(
            field_f,
            true_dx_full[grid_rows, grid_cols],
            true_dy_full[grid_rows, grid_cols],
            scenario="parabolic_glacier_flow_field",
            max_rmse_px=0.25,
        )
    )

    # Scenario 3: Noise + multiplicative SAR-like speckle resilience test (+0.62 px, +1.85 px)
    nx_shift, ny_shift = 0.62, 1.85
    shifted_clean = np.fft.ifftn(fourier_shift(np.fft.fftn(base), shift=(ny_shift, nx_shift))).real.astype(
        np.float32
    )
    noisy_t1 = base * (1.0 + rng.normal(0.0, 0.08, base.shape)) + rng.normal(0.0, 0.12, base.shape)
    noisy_t2 = shifted_clean * (1.0 + rng.normal(0.0, 0.08, base.shape)) + rng.normal(0.0, 0.12, base.shape)
    field_n = estimate_surface_velocity(
        noisy_t1.astype(np.float32),
        noisy_t2.astype(np.float32),
        dt_days=182.5,
        chip_size=32,
        search_radius=8,
        step_size=12,
        method=method,
    )
    field_n = filter_velocity_field(field_n, min_correlation=0.25, min_snr=1.4)
    scenarios.append(
        _evaluate_against_truth(
            field_n,
            np.full_like(field_n.dx_px, nx_shift),
            np.full_like(field_n.dy_px, ny_shift),
            scenario="noisy_speckle_subpixel_shift",
            max_rmse_px=0.25,
        )
    )

    return SyntheticValidationReport(
        method=method,
        scenarios=scenarios,
        overall_passed=all(s.passed for s in scenarios),
    )


def evaluate_stable_terrain_bias(
    field: VelocityField,
    max_median_speed_m_yr: float = 5.0,
) -> StableTerrainReport:
    """Validate that solid bedrock outside the glacier boundary shows ~0 m/yr movement."""
    bedrock = field.valid_mask & (~field.on_glacier) & np.isfinite(field.speed_m_yr)
    count = int(bedrock.sum())
    if count == 0:
        return StableTerrainReport(0, float("nan"), float("nan"), float("nan"), float("nan"), False)

    speeds = field.speed_m_yr[bedrock]
    vx = field.vx_m_yr[bedrock]
    vy = field.vy_m_yr[bedrock]
    med_speed = float(np.median(speeds))
    rmse_speed = float(np.sqrt(np.mean(speeds**2)))
    return StableTerrainReport(
        bedrock_samples=count,
        median_speed_m_yr=round(med_speed, 3),
        rmse_speed_m_yr=round(rmse_speed, 3),
        bias_vx_m_yr=round(float(np.mean(vx)), 3),
        bias_vy_m_yr=round(float(np.mean(vy)), 3),
        passed=med_speed <= max_median_speed_m_yr,
    )


def cross_validate_with_reference_velocity(
    field: VelocityField,
    ref_speed_m_yr_full: np.ndarray,
) -> VelocityCrossValidationReport:
    """Cross-validate CryoRisk glacier speeds against NASA ITS_LIVE / ground-truth speed raster."""
    grid_rows, grid_cols = np.meshgrid(field.rows, field.cols, indexing="ij")
    ref_sampled = ref_speed_m_yr_full[grid_rows, grid_cols]

    mask = field.valid_mask & field.on_glacier & np.isfinite(field.speed_m_yr) & np.isfinite(ref_sampled)
    n = int(mask.sum())
    if n < 3:
        return VelocityCrossValidationReport(n, 0.0, 0.0, float("nan"), float("nan"), float("nan"))

    pred = field.speed_m_yr[mask].astype(np.float64)
    ref = ref_sampled[mask].astype(np.float64)
    err = pred - ref

    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))

    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
    pearson = float(np.corrcoef(pred, ref)[0, 1]) if np.std(pred) > 1e-8 and np.std(ref) > 1e-8 else 0.0

    return VelocityCrossValidationReport(
        n_matched=n,
        r2=round(r2, 4),
        pearson_r=round(pearson, 4),
        rmse_m_yr=round(rmse, 3),
        mae_m_yr=round(mae, 3),
        bias_m_yr=round(bias, 3),
    )
