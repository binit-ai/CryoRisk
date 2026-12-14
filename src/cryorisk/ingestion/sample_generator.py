"""Physically coherent multi-temporal Khumbu/Imja sample GeoTIFF generator for offline runs & tests.

Creates georeferenced 12-band S2+S1+DEM GeoTIFFs in EPSG:32645 (UTM 45N, Everest/Khumbu)
with:
  - Clean upper snow/ice + rocky debris-covered lower tongue (testing S2+S1+DEM fusion)
  - Steep surrounding valley walls + dark shadow zones (testing slope-based shadow rejection)
  - Expanding supraglacial meltwater pools across timestamps
  - High-strain linear crevasse fields
  - Exact sub-pixel glacier surface advection + zero movement on surrounding solid bedrock
  - RGI 7.0 (~2000) reference polygon showing realistic glacier terminus retreat
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.transform import Affine, from_origin
from scipy.ndimage import gaussian_filter, map_coordinates
from shapely.geometry import shape
from shapely.ops import unary_union

from cryorisk.ingestion.gee_client import SceneArtifact
from cryorisk.ingestion.preprocessing import (
    BAND_NAMES,
    compute_ndsi,
    compute_ndwi,
    compute_slope_deg,
)


@dataclass(slots=True)
class SyntheticSceneGroundTruth:
    """Ground-truth masks, hazard boxes, and velocity fields for offline verification."""

    glacier_mask: np.ndarray            # (H, W) bool
    debris_mask: np.ndarray             # (H, W) bool
    meltwater_mask: np.ndarray          # (H, W) bool
    crevasse_mask: np.ndarray           # (H, W) bool
    true_dx_px: np.ndarray              # (H, W) float32 displacement from t0 (px)
    true_dy_px: np.ndarray              # (H, W) float32 displacement from t0 (px)
    rgi_mask: np.ndarray                # (H, W) bool ~2000 reference footprint


def _build_khumbu_base_fields(
    height: int = 320,
    width: int = 320,
    gsd_m: float = 10.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / height
    xn = xx / width

    # Curved valley centerline running from upper-right (north-east headwall) to lower-left (terminus)
    center_x = 0.56 - 0.16 * np.sin(np.pi * yn) - 0.08 * (yn - 0.5)
    half_width = 0.17 + 0.05 * np.sin(np.pi * yn) - 0.06 * np.clip(yn - 0.65, 0.0, 1.0)
    dist_norm = np.abs(xn - center_x) / np.maximum(half_width, 0.05)

    # RGI ~2000 extent reaches down to yn = 0.88
    rgi_mask = (dist_norm <= 1.0) & (yn >= 0.08) & (yn <= 0.88)

    # DEM: realistic Khumbu valley glacier profile (~5480m upper basin to ~4920m terminus, ~8-10 deg),
    # with steep mountain ridges (28-45 deg) rising sharply outside the glacier valley
    valley_floor = 5480.0 - 560.0 * yn + 30.0 * (dist_norm**2)
    wall_rise = 560.0 * np.clip(dist_norm - 0.92, 0.0, 3.0) ** 1.35
    dem_elev = valley_floor + wall_rise + gaussian_filter(rng.normal(0, 12.0, (height, width)), 4.0)
    dem_elev = dem_elev.astype(np.float32)
    dem_slope = compute_slope_deg(dem_elev, gsd_meters=gsd_m)

    # Stable textured surface pattern (normalized to unit std for realistic Sentinel-2 SNR)
    fine_tex = gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=1.1)
    med_tex = gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=3.0)
    base_texture = (0.65 * fine_tex + 0.35 * med_tex).astype(np.float32)
    base_texture = (base_texture / (float(np.std(base_texture)) + 1e-6)).astype(np.float32)
    bedrock_texture = gaussian_filter(rng.normal(0.0, 1.0, (height, width)), sigma=1.4).astype(np.float32)
    bedrock_texture = (bedrock_texture / (float(np.std(bedrock_texture)) + 1e-6)).astype(np.float32)

    return {
        "yy": yy,
        "xx": xx,
        "yn": yn,
        "xn": xn,
        "center_x": center_x,
        "half_width": half_width,
        "dist_norm": dist_norm,
        "rgi_mask": rgi_mask,
        "dem_elev": dem_elev,
        "dem_slope": dem_slope,
        "base_texture": base_texture,
        "bedrock_texture": bedrock_texture,
    }


def _warp_texture(image: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Advect image forward by (dx, dy) pixels so feature at (y, x) moves to (y+dy, x+dx)."""
    h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    src_y = np.clip(yy - dy, 0.0, h - 1.0)
    src_x = np.clip(xx - dx, 0.0, w - 1.0)
    return map_coordinates(image, [src_y, src_x], order=3, mode="nearest").astype(np.float32)


def generate_sample_time_series(
    output_dir: str | Path,
    height: int = 320,
    width: int = 320,
    gsd_meters: float = 10.0,
    target_crs: str = "EPSG:32645",
    dates: list[str] | None = None,
    seed: int = 42,
) -> tuple[list[SceneArtifact], dict[str, SyntheticSceneGroundTruth]]:
    """Generate a 3-epoch georeferenced Khumbu/Imja Sentinel-2+Sentinel-1+DEM time series."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 7)

    if dates is None:
        dates = ["2024-10-15", "2025-04-15", "2025-10-15"]

    # Real UTM Zone 45N origin near Khumbu / Imja Glacier (approx 86.82°E, 28.01°N)
    origin_x = 482000.0
    origin_y = 3098000.0
    transform: Affine = from_origin(origin_x, origin_y, gsd_meters, gsd_meters)

    fields = _build_khumbu_base_fields(height=height, width=width, gsd_m=gsd_meters, seed=seed)
    yn = fields["yn"]
    xn = fields["xn"]
    dist_norm = fields["dist_norm"]
    rgi_mask = fields["rgi_mask"]
    dem_elev = fields["dem_elev"]
    dem_slope = fields["dem_slope"]

    # Export RGI 7.0 (~2000) reference polygon GeoJSON
    rgi_polys = [
        shape(geom)
        for geom, val in shapes(rgi_mask.astype(np.uint8), transform=transform)
        if val == 1
    ]
    rgi_geom = unary_union(rgi_polys)
    rgi_gdf = gpd.GeoDataFrame(
        [
            {
                "rgi_id": "RGI2000-v7.0-G-15-03733",
                "name": "Khumbu Glacier (Sample)",
                "region": "15_south_asia_east",
                "rgi_epoch_year": 2000,
                "geometry": rgi_geom,
            }
        ],
        crs=target_crs,
    )
    rgi_path = out_dir / "rgi_v7_baseline.geojson"
    rgi_gdf.to_crs("EPSG:4326").to_file(rgi_path, driver="GeoJSON")

    t0_dt = datetime.fromisoformat(dates[0])

    # Physical glacier surface velocity field (m/yr): fast parabolic channel flow down-valley (+y),
    # tapering to zero at valley margins & strictly 0.0 on bedrock!
    channel_profile = np.clip(1.0 - dist_norm**2, 0.0, 1.0)
    longitudinal_speed = 0.65 + 0.55 * np.exp(-((yn - 0.42) / 0.22) ** 2)
    speed_m_yr = 58.0 * channel_profile * longitudinal_speed
    # Slight lateral curve matching valley centerline derivative
    dcenter_dy = -0.16 * np.pi * np.cos(np.pi * yn) - 0.08
    vx_m_yr_base = speed_m_yr * np.clip(dcenter_dy * 0.28, -0.35, 0.35)
    vy_m_yr_base = speed_m_yr

    artifacts: list[SceneArtifact] = []
    ground_truths: dict[str, SyntheticSceneGroundTruth] = {}

    for step_idx, date_str in enumerate(dates):
        dt = datetime.fromisoformat(date_str)
        elapsed_years = (dt - t0_dt).days / 365.25

        # Progressive terminus retreat relative to ~2000 RGI baseline (yn_max shrinks from 0.84 -> 0.81)
        terminus_yn = 0.84 - 0.015 * step_idx
        glacier_mask = (dist_norm <= 0.96 - 0.008 * step_idx) & (yn >= 0.08) & (yn <= terminus_yn)
        # Debris-covered lower tongue (yn > 0.56): rock-mantled ice with low NDSI
        debris_mask = glacier_mask & (yn >= 0.56)
        clean_ice_mask = glacier_mask & (~debris_mask)

        # Cumulative sub-pixel displacement since t0 (pixels)
        dx_px = np.where(glacier_mask, (vx_m_yr_base * elapsed_years) / gsd_meters, 0.0).astype(np.float32)
        dy_px = np.where(glacier_mask, (vy_m_yr_base * elapsed_years) / gsd_meters, 0.0).astype(np.float32)

        advected_ice_tex = _warp_texture(fields["base_texture"], dx_px, dy_px)
        scene_tex = np.where(glacier_mask, advected_ice_tex, fields["bedrock_texture"])

        # Expanding supraglacial meltwater pools on the low-slope ablation tongue
        pool_specs = [
            (0.64, 0.44, 0.022 + 0.004 * step_idx, 0.018 + 0.003 * step_idx),
            (0.72, 0.47, 0.026 + 0.005 * step_idx, 0.020 + 0.004 * step_idx),
            (0.58, 0.41, 0.017 + 0.003 * step_idx, 0.015 + 0.002 * step_idx),
            (0.77, 0.49, 0.020 + 0.004 * step_idx, 0.016 + 0.003 * step_idx),
        ]
        meltwater_mask = np.zeros((height, width), dtype=bool)
        for py, px, ry, rx in pool_specs:
            ell = (((yn - py) / ry) ** 2 + ((xn - px) / rx) ** 2) <= 1.0
            meltwater_mask |= ell & glacier_mask
        # Flatten DEM inside meltwater pools (realistic flat water surface)
        local_dem_slope = np.where(meltwater_mask, np.minimum(dem_slope, 2.0), dem_slope).astype(np.float32)

        # Steep optical shadow trap off-glacier (high slope > 22 deg, dark optical, NOT real water!)
        shadow_trap = (~glacier_mask) & (dem_slope > 22.0) & (xn > 0.72) & (yn > 0.25) & (yn < 0.60)

        # Linear crevasse fields in the high-strain icefall (yn ~ 0.32..0.52) and shear zone (yn ~ 0.60..0.70)
        # Advect crevasse phase with physical glacier flow (dx_px, dy_px)
        crevasse_zones = [
            (0.35, 0.48, 0.36, 0.56),  # Upper icefall crevasse zone (y0, y1, x0, x1)
            (0.59, 0.69, 0.38, 0.50),  # Mid-glacier tensile/meltwater overlap zone!
        ]
        crevasse_mask = np.zeros((height, width), dtype=bool)
        for y0, y1, x0, x1 in crevasse_zones:
            in_zone = glacier_mask & (~meltwater_mask) & (yn >= y0) & (yn <= y1) & (xn >= x0) & (xn <= x1)
            # Crisp parallel linear fracture stripes advected with local ice displacement
            adv_y = fields["yy"] - dy_px
            adv_x = fields["xx"] - dx_px
            coord = adv_y * np.cos(0.32) + adv_x * np.sin(0.32)
            stripes = np.sin(2.0 * np.pi * coord / 6.5) > (0.68 - 0.04 * step_idx)
            crevasse_mask |= in_zone & stripes

        # Synthesize physically plausible Sentinel-2 reflectance bands [0, 1]
        def noise(scale: float) -> np.ndarray:
            return rng.normal(0.0, scale, (height, width)).astype(np.float32)
        tex_mod = 0.08 * scene_tex

        # Start with surrounding alpine rock/moraine reflectance
        b2 = np.clip(0.18 + tex_mod + noise(0.012), 0.02, 0.98)
        b3 = np.clip(0.20 + tex_mod + noise(0.012), 0.02, 0.98)
        b4 = np.clip(0.22 + tex_mod + noise(0.012), 0.02, 0.98)
        b8 = np.clip(0.25 + tex_mod + noise(0.012), 0.02, 0.98)
        b11 = np.clip(0.27 + 0.5 * tex_mod + noise(0.012), 0.02, 0.98)
        b12 = np.clip(0.24 + 0.5 * tex_mod + noise(0.012), 0.02, 0.98)

        # Clean snow & glacier ice: high visible/NIR, very low SWIR -> high NDSI (~0.75)
        b2 = np.where(clean_ice_mask, np.clip(0.72 + 0.11 * scene_tex + noise(0.015), 0.35, 0.98), b2)
        b3 = np.where(clean_ice_mask, np.clip(0.75 + 0.11 * scene_tex + noise(0.015), 0.35, 0.98), b3)
        b4 = np.where(clean_ice_mask, np.clip(0.74 + 0.11 * scene_tex + noise(0.015), 0.35, 0.98), b4)
        b8 = np.where(clean_ice_mask, np.clip(0.68 + 0.12 * scene_tex + noise(0.015), 0.30, 0.96), b8)
        b11 = np.where(clean_ice_mask, np.clip(0.10 + 0.03 * scene_tex + noise(0.010), 0.02, 0.30), b11)
        b12 = np.where(clean_ice_mask, np.clip(0.08 + 0.03 * scene_tex + noise(0.010), 0.02, 0.25), b12)

        # Debris-covered glacier tongue: rocky optical appearance (intentionally close to moraine!)
        b2 = np.where(debris_mask, np.clip(0.21 + 0.09 * scene_tex + noise(0.014), 0.05, 0.60), b2)
        b3 = np.where(debris_mask, np.clip(0.23 + 0.09 * scene_tex + noise(0.014), 0.05, 0.60), b3)
        b4 = np.where(debris_mask, np.clip(0.24 + 0.09 * scene_tex + noise(0.014), 0.05, 0.60), b4)
        b8 = np.where(debris_mask, np.clip(0.24 + 0.10 * scene_tex + noise(0.014), 0.05, 0.60), b8)
        b11 = np.where(debris_mask, np.clip(0.21 + 0.06 * scene_tex + noise(0.014), 0.05, 0.55), b11)
        b12 = np.where(debris_mask, np.clip(0.19 + 0.06 * scene_tex + noise(0.014), 0.05, 0.50), b12)

        # Meltwater pools: bright blue-green vs very low NIR/SWIR -> high NDWI (> 0.45)
        b2 = np.where(meltwater_mask, np.clip(0.26 + noise(0.010), 0.12, 0.40), b2)
        b3 = np.where(meltwater_mask, np.clip(0.28 + noise(0.010), 0.14, 0.42), b3)
        b4 = np.where(meltwater_mask, np.clip(0.14 + noise(0.010), 0.05, 0.25), b4)
        b8 = np.where(meltwater_mask, np.clip(0.05 + noise(0.008), 0.01, 0.12), b8)
        b11 = np.where(meltwater_mask, np.clip(0.03 + noise(0.006), 0.01, 0.09), b11)
        b12 = np.where(meltwater_mask, np.clip(0.02 + noise(0.006), 0.01, 0.08), b12)

        # Mountain shadow trap: dark with slightly blue-biased scatter (mimics water in pure optical!)
        b2 = np.where(shadow_trap, np.clip(0.12 + noise(0.008), 0.04, 0.22), b2)
        b3 = np.where(shadow_trap, np.clip(0.11 + noise(0.008), 0.04, 0.20), b3)
        b4 = np.where(shadow_trap, np.clip(0.07 + noise(0.008), 0.02, 0.15), b4)
        b8 = np.where(shadow_trap, np.clip(0.05 + noise(0.008), 0.01, 0.12), b8)

        # Crevasse fractures: sharp deep dark shadow lines cutting across bright ice/debris
        b2 = np.where(crevasse_mask, np.clip(b2 * 0.28, 0.02, 0.25), b2)
        b3 = np.where(crevasse_mask, np.clip(b3 * 0.26, 0.02, 0.24), b3)
        b4 = np.where(crevasse_mask, np.clip(b4 * 0.22, 0.02, 0.22), b4)
        b8 = np.where(crevasse_mask, np.clip(b8 * 0.20, 0.02, 0.20), b8)

        ndsi = compute_ndsi(b3, b11)
        ndwi = compute_ndwi(b3, b8)

        # Synthesize Sentinel-1 SAR VV / VH backscatter (dB):
        # Smooth water -> specular low backscatter (-22 dB);
        # Clean ice -> moderate (-11 dB); debris-covered ice -> distinct rough backscatter (-6.5 dB);
        # Surrounding rock -> (-12.5 dB); crevasses -> strong corner-reflector spike (-3.0 dB)
        s1_vv = np.full((height, width), -12.5, dtype=np.float32) + 1.4 * scene_tex + noise(0.9)
        s1_vh = np.full((height, width), -19.0, dtype=np.float32) + 1.2 * scene_tex + noise(0.9)

        s1_vv = np.where(clean_ice_mask, -10.5 + 1.3 * scene_tex + noise(0.8), s1_vv)
        s1_vh = np.where(clean_ice_mask, -16.5 + 1.1 * scene_tex + noise(0.8), s1_vh)
        s1_vv = np.where(debris_mask, -6.2 + 1.4 * scene_tex + noise(0.8), s1_vv)
        s1_vh = np.where(debris_mask, -12.2 + 1.2 * scene_tex + noise(0.8), s1_vh)
        s1_vv = np.where(meltwater_mask, -22.5 + noise(0.7), s1_vv)
        s1_vh = np.where(meltwater_mask, -26.5 + noise(0.7), s1_vh)
        s1_vv = np.where(crevasse_mask, -2.5 + noise(0.7), s1_vv)
        s1_vh = np.where(crevasse_mask, -9.0 + noise(0.7), s1_vh)

        stack = np.stack(
            [b2, b3, b4, b8, b11, b12, ndsi, ndwi, s1_vv, s1_vh, dem_elev, local_dem_slope],
            axis=0,
        ).astype(np.float32)

        scene_id = f"khumbu_imja_{date_str.replace('-', '')}"
        tif_path = out_dir / f"{scene_id}.tif"

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": stack.shape[0],
            "dtype": "float32",
            "crs": target_crs,
            "transform": transform,
            "tiled": True,
            "compress": "deflate",
        }
        with rasterio.open(tif_path, "w", **profile) as dst:
            dst.write(stack)
            for idx, bname in enumerate(BAND_NAMES, start=1):
                dst.set_band_description(idx, bname)

        meta = {
            "scene_id": scene_id,
            "acquired_at": f"{date_str}T05:00:00Z",
            "sensor": "S2_S1_DEM",
            "cloud_cover_pct": float(round(3.5 + 1.2 * step_idx, 2)),
            "gsd_meters": gsd_meters,
            "target_crs": target_crs,
            "bands": list(BAND_NAMES),
            "source": "cryorisk_physical_sample_khumbu",
        }
        meta_path = out_dir / f"{scene_id}.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Save ground-truth arrays alongside for reproducible verification
        np.savez_compressed(
            out_dir / f"{scene_id}.gt.npz",
            glacier_mask=glacier_mask,
            debris_mask=debris_mask,
            meltwater_mask=meltwater_mask,
            crevasse_mask=crevasse_mask,
            true_dx_px=dx_px,
            true_dy_px=dy_px,
            rgi_mask=rgi_mask,
        )

        artifacts.append(
            SceneArtifact(
                scene_id=scene_id,
                acquired_at=meta["acquired_at"],
                geotiff_path=tif_path,
                metadata_path=meta_path,
                rgi_baseline_path=rgi_path,
                cloud_cover_pct=meta["cloud_cover_pct"],
                gsd_meters=gsd_meters,
            )
        )
        ground_truths[scene_id] = SyntheticSceneGroundTruth(
            glacier_mask=glacier_mask,
            debris_mask=debris_mask,
            meltwater_mask=meltwater_mask,
            crevasse_mask=crevasse_mask,
            true_dx_px=dx_px,
            true_dy_px=dy_px,
            rgi_mask=rgi_mask,
        )

    return artifacts, ground_truths
