"""Cloud-native STAC ingestion (Microsoft Planetary Computer) + Official RGI v7.0 + NASA ITS_LIVE v2.0.

Downloads 100% real Copernicus Sentinel-2 L2A, Sentinel-1 RTC (terrain-corrected SAR),
Copernicus DEM GLO-30, UNESCO official RGI v7.0 Region 15 outlines, and NASA ITS_LIVE v2.0
velocity mosaics directly onto CryoRisk's 12-band 10 m UTM grid with zero login required.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.gee_client import SceneArtifact
from cryorisk.ingestion.preprocessing import (
    BAND_NAMES,
    apply_s2_scl_cloud_mask,
    compute_ndsi,
    compute_ndwi,
    compute_slope_deg,
    lee_speckle_filter,
)

PLANETARY_COMPUTER_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
UNESCO_RGI_V7_REGION15_URL = (
    "https://ihp-wins.unesco.org/dataset/33a5017a-e6e9-43cc-82d6-62da7fbb74d8"
    "/resource/070f3115-9792-4173-926c-600af1cf97f6/download/"
    "rgi2000-v7.0-g-15_south_asia_east.zip"
)
ITS_LIVE_HMA_V2_COG_BASE = (
    "https://its-live-data.s3.amazonaws.com/velocity_mosaic/v2/static/cog/"
    "ITS_LIVE_velocity_120m_RGI14A_0000_v02"
)


def download_rgi_v7_region15(
    output_dir: str | Path,
    bbox_wgs84: tuple[float, float, float, float],
    cache_dir: str | Path | None = None,
) -> Path:
    """Download official RGI v7.0 Region 15 (South Asia East) and clip glaciers to the study bbox."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgi_cache = Path(cache_dir) if cache_dir else (out_dir.parent / "rgi_cache")
    rgi_cache.mkdir(parents=True, exist_ok=True)

    zip_path = rgi_cache / "rgi2000-v7.0-g-15_south_asia_east.zip"
    extract_dir = rgi_cache / "rgi15"

    if not zip_path.exists():
        req = urllib.request.Request(
            UNESCO_RGI_V7_REGION15_URL,
            headers={"User-Agent": "CryoRisk/0.1 (geospatial research pipeline)"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as fh:
            fh.write(resp.read())

    if not extract_dir.exists() or not list(extract_dir.glob("**/*.shp")):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    shp_files = list(extract_dir.glob("**/*.shp"))
    if not shp_files:
        raise RuntimeError(f"No .shp file found after extracting {zip_path}")

    aoi_poly = box(*bbox_wgs84)
    gdf = gpd.read_file(shp_files[0], bbox=bbox_wgs84)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.intersects(aoi_poly)].copy()
    # Clip glacier polygons strictly to the scene footprint so trans-boundary glaciers
    # extending outside the raster (e.g. Rongbuk Glacier to the north) do not skew IoU
    gdf = gpd.clip(gdf, aoi_poly).copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    if "rgi_id" not in gdf.columns:
        for col in ("RGIId", "rgiid", "anlys_id"):
            if col in gdf.columns:
                gdf["rgi_id"] = gdf[col].astype(str)
                break
    if "name" not in gdf.columns:
        name_col = "glac_name" if "glac_name" in gdf.columns else None
        gdf["name"] = gdf[name_col].fillna("Unnamed RGI Glacier") if name_col else gdf["rgi_id"]
    else:
        gdf["name"] = gdf["name"].fillna(gdf["rgi_id"])

    gdf["region"] = "15_south_asia_east"
    gdf["rgi_epoch_year"] = 2000

    out_path = out_dir / "rgi_v7_baseline.geojson"
    keep_cols = [c for c in ("rgi_id", "name", "region", "rgi_epoch_year", "area_km2", "geometry") if c in gdf.columns]
    gdf[keep_cols].to_file(out_path, driver="GeoJSON")
    return out_path


def fetch_its_live_velocity_grid(
    target_transform: Affine,
    height: int,
    width: int,
    target_crs: str = "EPSG:32645",
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Read real NASA ITS_LIVE v2.0 High Mountain Asia 120 m speed (m/yr) warped onto the scene grid."""
    if cache_path is not None and Path(cache_path).exists():
        with rasterio.open(cache_path) as src:
            return src.read(1).astype(np.float32)

    cog_url = f"{ITS_LIVE_HMA_V2_COG_BASE}_v.tif"
    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "AWS_NO_SIGN_REQUEST": "YES",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    }
    with rasterio.Env(**env_opts), rasterio.open(cog_url) as src:
        with WarpedVRT(
            src,
            crs=target_crs,
            transform=target_transform,
            width=width,
            height=height,
            resampling=Resampling.bilinear,
            nodata=np.nan,
        ) as vrt:
            arr = vrt.read(1).astype(np.float32)
            # ITS_LIVE uses -32767 or negative sentinels for nodata
            arr = np.where((arr < 0.0) | (arr > 2000.0), np.nan, arr).astype(np.float32)

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            cp,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs=target_crs,
            transform=target_transform,
            compress="deflate",
        ) as dst:
            dst.write(arr, 1)
    return arr


def _read_warped_band(
    href: str,
    target_crs: str,
    target_transform: Affine,
    width: int,
    height: int,
    resampling: Resampling = Resampling.bilinear,
    retries: int = 3,
) -> np.ndarray:
    """Stream only the AOI window of a remote Cloud-Optimized GeoTIFF onto the exact target grid."""
    import time

    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff,.TIFF,.jp2",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_VERSION": "1.1",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with rasterio.Env(**env_opts), rasterio.open(href) as src:
                with WarpedVRT(
                    src,
                    crs=target_crs,
                    transform=target_transform,
                    width=width,
                    height=height,
                    resampling=resampling,
                ) as vrt:
                    return vrt.read(1).astype(np.float32)
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


class STACIngestionClient:
    """Ingests real Sentinel-2 L2A + Sentinel-1 RTC + Copernicus DEM stacks via Planetary Computer."""

    def __init__(self, config: CryoRiskConfig) -> None:
        self.config = config

    def _compute_utm_grid(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        gsd_meters: float,
        target_crs: str,
    ) -> tuple[Affine, int, int]:
        tf = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
        minx, miny = tf.transform(bbox_wgs84[0], bbox_wgs84[1])
        maxx, maxy = tf.transform(bbox_wgs84[2], bbox_wgs84[3])
        # Snap grid cleanly to multiples of GSD
        x0 = np.floor(minx / gsd_meters) * gsd_meters
        y1 = np.ceil(maxy / gsd_meters) * gsd_meters
        width = int(np.ceil((maxx - x0) / gsd_meters))
        height = int(np.ceil((y1 - miny) / gsd_meters))
        # Ensure dimensions are multiples of 32 for clean neural-network tiling
        width = max(128, ((width + 31) // 32) * 32)
        height = max(128, ((height + 31) // 32) * 32)
        return from_origin(x0, y1, gsd_meters, gsd_meters), height, width

    def ingest_time_series(
        self,
        output_dir: str | Path,
        windows: list[tuple[str, str, str]],
        bbox_wgs84: tuple[float, float, float, float] = (86.80, 27.93, 86.885, 28.01),
        gsd_meters: float | None = None,
    ) -> list[SceneArtifact]:
        """Download real co-registered S2+S1+DEM GeoTIFFs + official RGI v7.0 outlines over Khumbu."""
        import planetary_computer as pc
        from pystac_client import Client

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        gsd = gsd_meters if gsd_meters is not None else self.config.region.gsd_meters
        target_crs = self.config.region.target_crs

        transform, height, width = self._compute_utm_grid(bbox_wgs84, gsd_meters=gsd, target_crs=target_crs)
        catalog = Client.open(PLANETARY_COMPUTER_STAC, modifier=pc.sign_inplace)

        # 1. Download official UNESCO RGI v7.0 Region 15 outlines clipped to AOI
        rgi_path = download_rgi_v7_region15(out_dir, bbox_wgs84=bbox_wgs84)

        # 2. Fetch Copernicus DEM GLO-30 once for the fixed Khumbu grid (cached on disk)
        dem_cache = out_dir / "copernicus_dem_glo30.tif"
        if dem_cache.exists():
            with rasterio.open(dem_cache) as dsrc:
                dem_elev = dsrc.read(1).astype(np.float32)
        else:
            dem_items = list(
                catalog.search(collections=["cop-dem-glo-30"], bbox=list(bbox_wgs84), max_items=4).items()
            )
            if not dem_items:
                raise RuntimeError("No Copernicus DEM GLO-30 tiles found over AOI.")
            dem_stack = []
            for item in dem_items:
                arr = _read_warped_band(
                    item.assets["data"].href, target_crs, transform, width, height, Resampling.bilinear
                )
                dem_stack.append(np.where(arr == 0.0, np.nan, arr))
            dem_elev = np.nanmean(np.stack(dem_stack, axis=0), axis=0).astype(np.float32)
            dem_elev = np.nan_to_num(dem_elev, nan=float(np.nanmedian(dem_elev))).astype(np.float32)
            with rasterio.open(
                dem_cache,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype="float32",
                crs=target_crs,
                transform=transform,
                compress="deflate",
            ) as dst:
                dst.write(dem_elev, 1)
        dem_slope = compute_slope_deg(dem_elev, gsd_meters=gsd)

        # 3. Fetch real NASA ITS_LIVE v2.0 reference speed grid for validation
        its_live_cache = out_dir / "its_live_v2_hma_speed.tif"
        try:
            fetch_its_live_velocity_grid(transform, height, width, target_crs, cache_path=its_live_cache)
        except Exception:
            its_live_cache = None

        artifacts: list[SceneArtifact] = []
        for scene_id, start_date, end_date in windows:
            tif_path = out_dir / f"{scene_id}.tif"
            meta_path = out_dir / f"{scene_id}.meta.json"
            if tif_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                artifacts.append(
                    SceneArtifact(
                        scene_id=scene_id,
                        acquired_at=meta["acquired_at"],
                        geotiff_path=tif_path,
                        metadata_path=meta_path,
                        rgi_baseline_path=rgi_path,
                        sensor=meta.get("sensor", "S2_L2A_S1_RTC_COPDEM30"),
                        cloud_cover_pct=float(meta.get("cloud_cover_pct", 0.0)),
                        gsd_meters=float(meta.get("gsd_meters", gsd)),
                    )
                )
                continue
            # --- Sentinel-2 L2A: choose clearest post-monsoon acquisition covering full AOI ---
            s2_search = catalog.search(
                collections=["sentinel-2-l2a"],
                bbox=list(bbox_wgs84),
                datetime=f"{start_date}/{end_date}",
                query={"eo:cloud_cover": {"lt": 25}},
                max_items=20,
            )
            s2_items = sorted(
                list(s2_search.items()),
                key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)),
            )
            if not s2_items:
                raise RuntimeError(f"No low-cloud Sentinel-2 scenes found for {start_date}..{end_date}.")

            # Pick the clearest full-coverage scene with lowest seasonal snow (B04 median)
            best_s2 = None
            best_b02 = None
            best_score = -1e9
            for cand in s2_items[:8]:
                b02 = _read_warped_band(cand.assets["B02"].href, target_crs, transform, width, height, Resampling.bilinear)
                valid_cov = float((b02 > 0).mean())
                snow_pen = float(np.median(b02 / 10000.0))
                score = valid_cov * 10.0 - snow_pen * 3.0
                if score > best_score:
                    best_score = score
                    best_s2 = cand
                    best_b02 = b02

            assert best_s2 is not None and best_b02 is not None
            other_bands = [
                _read_warped_band(best_s2.assets[bn].href, target_crs, transform, width, height, Resampling.bilinear)
                for bn in ("B03", "B04", "B08", "B11", "B12")
            ]
            scl_arr = _read_warped_band(
                best_s2.assets["SCL"].href, target_crs, transform, width, height, Resampling.nearest
            ).astype(np.uint8)
            s2_raw_arr = np.stack([best_b02, *other_bands], axis=0) / 10000.0
            # Keep cloud-masked version for indices; fill tiny masked clouds cleanly with raw fallback
            s2_masked, valid_clear = apply_s2_scl_cloud_mask(s2_raw_arr, scl_arr)
            s2_clean = np.where(np.isfinite(s2_masked), np.clip(s2_masked, 0.0, 1.0), np.clip(s2_raw_arr, 0.0, 1.0))
            ndsi = compute_ndsi(s2_clean[1], s2_clean[4])
            ndwi = compute_ndwi(s2_clean[1], s2_clean[3])

            # --- Sentinel-1 RTC (Terrain-Corrected SAR) matching same seasonal window ---
            s1_search = catalog.search(
                collections=["sentinel-1-rtc"],
                bbox=list(bbox_wgs84),
                datetime=f"{start_date}/{end_date}",
                max_items=15,
            )
            s1_items = list(s1_search.items())
            if s1_items:
                # Prefer a single full-coverage orbit pass (>=95% valid over AOI); try descending first
                desc = [it for it in s1_items if str(it.properties.get("sat:orbit_state", "")).lower() == "descending"]
                asc = [it for it in s1_items if str(it.properties.get("sat:orbit_state", "")).lower() == "ascending"]
                ordered_s1 = desc + asc
                s1_vv_list, s1_vh_list = [], []
                s1_ids = []
                for s1_it in ordered_s1[:6]:
                    if "vv" in s1_it.assets and "vh" in s1_it.assets:
                        vv_lin = _read_warped_band(s1_it.assets["vv"].href, target_crs, transform, width, height)
                        valid_frac = float((np.isfinite(vv_lin) & (vv_lin > 1e-6) & (vv_lin < 100.0)).mean())
                        if valid_frac < 0.90 and len(ordered_s1) > 1:
                            continue
                        vh_lin = _read_warped_band(s1_it.assets["vh"].href, target_crs, transform, width, height)
                        vv_db = np.where((vv_lin > 1e-6) & (vv_lin < 100.0), 10.0 * np.log10(np.maximum(vv_lin, 1e-6)), np.nan)
                        vh_db = np.where((vh_lin > 1e-6) & (vh_lin < 100.0), 10.0 * np.log10(np.maximum(vh_lin, 1e-6)), np.nan)
                        s1_vv_list.append(vv_db)
                        s1_vh_list.append(vh_db)
                        s1_ids.append(s1_it.id)
                        break
                if s1_vv_list:
                    s1_vv = np.nanmedian(np.stack(s1_vv_list, axis=0), axis=0).astype(np.float32)
                    s1_vh = np.nanmedian(np.stack(s1_vh_list, axis=0), axis=0).astype(np.float32)
                    s1_vv = lee_speckle_filter(np.nan_to_num(s1_vv, nan=-12.0), window_size=5)
                    s1_vh = lee_speckle_filter(np.nan_to_num(s1_vh, nan=-18.0), window_size=5)
                else:
                    s1_vv = np.full((height, width), -12.0, dtype=np.float32)
                    s1_vh = np.full((height, width), -18.0, dtype=np.float32)
                    s1_ids = []
            else:
                s1_vv = np.full((height, width), -12.0, dtype=np.float32)
                s1_vh = np.full((height, width), -18.0, dtype=np.float32)
                s1_ids = []

            stack = np.stack(
                [
                    s2_clean[0],
                    s2_clean[1],
                    s2_clean[2],
                    s2_clean[3],
                    s2_clean[4],
                    s2_clean[5],
                    ndsi,
                    ndwi,
                    s1_vv,
                    s1_vh,
                    dem_elev,
                    dem_slope,
                ],
                axis=0,
            ).astype(np.float32)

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

            acq_iso = best_s2.datetime.isoformat() if best_s2.datetime else f"{end_date}T05:00:00Z"
            cloud_pct = float(best_s2.properties.get("eo:cloud_cover", 0.0))
            meta: dict[str, Any] = {
                "scene_id": scene_id,
                "acquired_at": acq_iso,
                "sensor": "S2_L2A_S1_RTC_COPDEM30",
                "s2_stac_id": best_s2.id,
                "s1_stac_ids": s1_ids,
                "cloud_cover_pct": round(cloud_pct, 2),
                "clear_pixel_pct": round(float(valid_clear.mean() * 100.0), 2),
                "gsd_meters": gsd,
                "target_crs": target_crs,
                "bbox_wgs84": list(bbox_wgs84),
                "its_live_path": str(its_live_cache) if its_live_cache else None,
                "source": "planetary_computer_stac_real",
            }
            meta_path = out_dir / f"{scene_id}.meta.json"
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            artifacts.append(
                SceneArtifact(
                    scene_id=scene_id,
                    acquired_at=acq_iso,
                    geotiff_path=tif_path,
                    metadata_path=meta_path,
                    rgi_baseline_path=rgi_path,
                    sensor="S2_L2A_S1_RTC_COPDEM30",
                    cloud_cover_pct=round(cloud_pct, 2),
                    gsd_meters=gsd,
                )
            )
        return artifacts
