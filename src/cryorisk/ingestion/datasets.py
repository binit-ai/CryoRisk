"""Open cryosphere dataset loaders: CryoSentinel-GLOF v3, DL4GAM, RGI 7.0, and NASA ITS_LIVE."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np

from cryorisk.ingestion.preprocessing import compute_ndsi, compute_ndwi, compute_slope_deg


@dataclass(slots=True)
class OpenChipSample:
    """Unified multimodal chip sample mapped to CryoRisk's 12-band schema."""

    sample_id: str
    stack: np.ndarray        # (12, H, W) float32
    mask: np.ndarray         # (H, W) uint8
    source_dataset: str
    metadata: dict[str, Any]


def stream_cryosentinel_glof(
    split: str = "train",
    max_samples: int = 100,
    repo_id: str = "abzal-glw/cryosentinel-glof-v3",
) -> Iterator[OpenChipSample]:
    """Stream multimodal S2+S1+DEM glacial lake chips from Hugging Face CryoSentinel-GLOF v3."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dataset extras (`pip install -e '.[datasets]'`) to stream Hugging Face datasets."
        ) from exc

    ds = load_dataset(repo_id, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if idx >= max_samples:
            break
        s2 = np.asarray(row.get("s2") or row.get("sentinel2"), dtype=np.float32)
        s1 = np.asarray(row.get("s1") or row.get("sentinel1"), dtype=np.float32)
        dem = np.asarray(row.get("dem"), dtype=np.float32)
        mask = np.asarray(row.get("mask") or row.get("label"), dtype=np.uint8)

        # Normalize shapes to (C, H, W)
        if s2.ndim == 3 and s2.shape[-1] in (6, 10, 12, 13):
            s2 = np.moveaxis(s2, -1, 0)
        if s1.ndim == 3 and s1.shape[-1] == 2:
            s1 = np.moveaxis(s1, -1, 0)
        if dem.ndim == 3:
            dem = dem[0] if dem.shape[0] == 1 else dem[..., 0]

        # Standard 12-band Sentinel-2 order: B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12
        if s2.shape[0] >= 12:
            b2, b3, b4, b8, b11, b12 = s2[1], s2[2], s2[3], s2[7], s2[10], s2[11]
        elif s2.shape[0] >= 6:
            b2, b3, b4, b8, b11, b12 = s2[0], s2[1], s2[2], s2[3], s2[4], s2[5]
        else:
            raise ValueError(f"Unexpected Sentinel-2 channel count: {s2.shape}")

        ndsi = compute_ndsi(b3, b11)
        ndwi = compute_ndwi(b3, b8)
        slope = compute_slope_deg(dem, gsd_meters=10.0)
        stack = np.stack([b2, b3, b4, b8, b11, b12, ndsi, ndwi, s1[0], s1[1], dem, slope], axis=0)

        yield OpenChipSample(
            sample_id=str(row.get("id", f"cryosentinel_{split}_{idx:05d}")),
            stack=stack.astype(np.float32),
            mask=(mask > 0).astype(np.uint8),
            source_dataset=repo_id,
            metadata={k: v for k, v in row.items() if k not in {"s2", "sentinel2", "s1", "sentinel1", "dem", "mask", "label"}},
        )


def stream_dl4gam_alps(
    split: str = "train",
    max_samples: int = 100,
    repo_id: str = "dcodrut/dl4gam_alps",
) -> Iterator[dict[str, Any]]:
    """Stream Sentinel-2 + topographic glacier segmentation tiles from DL4GAM Alps on Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dataset extras (`pip install -e '.[datasets]'`) to stream DL4GAM."
        ) from exc

    ds = load_dataset(repo_id, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if idx >= max_samples:
            break
        yield dict(row)


def load_rgi_polygons(
    rgi_path: str | Path,
    aoi_geojson_path: str | Path | None = None,
    target_crs: str = "EPSG:32645",
) -> gpd.GeoDataFrame:
    """Load RGI 7.0 glacier outlines (GeoJSON, Shapefile, or GPKG), clipped to AOI if provided."""
    gdf = gpd.read_file(rgi_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    if aoi_geojson_path is not None and Path(aoi_geojson_path).exists():
        aoi = gpd.read_file(aoi_geojson_path).to_crs(gdf.crs)
        gdf = gpd.clip(gdf, aoi)

    # Normalize identifier column across RGI v6 / v7 / custom GeoJSONs
    if "rgi_id" not in gdf.columns:
        for candidate in ("RGIId", "rgiid", "GLIMSId", "id", "name"):
            if candidate in gdf.columns:
                gdf["rgi_id"] = gdf[candidate].astype(str)
                break
        else:
            gdf["rgi_id"] = [f"RGI_CUSTOM_{i:04d}" for i in range(len(gdf))]

    return gdf.to_crs(target_crs).reset_index(drop=True)


def query_its_live_velocity(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str = "2024-01-01",
    end_date: str = "2026-12-31",
    stac_url: str = "https://stac.itslive.cloud",
    max_items: int = 5,
) -> dict[str, Any]:
    """Query NASA ITS_LIVE v2.0 STAC catalog for glacier velocity Zarr cubes overlapping an AOI."""
    try:
        from pystac_client import Client
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dataset extras (`pip install -e '.[datasets]'`) to query ITS_LIVE STAC."
        ) from exc

    catalog = Client.open(stac_url)
    search = catalog.search(
        bbox=list(bbox_wgs84),
        datetime=f"{start_date}/{end_date}",
        max_items=max_items,
    )
    items = list(search.items())
    results = []
    for item in items:
        zarr_href = None
        for asset in item.assets.values():
            if "zarr" in (asset.media_type or "").lower() or asset.href.endswith(".zarr"):
                zarr_href = asset.href
                break
        results.append(
            {
                "id": item.id,
                "datetime": item.datetime.isoformat() if item.datetime else None,
                "bbox": item.bbox,
                "zarr_href": zarr_href,
            }
        )
    return {"stac_url": stac_url, "count": len(results), "items": results}
