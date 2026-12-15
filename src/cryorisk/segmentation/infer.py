"""Sliding-window geo-referenced inference and polygonization for DeepLabV3+."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import shapes
from scipy.ndimage import binary_closing, binary_opening
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union
from skimage.morphology import remove_small_holes

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.preprocessing import (
    MODALITY_CHANNELS,
    normalize_multimodal_stack,
    select_modality_channels,
)
from cryorisk.ingestion.tiling import stitch_probability_tiles, tile_geotiff
from cryorisk.segmentation.model import build_deeplabv3plus


@dataclass(slots=True)
class SegmentationPrediction:
    """Georeferenced DeepLabV3+ prediction outputs for a satellite scene."""

    scene_id: str
    modality: str
    probability_map: np.ndarray     # (H, W) float32 [0, 1]
    binary_mask: np.ndarray         # (H, W) uint8 {0, 1}
    geometry_utm: MultiPolygon
    geometry_wgs84: MultiPolygon
    area_km2: float
    crs: str


def _ensure_multipolygon(geom) -> MultiPolygon:
    if geom is None or geom.is_empty:
        return MultiPolygon()
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    if isinstance(geom, MultiPolygon):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    flat: list[Polygon] = []
    for p in polys:
        if isinstance(p, Polygon):
            flat.append(p)
        else:
            flat.extend(list(p.geoms))
    return MultiPolygon(flat)


def mask_to_multipolygon(
    binary_mask: np.ndarray,
    transform: rasterio.Affine,
    min_area_m2: float = 5000.0,
) -> MultiPolygon:
    """Convert a binary glacier raster mask into a cleaned MultiPolygon in the raster's CRS."""
    polys: list[Polygon] = []
    for geom_dict, val in shapes(binary_mask.astype(np.uint8), transform=transform):
        if int(val) == 1:
            poly = shape(geom_dict).buffer(0)
            if poly.area >= min_area_m2:
                polys.append(poly)
    if not polys:
        return MultiPolygon()
    merged = unary_union(polys).buffer(0)
    return _ensure_multipolygon(merged)


def predict_scene_glacier_boundary(
    geotiff_path: str | Path,
    checkpoint_path: str | Path,
    config: CryoRiskConfig,
    threshold: float | None = None,
) -> SegmentationPrediction:
    """Run sliding-window DeepLabV3+ inference on a GeoTIFF and vectorize glacier boundaries."""
    tif_path = Path(geotiff_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    modality = ckpt.get("modality", config.segmentation.modality)
    in_channels = int(ckpt.get("in_channels", len(MODALITY_CHANNELS[modality])))
    encoder_name = ckpt.get("encoder_name", config.segmentation.encoder_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_deeplabv3plus(
        in_channels=in_channels,
        encoder_name=encoder_name,
        encoder_weights=None,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tiles, profile = tile_geotiff(
        tif_path,
        tile_size=config.ingestion.tile_size,
        overlap=config.ingestion.tile_overlap,
    )
    full_h = int(profile["height"])
    full_w = int(profile["width"])
    crs_str = profile["crs"].to_string() if profile.get("crs") else config.region.target_crs
    transform = profile["transform"]

    tile_probs = []
    with torch.no_grad():
        for tile in tiles:
            norm = normalize_multimodal_stack(tile.data)
            x = select_modality_channels(norm, modality)
            tensor = torch.from_numpy(np.ascontiguousarray(x[None, ...])).to(device)
            prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            tile_probs.append((tile, prob))

    prob_map = stitch_probability_tiles(tile_probs, full_height=full_h, full_width=full_w)
    thresh = threshold if threshold is not None else config.segmentation.threshold
    raw_mask = prob_map >= thresh
    cleaned = binary_closing(raw_mask, structure=np.ones((5, 5)))
    # Fill only small interior pinholes (<0.64 ha) so mountain peaks encircled by valley glaciers aren't flooded
    try:
        cleaned = remove_small_holes(cleaned.astype(bool), max_size=64)
    except TypeError:
        cleaned = remove_small_holes(cleaned.astype(bool), area_threshold=64)
    cleaned = binary_opening(cleaned, structure=np.ones((3, 3)))

    geom_utm = mask_to_multipolygon(cleaned, transform=transform)
    area_km2 = float(geom_utm.area / 1e6)

    if not geom_utm.is_empty:
        gdf_wgs = gpd.GeoDataFrame([{"geometry": geom_utm}], crs=crs_str).to_crs("EPSG:4326")
        geom_wgs84 = _ensure_multipolygon(gdf_wgs.geometry.iloc[0])
    else:
        geom_wgs84 = MultiPolygon()

    return SegmentationPrediction(
        scene_id=tif_path.stem,
        modality=modality,
        probability_map=prob_map,
        binary_mask=cleaned.astype(np.uint8),
        geometry_utm=geom_utm,
        geometry_wgs84=geom_wgs84,
        area_km2=area_km2,
        crs=crs_str,
    )
