"""Cross-tile Weighted Boxes Fusion / NMS and pixel-to-CRS georeferenced hazard projection."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import h3
import numpy as np
from rasterio.transform import Affine
from shapely.geometry import Point, Polygon, box

from cryorisk.ingestion.tiling import GeoTile


@dataclass(slots=True)
class RawBoxDetection:
    """Single predicted bounding box in image pixel coordinates."""

    class_id: int               # 0 = glacial_crevasse, 1 = meltwater_pool
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(slots=True)
class GeoHazardDetection:
    """Georeferenced glacial hazard polygon projected to UTM & WGS84 with H3 cell index."""

    hazard_type: str
    confidence: float
    area_m2: float
    bbox_px: tuple[float, float, float, float]
    geom_utm: Polygon
    geom_wgs84: Polygon
    centroid_wgs84: Point
    h3_index: str


def compute_box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection over Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def merge_tiled_detections_wbf(
    tiled_detections: list[tuple[GeoTile, list[RawBoxDetection]]],
    iou_threshold: float = 0.45,
) -> list[RawBoxDetection]:
    """Shift tile-local boxes to full-scene coordinates and merge duplicates via class-aware WBF."""
    global_boxes: list[RawBoxDetection] = []
    for tile, dets in tiled_detections:
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            global_boxes.append(
                RawBoxDetection(
                    class_id=d.class_id,
                    class_name=d.class_name,
                    bbox_xyxy=(
                        x1 + tile.col_off,
                        y1 + tile.row_off,
                        x2 + tile.col_off,
                        y2 + tile.row_off,
                    ),
                    confidence=d.confidence,
                )
            )

    if not global_boxes:
        return []

    # Sort descending by confidence and cluster overlapping same-class detections
    global_boxes.sort(key=lambda b: b.confidence, reverse=True)
    clusters: list[list[RawBoxDetection]] = []
    for det in global_boxes:
        matched = False
        for cluster in clusters:
            rep = cluster[0]
            if rep.class_id == det.class_id and compute_box_iou(rep.bbox_xyxy, det.bbox_xyxy) >= iou_threshold:
                cluster.append(det)
                matched = True
                break
        if not matched:
            clusters.append([det])

    fused: list[RawBoxDetection] = []
    for cluster in clusters:
        weights = np.array([c.confidence for c in cluster], dtype=np.float64)
        coords = np.array([c.bbox_xyxy for c in cluster], dtype=np.float64)
        w_sum = float(np.sum(weights))
        avg_box = (coords * weights[:, None]).sum(axis=0) / max(w_sum, 1e-8)
        # Boost confidence gently when overlapping tiles agree, capped at 0.99
        best_conf = float(np.max(weights))
        fused.append(
            RawBoxDetection(
                class_id=cluster[0].class_id,
                class_name=cluster[0].class_name,
                bbox_xyxy=(
                    float(avg_box[0]),
                    float(avg_box[1]),
                    float(avg_box[2]),
                    float(avg_box[3]),
                ),
                confidence=min(0.99, best_conf),
            )
        )
    return fused


def _latlng_to_h3(lat: float, lon: float, resolution: int = 8) -> str:
    """Compatible wrapper across h3 v3 and h3 v4 Python APIs."""
    if hasattr(h3, "latlng_to_cell"):
        return str(h3.latlng_to_cell(lat, lon, resolution))
    return str(h3.geo_to_h3(lat, lon, resolution))


def project_detections_to_geo(
    detections: list[RawBoxDetection],
    transform: Affine,
    crs: str,
    h3_resolution: int = 8,
) -> list[GeoHazardDetection]:
    """Project pixel-space hazard bounding boxes into georeferenced UTM & WGS84 polygons."""
    if not detections:
        return []

    utm_polys: list[Polygon] = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        wx1, wy1 = transform @ (x1, y1)
        wx2, wy2 = transform @ (x2, y2)
        poly_utm = box(min(wx1, wx2), min(wy1, wy2), max(wx1, wx2), max(wy1, wy2))
        utm_polys.append(poly_utm)

    gdf_utm = gpd.GeoDataFrame({"geometry": utm_polys}, crs=crs)
    gdf_wgs = gdf_utm.to_crs("EPSG:4326")

    geo_results: list[GeoHazardDetection] = []
    for det, poly_utm, poly_wgs in zip(detections, utm_polys, gdf_wgs.geometry, strict=True):
        centroid = poly_wgs.centroid
        cell_id = _latlng_to_h3(float(centroid.y), float(centroid.x), resolution=h3_resolution)
        geo_results.append(
            GeoHazardDetection(
                hazard_type=det.class_name,
                confidence=float(det.confidence),
                area_m2=float(poly_utm.area),
                bbox_px=det.bbox_xyxy,
                geom_utm=poly_utm,
                geom_wgs84=poly_wgs,
                centroid_wgs84=centroid,
                h3_index=cell_id,
            )
        )
    return geo_results
