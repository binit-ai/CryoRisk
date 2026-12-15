"""Randolph Glacier Inventory (RGI 7.0) IoU, boundary accuracy, and retreat benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cryorisk.ingestion.datasets import load_rgi_polygons


@dataclass(slots=True)
class RGIBenchmarkReport:
    """Quantitative comparison between predicted glacier outline and RGI 7.0 baseline."""

    scene_id: str
    rgi_id: str
    iou: float
    dice: float
    precision: float
    recall: float
    hausdorff_distance_m: float
    rgi_area_km2: float
    predicted_area_km2: float
    retreat_km2: float        # positive = area lost relative to RGI ~2000 baseline
    retreat_pct: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "scene_id": self.scene_id,
            "rgi_id": self.rgi_id,
            "iou": round(self.iou, 4),
            "dice": round(self.dice, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "hausdorff_distance_m": round(self.hausdorff_distance_m, 2),
            "rgi_area_km2": round(self.rgi_area_km2, 4),
            "predicted_area_km2": round(self.predicted_area_km2, 4),
            "retreat_km2": round(self.retreat_km2, 4),
            "retreat_pct": round(self.retreat_pct, 2),
        }


def benchmark_against_rgi(
    predicted_geom_utm: BaseGeometry,
    rgi_path: str | Path,
    scene_id: str,
    target_crs: str = "EPSG:32645",
    scene_footprint_utm: BaseGeometry | None = None,
) -> RGIBenchmarkReport:
    """Compute vector IoU, Dice, Precision, Recall, Hausdorff distance & retreat vs RGI 7.0."""
    rgi_gdf = load_rgi_polygons(rgi_path, target_crs=target_crs)
    if len(rgi_gdf) == 0:
        raise ValueError(f"No RGI geometries loaded from {rgi_path}.")

    rgi_id = str(rgi_gdf["rgi_id"].iloc[0])
    rgi_union = unary_union(rgi_gdf.geometry).buffer(0)
    if scene_footprint_utm is not None:
        rgi_union = rgi_union.intersection(scene_footprint_utm).buffer(0)
    pred_clean = predicted_geom_utm.buffer(0)

    rgi_area = float(rgi_union.area)
    pred_area = float(pred_clean.area)

    if pred_clean.is_empty or rgi_union.is_empty:
        inter_area = 0.0
        union_area = max(rgi_area, pred_area, 1e-6)
        hausdorff_m = float("nan")
    else:
        inter_area = float(pred_clean.intersection(rgi_union).area)
        union_area = float(pred_clean.union(rgi_union).area)
        hausdorff_m = float(pred_clean.hausdorff_distance(rgi_union))

    iou = inter_area / union_area if union_area > 0 else 0.0
    dice = (2.0 * inter_area) / (pred_area + rgi_area) if (pred_area + rgi_area) > 0 else 0.0
    precision = inter_area / pred_area if pred_area > 0 else 0.0
    recall = inter_area / rgi_area if rgi_area > 0 else 0.0

    rgi_km2 = rgi_area / 1e6
    pred_km2 = pred_area / 1e6
    retreat_km2 = rgi_km2 - pred_km2
    retreat_pct = (retreat_km2 / rgi_km2 * 100.0) if rgi_km2 > 0 else 0.0

    return RGIBenchmarkReport(
        scene_id=scene_id,
        rgi_id=rgi_id,
        iou=iou,
        dice=dice,
        precision=precision,
        recall=recall,
        hausdorff_distance_m=hausdorff_m,
        rgi_area_km2=rgi_km2,
        predicted_area_km2=pred_km2,
        retreat_km2=retreat_km2,
        retreat_pct=retreat_pct,
    )
