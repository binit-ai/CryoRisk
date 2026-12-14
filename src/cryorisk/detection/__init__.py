"""Transformer-based glacial hazard detection (RF-DETR) for crevasses and meltwater pools."""

from cryorisk.detection.evaluate import DetectionEvalReport, evaluate_coco_detections
from cryorisk.detection.postprocess import (
    GeoHazardDetection,
    RawBoxDetection,
    merge_tiled_detections_wbf,
    project_detections_to_geo,
)
from cryorisk.detection.rf_detr import CryoDETR, RFDETRHazardDetector

__all__ = [
    "CryoDETR",
    "DetectionEvalReport",
    "GeoHazardDetection",
    "RFDETRHazardDetector",
    "RawBoxDetection",
    "evaluate_coco_detections",
    "merge_tiled_detections_wbf",
    "project_detections_to_geo",
]
