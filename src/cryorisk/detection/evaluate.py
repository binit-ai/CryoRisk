"""COCO-style mAP@50, mAP@50:95, and per-class precision/recall evaluator for glacial hazards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cryorisk.detection.postprocess import RawBoxDetection, compute_box_iou


@dataclass(slots=True)
class DetectionEvalReport:
    """Standard COCO object detection benchmark summary across hazard classes."""

    map_50: float
    map_50_95: float
    per_class_ap50: dict[str, float]
    precision_at_50: float
    recall_at_50: float


def _compute_ap_for_threshold(
    preds: list[RawBoxDetection],
    gts: list[RawBoxDetection],
    iou_thresh: float,
) -> tuple[float, float, float]:
    """Compute Average Precision (101-point COCO interpolation), precision, and recall."""
    if not gts:
        return (1.0 if not preds else 0.0), 1.0, 1.0
    if not preds:
        return 0.0, 0.0, 0.0

    sorted_preds = sorted(preds, key=lambda p: p.confidence, reverse=True)
    matched_gt = np.zeros(len(gts), dtype=bool)
    tp = np.zeros(len(sorted_preds), dtype=np.float64)
    fp = np.zeros(len(sorted_preds), dtype=np.float64)

    for i, pred in enumerate(sorted_preds):
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(gts):
            if matched_gt[j]:
                continue
            iou = compute_box_iou(pred.bbox_xyxy, gt.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1.0
            matched_gt[best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / len(gts)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

    # 101-point COCO AP interpolation
    recall_grid = np.linspace(0.0, 1.0, 101)
    interp_prec = [
        float(np.max(precisions[recalls >= r])) if np.any(recalls >= r) else 0.0
        for r in recall_grid
    ]
    ap = float(np.mean(interp_prec))
    return ap, float(precisions[-1]), float(recalls[-1])


def evaluate_coco_detections(
    predictions: list[RawBoxDetection],
    ground_truths: list[RawBoxDetection],
    class_names: tuple[str, ...] = ("glacial_crevasse", "meltwater_pool"),
) -> DetectionEvalReport:
    """Compute mAP@50, mAP@50:95, and per-class AP50."""
    thresholds = np.linspace(0.50, 0.95, 10)
    per_class_ap50: dict[str, float] = {}
    all_aps_50_95: list[float] = []
    precs_50, recs_50 = [], []

    for cid, cname in enumerate(class_names):
        c_preds = [p for p in predictions if p.class_id == cid]
        c_gts = [g for g in ground_truths if g.class_id == cid]
        ap50, p50, r50 = _compute_ap_for_threshold(c_preds, c_gts, iou_thresh=0.50)
        per_class_ap50[cname] = round(ap50, 4)
        precs_50.append(p50)
        recs_50.append(r50)

        thresh_aps = [_compute_ap_for_threshold(c_preds, c_gts, float(t))[0] for t in thresholds]
        all_aps_50_95.append(float(np.mean(thresh_aps)))

    return DetectionEvalReport(
        map_50=round(float(np.mean(list(per_class_ap50.values()))), 4),
        map_50_95=round(float(np.mean(all_aps_50_95)), 4),
        per_class_ap50=per_class_ap50,
        precision_at_50=round(float(np.mean(precs_50)), 4),
        recall_at_50=round(float(np.mean(recs_50)), 4),
    )
