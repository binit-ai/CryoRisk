"""SAM 2 (samgeo) physics-guided auto-annotator with deterministic offline refinement fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.preprocessing import to_rgb_uint8
from cryorisk.labeling.nerd_fractures import (
    detect_crevasse_candidates,
    detect_meltwater_candidates,
)


@dataclass(slots=True)
class HazardAnnotation:
    """Single COCO-style hazard annotation in pixel coordinates."""

    category_id: int        # 0 = glacial_crevasse, 1 = meltwater_pool
    category_name: str
    bbox_xyxy: tuple[int, int, int, int]
    area_px: float
    confidence: float


@dataclass(slots=True)
class AutoLabelResult:
    """Complete SAM 2 / physics-guided annotation bundle for one georeferenced scene."""

    glacier_mask: np.ndarray                # (H, W) uint8 {0, 1}
    meltwater_mask: np.ndarray              # (H, W) uint8 {0, 1}
    crevasse_mask: np.ndarray               # (H, W) uint8 {0, 1}
    nerd_damage_map: np.ndarray             # (H, W) float32 [0, 1]
    hazards: list[HazardAnnotation]
    backend: str                            # "sam2" or "physics_guided_refiner"


class SAM2GlacierAnnotator:
    """Semi-automated annotator using SAM 2 prompts seeded by spectral, SAR, DEM & NeRD physics."""

    def __init__(self, config: CryoRiskConfig, prefer_sam2: bool = True) -> None:
        self.config = config
        self._sam2_predictor: Any = None
        self.backend = "physics_guided_refiner"
        if prefer_sam2:
            self._try_load_sam2()

    def _try_load_sam2(self) -> None:
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._sam2_predictor = SAM2ImagePredictor.from_pretrained(
                self.config.labeling.sam2_model_id
            )
            self.backend = "sam2"
        except Exception:
            self._sam2_predictor = None
            self.backend = "physics_guided_refiner"

    def _seed_glacier_mask(
        self,
        stack: np.ndarray,
        rgi_prior_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build initial glacier seed combining clean ice (NDSI) + debris-covered tongue (SAR+DEM)."""
        ndsi = stack[6]
        s1_vv = stack[8]
        dem_slope = stack[11]

        clean_ice = ndsi >= self.config.labeling.ndsi_glacier_threshold
        # Debris-covered valley tongues have gentle slope & elevated rough SAR backscatter
        if float(np.nanmin(s1_vv)) < -1.0:
            debris_candidate = (dem_slope <= 16.0) & (s1_vv >= -9.0) & (s1_vv <= -3.5)
        else:
            debris_candidate = (dem_slope <= 16.0) & (ndsi >= 0.05)

        seed = clean_ice | debris_candidate
        if rgi_prior_mask is not None:
            # Constrain debris candidates to within/near the RGI historical glacier valley
            dilated_rgi = cv2.dilate(rgi_prior_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            seed = clean_ice | (debris_candidate & dilated_rgi)

        seed = binary_closing(seed, structure=np.ones((5, 5)))
        seed = binary_fill_holes(seed)
        seed = binary_opening(seed, structure=np.ones((3, 3)))
        return seed.astype(bool)

    def _refine_mask_with_sam2_or_edges(
        self,
        rgb_uint8: np.ndarray,
        seed_mask: np.ndarray,
        box_xyxy: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        """Refine a rough physics seed mask using SAM 2 if available, else morphological edge cleanup."""
        if self._sam2_predictor is not None and np.any(seed_mask):
            ys, xs = np.where(seed_mask)
            cy, cx = int(np.median(ys)), int(np.median(xs))
            self._sam2_predictor.set_image(rgb_uint8)
            box_arr = np.array(box_xyxy, dtype=np.float32) if box_xyxy is not None else None
            masks, scores, _ = self._sam2_predictor.predict(
                point_coords=np.array([[cx, cy]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32),
                box=box_arr,
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            return masks[best_idx].astype(bool)

        # Deterministic local edge-preserving morphological cleanup fallback
        refined = binary_closing(seed_mask, structure=np.ones((3, 3)))
        refined = binary_fill_holes(refined)
        return refined.astype(bool)

    def annotate_scene(
        self,
        stack: np.ndarray,
        rgi_prior_mask: np.ndarray | None = None,
        gsd_meters: float = 10.0,
    ) -> AutoLabelResult:
        """Generate glacier mask + crevasse & meltwater COCO annotations for a 12-band scene."""
        rgb = to_rgb_uint8(stack)
        pixel_area_m2 = gsd_meters * gsd_meters
        min_hazard_px = max(4, int(self.config.labeling.min_hazard_area_m2 / pixel_area_m2))

        # 1. Glacier boundary mask
        glacier_seed = self._seed_glacier_mask(stack, rgi_prior_mask=rgi_prior_mask)
        glacier_mask = self._refine_mask_with_sam2_or_edges(rgb, glacier_seed)

        # 2. Meltwater pool detection (NDWI + flat DEM slope + low SAR VV)
        meltwater_mask, meltwater_boxes = detect_meltwater_candidates(
            stack,
            glacier_mask=glacier_mask,
            ndwi_threshold=self.config.labeling.ndwi_meltwater_threshold,
            max_slope_deg=self.config.labeling.max_meltwater_slope_deg,
            min_pixels=min_hazard_px,
        )

        # 3. Crevasse zone detection (NeRD Normalised Radon Transform)
        damage_map, crevasse_mask, crevasse_boxes = detect_crevasse_candidates(
            stack,
            glacier_mask=glacier_mask & (~meltwater_mask),
            window_size=self.config.labeling.nerd_window_size,
            damage_threshold=self.config.labeling.nerd_damage_threshold,
            min_pixels=max(min_hazard_px * 2, 16),
        )

        hazards: list[HazardAnnotation] = []
        for x1, y1, x2, y2 in crevasse_boxes:
            patch_score = float(np.mean(damage_map[y1 : y2 + 1, x1 : x2 + 1]))
            area_px = float((x2 - x1 + 1) * (y2 - y1 + 1))
            hazards.append(
                HazardAnnotation(
                    category_id=0,
                    category_name="glacial_crevasse",
                    bbox_xyxy=(x1, y1, x2, y2),
                    area_px=area_px,
                    confidence=round(min(0.99, max(0.50, patch_score)), 4),
                )
            )

        for x1, y1, x2, y2 in meltwater_boxes:
            patch_ndwi = float(np.mean(stack[7, y1 : y2 + 1, x1 : x2 + 1]))
            area_px = float((x2 - x1 + 1) * (y2 - y1 + 1))
            hazards.append(
                HazardAnnotation(
                    category_id=1,
                    category_name="meltwater_pool",
                    bbox_xyxy=(x1, y1, x2, y2),
                    area_px=area_px,
                    confidence=round(min(0.99, max(0.55, (patch_ndwi + 1.0) * 0.5)), 4),
                )
            )

        return AutoLabelResult(
            glacier_mask=glacier_mask.astype(np.uint8),
            meltwater_mask=meltwater_mask.astype(np.uint8),
            crevasse_mask=crevasse_mask.astype(np.uint8),
            nerd_damage_map=damage_map,
            hazards=hazards,
            backend=self.backend,
        )
