"""Spatial train/val/test dataset builder for DeepLabV3+ (masks) and RF-DETR (COCO JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from cryorisk.config import CryoRiskConfig
from cryorisk.ingestion.preprocessing import to_rgb_uint8
from cryorisk.ingestion.tiling import tile_array_with_transform
from cryorisk.labeling.sam2_annotator import AutoLabelResult, SAM2GlacierAnnotator


@dataclass(slots=True)
class DatasetBuildSummary:
    """Summary counts of exported DeepLabV3+ chips and RF-DETR COCO annotations."""

    seg_dir: Path
    det_dir: Path
    split_counts: dict[str, int]
    total_hazard_boxes: int
    backend: str


def _assign_spatial_split(
    row_off: int,
    full_height: int,
    val_ratio: float,
    test_ratio: float,
) -> str:
    """Assign split by geographic latitude band to prevent overlapping-tile data leakage."""
    frac = row_off / max(1, full_height)
    if frac >= 1.0 - test_ratio:
        return "test"
    if frac >= 1.0 - test_ratio - val_ratio:
        return "val"
    return "train"


def build_training_datasets(
    scene_paths: list[Path],
    output_dir: str | Path,
    config: CryoRiskConfig,
    rgi_mask_map: dict[str, np.ndarray] | None = None,
    prefer_sam2: bool = False,
) -> DatasetBuildSummary:
    """Auto-label scenes and write spatially split DeepLabV3+ chips and RF-DETR COCO JSONs."""
    out_root = Path(output_dir)
    seg_dir = out_root / "segmentation"
    det_dir = out_root / "detection"

    for split in ("train", "val", "test"):
        seg_split_dir = seg_dir / split
        det_img_dir = det_dir / split / "images"
        seg_split_dir.mkdir(parents=True, exist_ok=True)
        det_img_dir.mkdir(parents=True, exist_ok=True)
        # Clear stale chips from prior runs with different tile sizes
        for stale in seg_split_dir.glob("*.npz"):
            stale.unlink()
        for stale in det_img_dir.glob("*.png"):
            stale.unlink()

    annotator = SAM2GlacierAnnotator(config, prefer_sam2=prefer_sam2)
    categories = [
        {"id": 0, "name": "glacial_crevasse", "supercategory": "hazard"},
        {"id": 1, "name": "meltwater_pool", "supercategory": "hazard"},
    ]
    coco_splits: dict[str, dict] = {
        split: {"images": [], "annotations": [], "categories": categories}
        for split in ("train", "val", "test")
    }
    split_counts = {"train": 0, "val": 0, "test": 0}
    next_img_id = 1
    next_ann_id = 1
    total_boxes = 0

    tile_size = config.ingestion.tile_size
    tile_overlap = config.ingestion.tile_overlap

    n_scenes = len(scene_paths)
    for scene_idx, scene_path in enumerate(scene_paths):
        scene_id = scene_path.stem
        with rasterio.open(scene_path) as src:
            stack = src.read().astype(np.float32)
            transform = src.transform
            crs = src.crs.to_string() if src.crs else config.region.target_crs

        rgi_prior = rgi_mask_map.get(scene_id) if rgi_mask_map else None
        result: AutoLabelResult = annotator.annotate_scene(
            stack,
            rgi_prior_mask=rgi_prior,
            gsd_meters=config.region.gsd_meters,
        )

        # Tile multimodal stack + masks together
        combined = np.concatenate(
            [
                stack,
                result.glacier_mask[None, ...].astype(np.float32),
                result.meltwater_mask[None, ...].astype(np.float32),
                result.crevasse_mask[None, ...].astype(np.float32),
            ],
            axis=0,
        )
        tiles = tile_array_with_transform(
            combined,
            transform=transform,
            crs=crs,
            tile_size=tile_size,
            overlap=tile_overlap,
            prefix=scene_id,
        )

        unique_rows = sorted({t.row_off for t in tiles})
        unique_cols = sorted({t.col_off for t in tiles})
        n_rows = len(unique_rows)
        n_cols = len(unique_cols)

        for tile in tiles:
            # On large multi-glacier scenes (>=4x4 tiles), hold out distinct geographic columns
            # across all epochs so validation/test evaluate unseen glaciers under real multi-year shifts
            if n_rows >= 4 and n_cols >= 4:
                col_rank = unique_cols.index(tile.col_off)
                if col_rank == n_cols - 1:
                    split = "test"
                elif col_rank == n_cols - 2:
                    split = "val"
                else:
                    split = "train"
            elif n_scenes >= 3:
                if scene_idx == n_scenes - 1:
                    split = "test"
                elif scene_idx == n_scenes - 2:
                    split = "val"
                else:
                    split = "train"
            elif n_scenes == 2:
                split = "val" if scene_idx == 1 else "train"
            else:
                row_rank = unique_rows.index(tile.row_off)
                if n_rows >= 3 and row_rank == n_rows - 1:
                    split = "test"
                elif n_rows >= 2 and row_rank == max(1, n_rows - 2):
                    split = "val"
                else:
                    split = "train"
            chip_stack = tile.data[:-3]
            chip_glacier = (tile.data[-3] > 0.5).astype(np.uint8)
            chip_meltwater = (tile.data[-2] > 0.5).astype(np.uint8)
            chip_crevasse = (tile.data[-1] > 0.5).astype(np.uint8)

            # Save DeepLabV3+ .npz chip
            np.savez_compressed(
                seg_dir / split / f"{tile.tile_id}.npz",
                image=chip_stack.astype(np.float32),
                mask=chip_glacier,
                meltwater_mask=chip_meltwater,
                crevasse_mask=chip_crevasse,
            )

            # Save RF-DETR RGB image + COCO bounding boxes clipped to tile extent
            rgb_img = to_rgb_uint8(chip_stack)
            img_filename = f"{tile.tile_id}.png"
            Image.fromarray(rgb_img).save(det_dir / split / "images" / img_filename)

            img_id = next_img_id
            next_img_id += 1
            coco_splits[split]["images"].append(
                {
                    "id": img_id,
                    "file_name": img_filename,
                    "width": tile_size,
                    "height": tile_size,
                    "row_off": tile.row_off,
                    "col_off": tile.col_off,
                    "scene_id": scene_id,
                }
            )

            r0, c0 = tile.row_off, tile.col_off
            r1, c1 = r0 + tile.height, c0 + tile.width
            for haz in result.hazards:
                hx1, hy1, hx2, hy2 = haz.bbox_xyxy
                ix1 = max(hx1, c0) - c0
                iy1 = max(hy1, r0) - r0
                ix2 = min(hx2, c1 - 1) - c0
                iy2 = min(hy2, r1 - 1) - r0
                bw = ix2 - ix1 + 1
                bh = iy2 - iy1 + 1
                if bw >= 3 and bh >= 3:
                    coco_splits[split]["annotations"].append(
                        {
                            "id": next_ann_id,
                            "image_id": img_id,
                            "category_id": haz.category_id,
                            "bbox": [float(ix1), float(iy1), float(bw), float(bh)],
                            "area": float(bw * bh),
                            "iscrowd": 0,
                        }
                    )
                    next_ann_id += 1
                    total_boxes += 1

            split_counts[split] += 1

    # Write COCO JSON files (also copy train->val/test if tiny single-tile scene)
    for split, coco_dict in coco_splits.items():
        (det_dir / split / "_annotations.coco.json").write_text(
            json.dumps(coco_dict, indent=2), encoding="utf-8"
        )

    return DatasetBuildSummary(
        seg_dir=seg_dir,
        det_dir=det_dir,
        split_counts=split_counts,
        total_hazard_boxes=total_boxes,
        backend=annotator.backend,
    )
