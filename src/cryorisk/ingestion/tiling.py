"""Geo-referenced raster tiling and seamless probability stitching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window


@dataclass(slots=True)
class GeoTile:
    """Single geo-referenced raster chip sliced from a larger scene."""

    tile_id: str
    row_off: int
    col_off: int
    height: int
    width: int
    data: np.ndarray  # (C, H, W)
    transform: Affine
    crs: str


def _tile_starts(total: int, tile_size: int, overlap: int) -> list[int]:
    if total <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, total - tile_size + 1, stride))
    if starts[-1] + tile_size < total:
        starts.append(total - tile_size)
    return starts


def tile_array_with_transform(
    array: np.ndarray,
    transform: Affine,
    crs: str,
    tile_size: int = 256,
    overlap: int = 32,
    prefix: str = "tile",
) -> list[GeoTile]:
    """Slice a (C, H, W) georeferenced array into overlapping GeoTiles."""
    if array.ndim != 3:
        raise ValueError(f"Expected 3D array (C, H, W), got shape {array.shape}.")
    _, height, width = array.shape
    row_starts = _tile_starts(height, tile_size, overlap)
    col_starts = _tile_starts(width, tile_size, overlap)

    tiles: list[GeoTile] = []
    for r in row_starts:
        for c in col_starts:
            h = min(tile_size, height - r)
            w = min(tile_size, width - c)
            win = Window(col_off=c, row_off=r, width=w, height=h)
            chip = array[:, r : r + h, c : c + w]
            # Pad edge chips if the full raster is smaller than tile_size
            if h < tile_size or w < tile_size:
                padded = np.zeros((array.shape[0], tile_size, tile_size), dtype=array.dtype)
                padded[:, :h, :w] = chip
                chip = padded
            tile_transform = rasterio.windows.transform(win, transform)
            tiles.append(
                GeoTile(
                    tile_id=f"{prefix}_r{r:04d}_c{c:04d}",
                    row_off=r,
                    col_off=c,
                    height=h,
                    width=w,
                    data=chip,
                    transform=tile_transform,
                    crs=crs,
                )
            )
    return tiles


def tile_geotiff(
    geotiff_path: str | Path,
    tile_size: int = 256,
    overlap: int = 32,
) -> tuple[list[GeoTile], dict]:
    """Load a GeoTIFF and return overlapping GeoTiles plus raster profile metadata."""
    path = Path(geotiff_path)
    with rasterio.open(path) as src:
        data = src.read()
        profile = dict(src.profile)
        crs = src.crs.to_string() if src.crs else "EPSG:32645"
        tiles = tile_array_with_transform(
            data,
            transform=src.transform,
            crs=crs,
            tile_size=tile_size,
            overlap=overlap,
            prefix=path.stem,
        )
    return tiles, profile


def _blending_window(height: int, width: int) -> np.ndarray:
    """Smooth 2D cosine taper to prevent checkerboard seams across tile boundaries."""
    wy = np.hanning(height + 2)[1:-1] if height > 2 else np.ones(height)
    wx = np.hanning(width + 2)[1:-1] if width > 2 else np.ones(width)
    w2d = np.outer(wy, wx).astype(np.float32)
    return np.maximum(w2d, 0.05)


def stitch_probability_tiles(
    tile_probs: list[tuple[GeoTile, np.ndarray]],
    full_height: int,
    full_width: int,
) -> np.ndarray:
    """Blend overlapping per-tile 2D probability maps back into a seamless full-scene raster."""
    accum = np.zeros((full_height, full_width), dtype=np.float64)
    weights = np.zeros((full_height, full_width), dtype=np.float64)

    for tile, prob in tile_probs:
        crop = prob[: tile.height, : tile.width].astype(np.float64)
        w = _blending_window(tile.height, tile.width)
        r0, c0 = tile.row_off, tile.col_off
        accum[r0 : r0 + tile.height, c0 : c0 + tile.width] += crop * w
        weights[r0 : r0 + tile.height, c0 : c0 + tile.width] += w

    return (accum / np.maximum(weights, 1e-8)).astype(np.float32)
