"""Lightweight probe over Google DeepMind AlphaEarth Satellite Embeddings for baseline comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from cryorisk.ingestion.preprocessing import normalize_multimodal_stack
from cryorisk.segmentation.model import compute_binary_metrics


class AlphaEarthProbe:
    """Pixel-level classifier trained on 64-D AlphaEarth embeddings (or local multi-scale proxy)."""

    def __init__(self, use_mlp: bool = False, max_samples: int = 8000, seed: int = 42) -> None:
        self.scaler = StandardScaler()
        self.clf = (
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, random_state=seed)
            if use_mlp
            else LogisticRegression(max_iter=300, random_state=seed)
        )
        self.max_samples = max_samples
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _to_pixel_matrix(embedding_stack: np.ndarray) -> np.ndarray:
        """Convert (D, H, W) embedding raster into (H*W, D) feature matrix."""
        d, h, w = embedding_stack.shape
        return np.nan_to_num(embedding_stack.reshape(d, h * w).T, nan=0.0).astype(np.float32)

    def fit(self, embedding_stack: np.ndarray, binary_mask: np.ndarray) -> AlphaEarthProbe:
        x = self._to_pixel_matrix(embedding_stack)
        y = (binary_mask.reshape(-1) > 0).astype(np.int32)
        if len(y) > self.max_samples:
            idx = self.rng.choice(len(y), size=self.max_samples, replace=False)
            x, y = x[idx], y[idx]
        x_scaled = self.scaler.fit_transform(x)
        self.clf.fit(x_scaled, y)
        return self

    def predict_proba(self, embedding_stack: np.ndarray) -> np.ndarray:
        _, h, w = embedding_stack.shape
        x = self._to_pixel_matrix(embedding_stack)
        x_scaled = self.scaler.transform(x)
        probs = self.clf.predict_proba(x_scaled)[:, 1]
        return probs.reshape(h, w).astype(np.float32)


def _build_local_multiscale_embedding(stack_12ch: np.ndarray) -> np.ndarray:
    """When offline without GEE AlphaEarth GeoTIFF, construct a 36-D local multi-scale feature map."""
    from scipy.ndimage import gaussian_filter

    norm = normalize_multimodal_stack(stack_12ch)
    feats = [norm]
    for sigma in (2.0, 6.0):
        smoothed = np.stack([gaussian_filter(norm[c], sigma=sigma) for c in range(norm.shape[0])], axis=0)
        feats.append(smoothed)
    return np.concatenate(feats, axis=0).astype(np.float32)


def evaluate_alphaearth_baseline(
    train_stack_or_tif: np.ndarray | Path,
    train_mask: np.ndarray,
    val_stack_or_tif: np.ndarray | Path,
    val_mask: np.ndarray,
    alphaearth_train_tif: Path | None = None,
    alphaearth_val_tif: Path | None = None,
) -> dict[str, float | str]:
    """Fit and evaluate a linear probe on GEE AlphaEarth embeddings (or multi-scale offline proxy)."""
    if alphaearth_train_tif and alphaearth_train_tif.exists() and alphaearth_val_tif and alphaearth_val_tif.exists():
        with rasterio.open(alphaearth_train_tif) as src:
            tr_emb = src.read().astype(np.float32)
        with rasterio.open(alphaearth_val_tif) as src:
            va_emb = src.read().astype(np.float32)
        source_label = "AlphaEarth_64D_GEE_Probe"
    else:
        tr_raw = (
            rasterio.open(train_stack_or_tif).read()
            if isinstance(train_stack_or_tif, Path)
            else train_stack_or_tif
        )
        va_raw = (
            rasterio.open(val_stack_or_tif).read()
            if isinstance(val_stack_or_tif, Path)
            else val_stack_or_tif
        )
        tr_emb = _build_local_multiscale_embedding(tr_raw)
        va_emb = _build_local_multiscale_embedding(va_raw)
        source_label = "Multiscale_Foundation_Proxy_Probe"

    probe = AlphaEarthProbe(use_mlp=False)
    probe.fit(tr_emb, train_mask)
    probs = probe.predict_proba(va_emb)
    metrics = compute_binary_metrics(probs, val_mask)
    return {
        "model": source_label,
        "val_iou": round(metrics["iou"], 4),
        "val_dice": round(metrics["dice"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
    }
