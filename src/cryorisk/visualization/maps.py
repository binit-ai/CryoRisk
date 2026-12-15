"""Publication-quality static figures for CryoRisk verification and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from cryorisk.detection.postprocess import GeoHazardDetection
from cryorisk.ingestion.preprocessing import to_rgb_uint8
from cryorisk.velocity.correlator import VelocityField
from cryorisk.velocity.strain_rate import StrainRateField


def plot_boundary_and_hazards(
    stack: np.ndarray,
    pred_mask: np.ndarray,
    rgi_mask: np.ndarray | None,
    hazards: list[GeoHazardDetection],
    rgi_iou: float,
    retreat_pct: float,
    output_path: Path,
    title: str = "CryoRisk: Glacier Boundary (DeepLabV3+) & Hazards (RF-DETR)",
) -> Path:
    """Save side-by-side RGB + DeepLabV3+/RGI boundary overlay and RF-DETR hazard detections."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = to_rgb_uint8(stack)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=140)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Left: Glacier boundary vs RGI 7.0
    ax0 = axes[0]
    ax0.imshow(rgb)
    ax0.contour(pred_mask.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=1.8)
    if rgi_mask is not None:
        ax0.contour(rgi_mask.astype(float), levels=[0.5], colors=["#FFEA00"], linewidths=1.4, linestyles="--")
    ax0.set_title(f"DeepLabV3+ (cyan) vs RGI 7.0 (yellow) | IoU={rgi_iou:.3f}, Retreat={retreat_pct:.1f}%")
    ax0.axis("off")

    # Right: RF-DETR crevasse & meltwater bounding boxes (clean, legible styling on dense scenes)
    ax1 = axes[1]
    ax1.imshow(rgb)
    mw_haz = [h for h in hazards if h.hazard_type == "meltwater_pool"]
    cr_haz = sorted(
        [h for h in hazards if h.hazard_type == "glacial_crevasse"],
        key=lambda x: x.confidence,
        reverse=True,
    )
    # Keep all meltwater pools plus top high-confidence crevasse boxes for readable overlays
    display_cr = [h for h in cr_haz if h.confidence >= 0.50][:35] or cr_haz[:20]
    for h in display_cr + mw_haz:
        x1, y1, x2, y2 = h.bbox_px
        is_mw = h.hazard_type == "meltwater_pool"
        color = "#00B0FF" if is_mw else "#FF3D00"
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.8 if is_mw else 1.2,
            edgecolor=color,
            facecolor="none",
        )
        ax1.add_patch(rect)
    # Label only meltwater pools and top-8 crevasse detections to prevent text overlap
    for h in mw_haz + display_cr[:8]:
        x1, y1, _, _ = h.bbox_px
        is_mw = h.hazard_type == "meltwater_pool"
        color = "#00B0FF" if is_mw else "#FF3D00"
        ax1.text(
            x1,
            max(0, y1 - 3),
            f"{'MW' if is_mw else 'CR'} {h.confidence:.2f}",
            color=color,
            fontsize=7,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 1, "edgecolor": "none"},
        )
    ax1.set_title(f"RF-DETR Hazards | Meltwater Pools: {len(mw_haz)} (blue) | Crevasses: {len(cr_haz)} (red)")
    ax1.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_velocity_and_strain(
    stack: np.ndarray,
    field: VelocityField,
    strain: StrainRateField,
    output_path: Path,
    bedrock_median_m_yr: float | None = None,
) -> Path:
    """Save surface velocity magnitude + quiver arrows alongside 2D tensile strain rate."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = to_rgb_uint8(stack)
    grid_c, grid_r = np.meshgrid(field.cols, field.rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=140)
    subtitle = f" | Bedrock 0-Check Median={bedrock_median_m_yr:.2f} m/yr" if bedrock_median_m_yr is not None else ""
    fig.suptitle(f"CryoRisk: Sub-Pixel Ice Velocity & 2D Tensile Strain Rate{subtitle}", fontsize=13, fontweight="bold")

    ax0 = axes[0]
    ax0.imshow(rgb, alpha=0.65)
    speed_masked = np.where(field.valid_mask & field.on_glacier, field.speed_m_yr, np.nan)
    vmax_speed = float(np.nanpercentile(speed_masked, 97)) if np.any(np.isfinite(speed_masked)) else 60.0
    im0 = ax0.imshow(
        speed_masked,
        extent=[field.cols[0], field.cols[-1], field.rows[-1], field.rows[0]],
        cmap="turbo",
        vmin=0.0,
        vmax=max(10.0, vmax_speed),
        alpha=0.75,
        interpolation="bilinear",
    )
    step = max(1, len(field.rows) // 18)
    m = field.valid_mask & field.on_glacier
    ax0.quiver(
        grid_c[::step, ::step][m[::step, ::step]],
        grid_r[::step, ::step][m[::step, ::step]],
        field.vx_m_yr[::step, ::step][m[::step, ::step]],
        field.vy_m_yr[::step, ::step][m[::step, ::step]],
        color="white",
        angles="xy",
        scale_units="xy",
        scale=max(0.6, vmax_speed / 22.0),
        width=0.0038,
    )
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="Speed (m/yr)")
    ax0.set_title("Sub-Pixel Surface Velocity (m/yr)")
    ax0.axis("off")

    ax1 = axes[1]
    ax1.imshow(rgb, alpha=0.55)
    strain_masked = np.where(field.valid_mask & field.on_glacier, strain.max_principal_strain_yr, np.nan)
    im1 = ax1.imshow(
        strain_masked,
        extent=[field.cols[0], field.cols[-1], field.rows[-1], field.rows[0]],
        cmap="magma",
        alpha=0.80,
        interpolation="bilinear",
    )
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Max Tensile Strain (1/yr)")
    ax1.set_title("2D Max Principal Tensile Strain Rate (Crevasse Opening)")
    ax1.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_trends_and_ablation(
    temporal_records: list[dict[str, Any]],
    ablation_records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save 2-panel summary: glacier area/hazard trends and sensor modality ablation IoU."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    fig.suptitle("CryoRisk: Temporal Glacier Trends & Multimodal Sensor Ablation", fontsize=13, fontweight="bold")

    ax0 = axes[0]
    if temporal_records:
        dates = [str(r["acquired_at"])[:10] for r in temporal_records]
        areas = [float(r["area_km2"]) for r in temporal_records]
        mw_counts = [int(r.get("meltwater_count", 0)) for r in temporal_records]
        ax0.plot(dates, areas, marker="o", color="#0288D1", linewidth=2.2, label="Glacier Area (km²)")
        ax0.set_ylabel("Glacier Area (km²)", color="#0288D1")
        ax0_r = ax0.twinx()
        ax0_r.bar(dates, mw_counts, alpha=0.28, color="#FF7043", width=0.35, label="Meltwater Pools")
        ax0_r.set_ylabel("Detected Meltwater Pools", color="#FF7043")
    ax0.set_title("Glacier Retreat & Meltwater Pool Growth")
    ax0.grid(True, alpha=0.25)

    ax1 = axes[1]
    if ablation_records:
        label_map = {
            "NDSI_Threshold_Baseline": "NDSI\nBaseline",
            "DeepLabV3+ (s2_only)": "DLV3+\n(S2)",
            "DeepLabV3+ (s2_s1)": "DLV3+\n(S2+S1)",
            "DeepLabV3+ (s2_s1_dem)": "DLV3+\n(S2+S1+DEM)",
            "Multiscale_Foundation_Proxy_Probe": "Foundation\nProbe",
            "AlphaEarth_64D_GEE_Probe": "AlphaEarth\n64D Probe",
        }
        names = [label_map.get(str(r["model"]), str(r["model"])) for r in ablation_records]
        ious = [float(r["val_iou"]) for r in ablation_records]
        colors = ["#90A4AE", "#42A5F5", "#26A69A", "#1B5E20", "#AB47BC"][: len(names)]
        bars = ax1.bar(names, ious, color=colors)
        ax1.set_ylim(0.0, 1.08)
        ax1.set_ylabel("Validation IoU")
        for bar, val in zip(bars, ious, strict=True):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)
    ax1.set_title("Sensor Modality Ablation & Foundation Model Probe")
    ax1.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
