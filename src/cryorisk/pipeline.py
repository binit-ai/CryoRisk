"""End-to-end CryoRisk pipeline orchestrator wiring all 7 geospatial & ML stages."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import rasterize
from shapely.geometry import box

from cryorisk.config import CryoRiskConfig
from cryorisk.db.analytics import (
    compute_h3_cryorisk_zones,
    compute_hazard_overlap_stats,
    compute_retreat_trend,
)
from cryorisk.db.repository import CryoRiskRepository
from cryorisk.detection.rf_detr import RFDETRHazardDetector
from cryorisk.ingestion.datasets import load_rgi_polygons
from cryorisk.ingestion.gee_client import GEEIngestionClient, SceneArtifact
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.ingestion.stac_client import STACIngestionClient
from cryorisk.labeling.dataset_builder import build_training_datasets
from cryorisk.segmentation.alphaearth_baseline import evaluate_alphaearth_baseline
from cryorisk.segmentation.infer import predict_scene_glacier_boundary
from cryorisk.segmentation.rgi_benchmark import benchmark_against_rgi
from cryorisk.segmentation.train import run_modality_ablation, train_deeplabv3plus
from cryorisk.velocity.correlator import estimate_surface_velocity
from cryorisk.velocity.filtering import correct_stable_terrain_shift, filter_velocity_field
from cryorisk.velocity.strain_rate import compute_strain_rate_field
from cryorisk.velocity.validation import (
    cross_validate_with_reference_velocity,
    evaluate_stable_terrain_bias,
    run_synthetic_displacement_benchmark,
)
from cryorisk.visualization.maps import (
    plot_boundary_and_hazards,
    plot_trends_and_ablation,
    plot_velocity_and_strain,
)


def _raster_footprint_wgs84(tif_path: Path) -> Any:
    with rasterio.open(tif_path) as src:
        b = src.bounds
        poly = box(b.left, b.bottom, b.right, b.top)
        gdf = gpd.GeoDataFrame([{"geometry": poly}], crs=src.crs).to_crs("EPSG:4326")
        return gdf.geometry.iloc[0]


def _rasterize_rgi_to_scene(rgi_path: Path, tif_path: Path, target_crs: str) -> np.ndarray:
    """Rasterize official RGI v7.0 polygons onto a scene's exact pixel grid."""
    rgi_gdf = load_rgi_polygons(rgi_path, target_crs=target_crs)
    with rasterio.open(tif_path) as src:
        shapes_gen = [(geom, 1) for geom in rgi_gdf.geometry if geom is not None and not geom.is_empty]
        if not shapes_gen:
            return np.zeros((src.height, src.width), dtype=bool)
        mask = rasterize(
            shapes_gen,
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            dtype="uint8",
        )
        return mask.astype(bool)


def run_full_pipeline(
    config: CryoRiskConfig,
    project_root: Path | None = None,
    skip_db: bool = False,
    run_ablation: bool = True,
    epochs: int | None = None,
    use_sam2: bool = False,
    use_official_rfdetr: bool = False,
) -> dict[str, Any]:
    """Execute the full CryoRisk pipeline from ingestion through PostGIS analytics & figures."""
    torch.manual_seed(42)
    np.random.seed(42)
    root = project_root or Path.cwd()
    data_dir = config.resolve_path(config.data_dir, root=root)
    out_dir = config.resolve_path(config.outputs_dir, root=root)
    raw_dir = data_dir / "raw"
    ds_dir = data_dir / "datasets"
    models_dir = out_dir / "models"
    figs_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    for d in (raw_dir, ds_dir, models_dir, figs_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion (GEE, real Planetary Computer STAC, or physical Khumbu/Imja sample time series)
    artifacts: list[SceneArtifact]
    gt_map: dict[str, Any] = {}
    ingestion_source = "sample"

    if config.ingestion.mode == "stac":
        stac = STACIngestionClient(config)
        artifacts = stac.ingest_time_series(
            raw_dir,
            windows=[
                ("khumbu_real_2023", "2023-10-01", "2023-11-30"),
                ("khumbu_real_2024", "2024-10-01", "2024-11-30"),
                ("khumbu_real_2025", "2025-10-01", "2025-11-30"),
            ],
            gsd_meters=config.region.gsd_meters,
        )
        ingestion_source = "planetary_computer_stac_real"
    elif config.ingestion.mode in ("gee", "auto"):
        try:
            if config.ingestion.mode == "gee" or config.ingestion.gee_project:
                gee = GEEIngestionClient(config)
                artifacts = gee.ingest_time_series(
                    raw_dir,
                    windows=[
                        ("khumbu_20231101", "2023-10-01", "2023-11-30"),
                        ("khumbu_20241101", "2024-10-01", "2024-11-30"),
                        ("khumbu_20251101", "2025-10-01", "2025-11-30"),
                    ],
                    project_root=root,
                )
                ingestion_source = "google_earth_engine"
            else:
                raise RuntimeError("GEE project not configured; using physical Khumbu/Imja sample scenes.")
        except Exception:
            if config.ingestion.mode == "gee":
                raise
            artifacts, gt_map = generate_sample_time_series(
                raw_dir,
                gsd_meters=config.region.gsd_meters,
                target_crs=config.region.target_crs,
            )
    else:
        artifacts, gt_map = generate_sample_time_series(
            raw_dir,
            gsd_meters=config.region.gsd_meters,
            target_crs=config.region.target_crs,
        )

    scene_paths = [a.geotiff_path for a in artifacts]
    rgi_path = artifacts[0].rgi_baseline_path
    if gt_map:
        rgi_mask_map = {sid: gt.rgi_mask for sid, gt in gt_map.items()}
    elif rgi_path is not None and rgi_path.exists():
        rgi_mask_map = {
            a.scene_id: _rasterize_rgi_to_scene(rgi_path, a.geotiff_path, config.region.target_crs)
            for a in artifacts
        }
    else:
        rgi_mask_map = None

    # 2. SAM 2 + NeRD Physics-Guided Auto-Labeling & Spatial Dataset Export
    ds_summary = build_training_datasets(
        scene_paths=scene_paths,
        output_dir=ds_dir,
        config=config,
        rgi_mask_map=rgi_mask_map,
        prefer_sam2=use_sam2,
    )

    # 3. DeepLabV3+ Segmentation Training + Sensor Ablation + AlphaEarth Probe
    seg_epochs = epochs if epochs is not None else config.segmentation.epochs
    ablation_records: list[dict[str, Any]] = []
    if run_ablation:
        ablation_records = run_modality_ablation(
            seg_dataset_dir=ds_summary.seg_dir,
            output_dir=models_dir,
            config=config,
            epochs=seg_epochs,
        )
        best_ckpt = models_dir / f"deeplabv3plus_{config.segmentation.modality}.pt"
        train_seg_res_iou = next(
            (r["val_iou"] for r in ablation_records if r["modality"] == config.segmentation.modality),
            0.0,
        )
    else:
        best_ckpt = models_dir / "deeplabv3plus_best.pt"
        seg_res = train_deeplabv3plus(
            seg_dataset_dir=ds_summary.seg_dir,
            config=config,
            checkpoint_path=best_ckpt,
            epochs=seg_epochs,
        )
        train_seg_res_iou = seg_res.best_val_iou
        ablation_records.append(
            {
                "model": f"DeepLabV3+ ({config.segmentation.modality})",
                "modality": config.segmentation.modality,
                "val_iou": seg_res.best_val_iou,
                "val_dice": seg_res.best_val_dice,
            }
        )

    # AlphaEarth / Foundation Embedding comparison baseline
    if len(artifacts) >= 2 and (gt_map or rgi_mask_map):
        with rasterio.open(artifacts[0].geotiff_path) as s0, rasterio.open(artifacts[-1].geotiff_path) as s1:
            st0, st1 = s0.read(), s1.read()
        tr_m = gt_map[artifacts[0].scene_id].glacier_mask if gt_map else rgi_mask_map[artifacts[0].scene_id]
        va_m = gt_map[artifacts[-1].scene_id].glacier_mask if gt_map else rgi_mask_map[artifacts[-1].scene_id]
        ae_res = evaluate_alphaearth_baseline(
            train_stack_or_tif=st0,
            train_mask=tr_m,
            val_stack_or_tif=st1,
            val_mask=va_m,
            alphaearth_train_tif=artifacts[0].alphaearth_path,
            alphaearth_val_tif=artifacts[-1].alphaearth_path,
        )
        ablation_records.append(ae_res)

    # 4. RF-DETR Hazard Detector Training
    detector = RFDETRHazardDetector(config, prefer_official_rfdetr=use_official_rfdetr)
    det_epochs = epochs if epochs is not None else config.detection.epochs
    det_ckpt = models_dir / "rfdetr_best.pt"
    det_train_res = detector.train(
        det_dataset_dir=ds_summary.det_dir,
        checkpoint_path=det_ckpt,
        epochs=det_epochs,
    )

    # 5. Per-Epoch Inference (DeepLabV3+ Boundaries + RGI 7.0 Benchmark + RF-DETR Hazards)
    per_scene_outputs: list[dict[str, Any]] = []
    for art in artifacts:
        seg_pred = predict_scene_glacier_boundary(art.geotiff_path, best_ckpt, config)
        with rasterio.open(art.geotiff_path) as bsrc:
            sb = bsrc.bounds
            scene_box_utm = box(sb.left, sb.bottom, sb.right, sb.top)
        rgi_report = (
            benchmark_against_rgi(
                seg_pred.geometry_utm,
                rgi_path=rgi_path,
                scene_id=art.scene_id,
                target_crs=config.region.target_crs,
                scene_footprint_utm=scene_box_utm,
            )
            if rgi_path is not None and rgi_path.exists()
            else None
        )
        hazards = detector.detect_scene_hazards(
            art.geotiff_path,
            glacier_mask=seg_pred.binary_mask.astype(bool),
            physics_fusion=True,
        )
        per_scene_outputs.append(
            {
                "artifact": art,
                "seg_pred": seg_pred,
                "rgi_report": rgi_report,
                "hazards": hazards,
            }
        )

    # 6. Sub-Pixel Surface Velocity + 2D Strain Rate + 3-Layer Validation
    synth_val = run_synthetic_displacement_benchmark(method=config.velocity.method)
    velocity_pairs: list[dict[str, Any]] = []
    for i in range(len(per_scene_outputs) - 1):
        s1_info = per_scene_outputs[i]
        s2_info = per_scene_outputs[i + 1]
        a1: SceneArtifact = s1_info["artifact"]
        a2: SceneArtifact = s2_info["artifact"]
        dt_days = float(
            (
                datetime.fromisoformat(a2.acquired_at.replace("Z", "+00:00"))
                - datetime.fromisoformat(a1.acquired_at.replace("Z", "+00:00"))
            ).days
        )
        with rasterio.open(a1.geotiff_path) as src1, rasterio.open(a2.geotiff_path) as src2:
            # Track NIR band (index 3) — sharpest optical surface texture on glaciers
            img1 = src1.read(4)
            img2 = src2.read(4)
            transform = src1.transform
            crs_str = src1.crs.to_string() if src1.crs else config.region.target_crs

        pred_ice_mask = s1_info["seg_pred"].binary_mask.astype(bool)
        rgi_m = rgi_mask_map.get(a1.scene_id) if rgi_mask_map else None
        # Exclude both predicted glacier and historical RGI extent when flagging off-glacier bedrock
        ice_exclusion = (pred_ice_mask | rgi_m) if rgi_m is not None else pred_ice_mask
        if float(ice_exclusion.mean()) > 0.85 and rgi_m is not None:
            ice_exclusion = rgi_m

        raw_vel = estimate_surface_velocity(
            img1,
            img2,
            dt_days=max(1.0, dt_days),
            gsd_meters=config.region.gsd_meters,
            chip_size=config.velocity.chip_size,
            search_radius=config.velocity.search_radius,
            step_size=config.velocity.step_size,
            method=config.velocity.method,
            upsample_factor=config.velocity.upsample_factor,
            glacier_mask=ice_exclusion,
            transform=transform,
            crs=crs_str,
        )
        filt_vel = filter_velocity_field(
            raw_vel,
            min_correlation=config.velocity.min_correlation,
            min_snr=config.velocity.min_snr,
            max_speed_m_yr=config.velocity.max_speed_m_yr,
            median_size=config.velocity.median_filter_size,
        )
        filt_vel = correct_stable_terrain_shift(filt_vel)
        strain = compute_strain_rate_field(filt_vel, smoothing_sigma=config.velocity.strain_smoothing_sigma)
        bedrock_check = evaluate_stable_terrain_bias(filt_vel)

        ref_xval = None
        its_live_tif = raw_dir / "its_live_v2_hma_speed.tif"
        if a1.scene_id in gt_map and a2.scene_id in gt_map:
            gt1 = gt_map[a1.scene_id]
            gt2 = gt_map[a2.scene_id]
            true_dx_step = gt2.true_dx_px - gt1.true_dx_px
            true_dy_step = gt2.true_dy_px - gt1.true_dy_px
            true_speed_m_yr = np.hypot(true_dx_step, true_dy_step) * config.region.gsd_meters * (365.25 / max(1.0, dt_days))
            ref_xval = cross_validate_with_reference_velocity(filt_vel, true_speed_m_yr)
        elif its_live_tif.exists():
            with rasterio.open(its_live_tif) as its_src:
                its_speed = its_src.read(1).astype(np.float32)
            ref_xval = cross_validate_with_reference_velocity(filt_vel, its_speed)

        velocity_pairs.append(
            {
                "t1_scene_id": a1.scene_id,
                "t2_scene_id": a2.scene_id,
                "dt_days": dt_days,
                "velocity": filt_vel,
                "strain": strain,
                "bedrock_check": bedrock_check,
                "reference_xval": ref_xval,
            }
        )

    # 7. PostGIS Spatial Ingestion & H3 CryoRisk Analytics
    db_summary: dict[str, Any] = {"enabled": not skip_db}
    if not skip_db:
        repo = CryoRiskRepository(config)
        repo.init_schema()
        rgi_id_primary = config.region.rgi_ids[0]

        if rgi_path is not None and rgi_path.exists():
            rgi_gdf = load_rgi_polygons(rgi_path, target_crs="EPSG:4326")
            for _, row in rgi_gdf.iterrows():
                rgi_id_primary = str(row["rgi_id"])
                repo.upsert_glacier(
                    rgi_id=rgi_id_primary,
                    name=str(row.get("name", config.region.name)),
                    region=str(row.get("region", config.region.rgi_region)),
                    geom_wgs84=row.geometry,
                    epoch_year=int(row.get("rgi_epoch_year", 2000)),
                )

        acq_id_by_scene: dict[str, int] = {}
        for item in per_scene_outputs:
            art = item["artifact"]
            seg_pred = item["seg_pred"]
            rgi_rep = item["rgi_report"]
            hazards = item["hazards"]

            footprint = _raster_footprint_wgs84(art.geotiff_path)
            acq_id = repo.upsert_acquisition(
                scene_id=art.scene_id,
                glacier_rgi_id=rgi_id_primary,
                sensor=art.sensor,
                acquired_at=art.acquired_at,
                footprint_wgs84=footprint,
                cloud_cover_pct=art.cloud_cover_pct,
                gsd_meters=art.gsd_meters,
                source_path=str(art.geotiff_path),
                metadata={"ingestion_source": ingestion_source},
            )
            acq_id_by_scene[art.scene_id] = acq_id

            if not seg_pred.geometry_wgs84.is_empty:
                repo.upsert_glacier_boundary(
                    acquisition_id=acq_id,
                    glacier_rgi_id=rgi_id_primary,
                    model_name=f"deeplabv3plus_{seg_pred.modality}",
                    modality=seg_pred.modality,
                    geom_wgs84=seg_pred.geometry_wgs84,
                    area_km2=seg_pred.area_km2,
                    rgi_iou=rgi_rep.iou if rgi_rep else None,
                    rgi_dice=rgi_rep.dice if rgi_rep else None,
                    retreat_km2=rgi_rep.retreat_km2 if rgi_rep else None,
                    retreat_pct=rgi_rep.retreat_pct if rgi_rep else None,
                )
            repo.replace_detected_hazards(acq_id, hazards, model_name=det_train_res.backend)

        total_vel_inserted = 0
        for vp in velocity_pairs:
            t1_id = acq_id_by_scene[vp["t1_scene_id"]]
            t2_id = acq_id_by_scene[vp["t2_scene_id"]]
            total_vel_inserted += repo.replace_velocity_vectors(
                t1_acquisition_id=t1_id,
                t2_acquisition_id=t2_id,
                field=vp["velocity"],
                strain=vp["strain"],
            )

        # Compute H3 CryoRisk zones per acquisition
        latest_risk_zones = []
        latest_overlap = {}
        for idx, item in enumerate(per_scene_outputs):
            acq_id = acq_id_by_scene[item["artifact"].scene_id]
            vel_ref_acq = acq_id_by_scene[per_scene_outputs[max(1, idx)]["artifact"].scene_id] if len(per_scene_outputs) > 1 else acq_id
            zones = compute_h3_cryorisk_zones(repo, acq_id, config, velocity_t2_acquisition_id=vel_ref_acq)
            latest_risk_zones = zones
            latest_overlap = compute_hazard_overlap_stats(repo, acq_id)

        retreat_trend = compute_retreat_trend(repo, rgi_id_primary)
        db_summary.update(
            {
                "postgis_version": repo.healthcheck(),
                "acquisitions_stored": len(acq_id_by_scene),
                "velocity_vectors_stored": total_vel_inserted,
                "latest_h3_risk_zones": len(latest_risk_zones),
                "max_cryorisk_score": latest_risk_zones[0]["cryorisk_score"] if latest_risk_zones else 0.0,
                "latest_hazard_overlap": latest_overlap,
                "retreat_trend": retreat_trend,
            }
        )

    # 8. Generate Publication-Quality Figures & JSON Summary Report
    latest = per_scene_outputs[-1]
    with rasterio.open(latest["artifact"].geotiff_path) as src:
        latest_stack = src.read()

    fig_boundary = plot_boundary_and_hazards(
        stack=latest_stack,
        pred_mask=latest["seg_pred"].binary_mask,
        rgi_mask=rgi_mask_map.get(latest["artifact"].scene_id) if rgi_mask_map else None,
        hazards=latest["hazards"],
        rgi_iou=latest["rgi_report"].iou if latest["rgi_report"] else 0.0,
        retreat_pct=latest["rgi_report"].retreat_pct if latest["rgi_report"] else 0.0,
        output_path=figs_dir / "glacier_boundary_and_hazards.png",
    )

    fig_vel = None
    if velocity_pairs:
        vp_last = velocity_pairs[-1]
        fig_vel = plot_velocity_and_strain(
            stack=latest_stack,
            field=vp_last["velocity"],
            strain=vp_last["strain"],
            output_path=figs_dir / "velocity_and_strain.png",
            bedrock_median_m_yr=vp_last["bedrock_check"].median_speed_m_yr,
        )

    temporal_records = [
        {
            "scene_id": item["artifact"].scene_id,
            "acquired_at": item["artifact"].acquired_at,
            "area_km2": round(item["seg_pred"].area_km2, 4),
            "rgi_iou": round(item["rgi_report"].iou, 4) if item["rgi_report"] else 0.0,
            "retreat_pct": round(item["rgi_report"].retreat_pct, 2) if item["rgi_report"] else 0.0,
            "meltwater_count": sum(1 for h in item["hazards"] if h.hazard_type == "meltwater_pool"),
            "crevasse_count": sum(1 for h in item["hazards"] if h.hazard_type == "glacial_crevasse"),
        }
        for item in per_scene_outputs
    ]
    fig_trends = plot_trends_and_ablation(
        temporal_records=temporal_records,
        ablation_records=ablation_records,
        output_path=figs_dir / "trends_and_ablation.png",
    )

    summary = {
        "project": config.project_name,
        "region": config.region.name,
        "ingestion_source": ingestion_source,
        "scenes_processed": len(artifacts),
        "labeling": {
            "backend": ds_summary.backend,
            "split_counts": ds_summary.split_counts,
            "total_hazard_boxes": ds_summary.total_hazard_boxes,
        },
        "segmentation": {
            "primary_modality": config.segmentation.modality,
            "best_val_iou": round(float(train_seg_res_iou), 4),
            "ablation": ablation_records,
        },
        "detection": {
            "backend": det_train_res.backend,
            "final_train_loss": round(float(det_train_res.final_loss), 4),
        },
        "temporal_scenes": temporal_records,
        "velocity_validation": {
            "synthetic_benchmark": synth_val.to_dict(),
            "pairs": [
                {
                    "pair": f"{vp['t1_scene_id']} -> {vp['t2_scene_id']}",
                    "dt_days": vp["dt_days"],
                    "mean_glacier_speed_m_yr": round(
                        float(
                            np.nanmean(
                                vp["velocity"].speed_m_yr[
                                    vp["velocity"].valid_mask & vp["velocity"].on_glacier
                                ]
                            )
                        ),
                        2,
                    )
                    if np.any(vp["velocity"].valid_mask & vp["velocity"].on_glacier)
                    else 0.0,
                    "bedrock_median_speed_m_yr": vp["bedrock_check"].median_speed_m_yr,
                    "bedrock_passed": vp["bedrock_check"].passed,
                    "reference_r2": vp["reference_xval"].r2 if vp["reference_xval"] else None,
                    "reference_rmse_m_yr": vp["reference_xval"].rmse_m_yr if vp["reference_xval"] else None,
                }
                for vp in velocity_pairs
            ],
        },
        "postgis": db_summary,
        "figures": {
            "boundary_and_hazards": str(fig_boundary),
            "velocity_and_strain": str(fig_vel) if fig_vel else None,
            "trends_and_ablation": str(fig_trends),
        },
    }

    report_path = reports_dir / "pipeline_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["report_path"] = str(report_path)
    return summary
