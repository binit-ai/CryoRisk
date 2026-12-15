"""PostGIS spatial trend analytics and physics-coupled H3 CryoRisk scoring."""

from __future__ import annotations

from typing import Any

import h3
import numpy as np
from shapely.geometry import Polygon
from sqlalchemy import text

from cryorisk.config import CryoRiskConfig
from cryorisk.db.repository import CryoRiskRepository


def _h3_to_polygon_wgs84(cell: str) -> Polygon:
    """Convert an H3 cell index to a WGS84 Shapely Polygon (supports h3 v3 and v4)."""
    if hasattr(h3, "cell_to_boundary"):
        lat_lng = h3.cell_to_boundary(cell)
        coords = [(float(lon), float(lat)) for lat, lon in lat_lng]
    else:
        coords = [(float(lon), float(lat)) for lon, lat in h3.h3_to_geo_boundary(cell, geo_json=True)]
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    return Polygon(coords)


def _classify_risk(score: float) -> str:
    if score >= 75.0:
        return "CRITICAL"
    if score >= 50.0:
        return "HIGH"
    if score >= 25.0:
        return "MODERATE"
    return "LOW"


def compute_h3_cryorisk_zones(
    repo: CryoRiskRepository,
    acquisition_id: int,
    config: CryoRiskConfig,
    velocity_t2_acquisition_id: int | None = None,
) -> list[dict[str, Any]]:
    """Aggregate hazards + velocity + 2D tensile strain per H3 hex cell and persist CryoRisk scores.

    Couples glaciological physics inside PostGIS:
      - Meltwater pool abundance & area
      - Crevasse count & density
      - Max principal tensile strain rate (crevasse opening stress)
      - Surface velocity magnitude
      - Hydrofracture spatial overlap: meltwater pools within 150 m of crevasses (ST_DWithin)
    """
    vel_acq = velocity_t2_acquisition_id if velocity_t2_acquisition_id is not None else acquisition_id
    w = config.risk_weights

    # 1. Aggregate hazards & hydrofracture proximity per H3 cell directly in PostGIS
    agg_sql = text(
        """
        WITH h3_hazards AS (
            SELECT
                h3_index,
                COUNT(*) FILTER (WHERE hazard_type = 'meltwater_pool') AS meltwater_count,
                COALESCE(SUM(area_m2) FILTER (WHERE hazard_type = 'meltwater_pool'), 0.0) AS meltwater_area_m2,
                COUNT(*) FILTER (WHERE hazard_type = 'glacial_crevasse') AS crevasse_count,
                COALESCE(SUM(area_m2) FILTER (WHERE hazard_type = 'glacial_crevasse'), 0.0) AS crevasse_area_m2
            FROM detected_hazards
            WHERE acquisition_id = :acq_id AND h3_index IS NOT NULL
            GROUP BY h3_index
        ),
        hydro_overlap AS (
            SELECT DISTINCT mw.h3_index
            FROM detected_hazards mw
            JOIN detected_hazards cr
              ON mw.acquisition_id = cr.acquisition_id
             AND mw.hazard_type = 'meltwater_pool'
             AND cr.hazard_type = 'glacial_crevasse'
             AND ST_DWithin(mw.geom::geography, cr.geom::geography, 200.0)
            WHERE mw.acquisition_id = :acq_id AND mw.h3_index IS NOT NULL
        ),
        h3_vel AS (
            SELECT
                h3_index,
                AVG(speed_m_yr) AS mean_speed_m_yr,
                MAX(COALESCE(max_principal_strain_yr, 0.0)) AS max_tensile_strain_yr
            FROM velocity_vectors
            WHERE (t2_acquisition_id = :vel_acq OR t1_acquisition_id = :vel_acq)
              AND on_glacier = TRUE
              AND h3_index IS NOT NULL
            GROUP BY h3_index
        ),
        all_cells AS (
            SELECT h3_index FROM h3_hazards
            UNION
            SELECT h3_index FROM h3_vel
        )
        SELECT
            c.h3_index,
            COALESCE(hz.meltwater_count, 0) AS meltwater_count,
            COALESCE(hz.meltwater_area_m2, 0.0) AS meltwater_area_m2,
            COALESCE(hz.crevasse_count, 0) AS crevasse_count,
            COALESCE(hz.crevasse_area_m2, 0.0) AS crevasse_area_m2,
            COALESCE(v.mean_speed_m_yr, 0.0) AS mean_speed_m_yr,
            COALESCE(v.max_tensile_strain_yr, 0.0) AS max_tensile_strain_yr,
            (ho.h3_index IS NOT NULL) AS hydrofracture_overlap
        FROM all_cells c
        LEFT JOIN h3_hazards hz ON hz.h3_index = c.h3_index
        LEFT JOIN h3_vel v ON v.h3_index = c.h3_index
        LEFT JOIN hydro_overlap ho ON ho.h3_index = c.h3_index
        """
    )

    with repo.engine.connect() as conn:
        rows = conn.execute(agg_sql, {"acq_id": acquisition_id, "vel_acq": vel_acq}).mappings().all()

    if not rows:
        return []

    max_speed = max(float(max(r["mean_speed_m_yr"] for r in rows)), 30.0)
    max_strain = max(float(max(r["max_tensile_strain_yr"] for r in rows)), 0.05)

    scored_zones: list[dict[str, Any]] = []
    for r in rows:
        mw_norm = min(1.0, (float(r["meltwater_count"]) * 0.45) + (float(r["meltwater_area_m2"]) / 25000.0))
        cr_norm = min(1.0, (float(r["crevasse_count"]) * 0.45) + (float(r["crevasse_area_m2"]) / 35000.0))
        strain_norm = min(1.0, max(0.0, float(r["max_tensile_strain_yr"])) / max_strain)
        speed_norm = min(1.0, max(0.0, float(r["mean_speed_m_yr"])) / max_speed)

        base_score = 100.0 * (
            w.meltwater_proximity * mw_norm
            + w.crevasse_density * cr_norm
            + w.tensile_strain * strain_norm
            + w.velocity_anomaly * speed_norm
        )
        # Hydrofracture amplification when meltwater sits within 200 m of crevasses + tensile strain
        hydro = bool(r["hydrofracture_overlap"]) or (
            int(r["meltwater_count"]) > 0 and int(r["crevasse_count"]) > 0
        )
        if hydro:
            base_score = min(100.0, base_score + 18.0)

        score = round(float(np.clip(base_score, 0.0, 100.0)), 2)
        level = _classify_risk(score)
        poly = _h3_to_polygon_wgs84(str(r["h3_index"]))

        scored_zones.append(
            {
                "acquisition_id": acquisition_id,
                "h3_index": str(r["h3_index"]),
                "h3_resolution": config.database.h3_resolution,
                "meltwater_count": int(r["meltwater_count"]),
                "meltwater_area_m2": float(r["meltwater_area_m2"]),
                "crevasse_count": int(r["crevasse_count"]),
                "crevasse_area_m2": float(r["crevasse_area_m2"]),
                "mean_speed_m_yr": float(r["mean_speed_m_yr"]),
                "max_tensile_strain_yr": float(r["max_tensile_strain_yr"]),
                "hydrofracture_overlap": hydro,
                "cryorisk_score": score,
                "risk_level": level,
                "wkt": poly.wkt,
            }
        )

    with repo.engine.begin() as conn:
        conn.execute(text("DELETE FROM risk_zones WHERE acquisition_id = :acq_id"), {"acq_id": acquisition_id})
        conn.execute(
            text(
                """
                INSERT INTO risk_zones (
                    acquisition_id, h3_index, h3_resolution,
                    meltwater_count, meltwater_area_m2, crevasse_count, crevasse_area_m2,
                    mean_speed_m_yr, max_tensile_strain_yr, hydrofracture_overlap,
                    cryorisk_score, risk_level, geom
                )
                VALUES (
                    :acquisition_id, :h3_index, :h3_resolution,
                    :meltwater_count, :meltwater_area_m2, :crevasse_count, :crevasse_area_m2,
                    :mean_speed_m_yr, :max_tensile_strain_yr, :hydrofracture_overlap,
                    :cryorisk_score, :risk_level, ST_GeomFromText(:wkt, 4326)
                )
                """
            ),
            scored_zones,
        )

    scored_zones.sort(key=lambda z: z["cryorisk_score"], reverse=True)
    return scored_zones


def compute_retreat_trend(repo: CryoRiskRepository, glacier_rgi_id: str) -> dict[str, Any]:
    """Compute PostGIS spatial area difference vs RGI 7.0 baseline and annual retreat rate."""
    sql = text(
        """
        SELECT
            a.scene_id,
            EXTRACT(EPOCH FROM a.acquired_at) / 31557600.0 AS year_float,
            a.acquired_at,
            gb.area_km2,
            g.reference_area_km2,
            ST_Area(ST_Difference(g.geom, gb.geom)::geography) / 1e6 AS spatial_loss_km2,
            gb.rgi_iou
        FROM glacier_boundaries gb
        JOIN acquisitions a ON a.id = gb.acquisition_id
        JOIN glaciers g ON g.rgi_id = gb.glacier_rgi_id
        WHERE gb.glacier_rgi_id = :rgi_id
        ORDER BY a.acquired_at ASC
        """
    )
    with repo.engine.connect() as conn:
        rows = conn.execute(sql, {"rgi_id": glacier_rgi_id}).mappings().all()

    if not rows:
        return {"glacier_rgi_id": glacier_rgi_id, "epochs": 0, "annual_retreat_km2_yr": 0.0, "series": []}

    years = np.array([float(r["year_float"]) for r in rows], dtype=np.float64)
    areas = np.array([float(r["area_km2"]) for r in rows], dtype=np.float64)
    if len(rows) >= 2 and (years[-1] - years[0]) > 1e-4:
        slope, _ = np.polyfit(years - years[0], areas, deg=1)
        annual_retreat = float(-slope)  # positive = shrinking
    else:
        annual_retreat = 0.0

    return {
        "glacier_rgi_id": glacier_rgi_id,
        "epochs": len(rows),
        "rgi_reference_area_km2": round(float(rows[0]["reference_area_km2"]), 4),
        "latest_area_km2": round(float(rows[-1]["area_km2"]), 4),
        "latest_spatial_loss_km2": round(float(rows[-1]["spatial_loss_km2"]), 4),
        "annual_retreat_km2_yr": round(annual_retreat, 4),
        "series": [
            {
                "scene_id": str(r["scene_id"]),
                "acquired_at": r["acquired_at"].isoformat(),
                "area_km2": round(float(r["area_km2"]), 4),
                "spatial_loss_km2": round(float(r["spatial_loss_km2"]), 4),
                "rgi_iou": round(float(r["rgi_iou"] or 0.0), 4),
            }
            for r in rows
        ],
    }


def compute_hazard_overlap_stats(
    repo: CryoRiskRepository,
    acquisition_id: int,
    proximity_meters: float = 200.0,
) -> dict[str, Any]:
    """Use PostGIS ST_DWithin to count meltwater pools located near active crevasse fields."""
    sql = text(
        """
        SELECT
            (SELECT COUNT(*) FROM detected_hazards WHERE acquisition_id = :acq AND hazard_type = 'meltwater_pool') AS total_meltwater,
            (SELECT COUNT(*) FROM detected_hazards WHERE acquisition_id = :acq AND hazard_type = 'glacial_crevasse') AS total_crevasses,
            (
                SELECT COUNT(DISTINCT mw.id)
                FROM detected_hazards mw
                JOIN detected_hazards cr
                  ON mw.acquisition_id = cr.acquisition_id
                 AND mw.hazard_type = 'meltwater_pool'
                 AND cr.hazard_type = 'glacial_crevasse'
                 AND ST_DWithin(mw.geom::geography, cr.geom::geography, :dist_m)
                WHERE mw.acquisition_id = :acq
            ) AS meltwater_near_crevasses
        """
    )
    with repo.engine.connect() as conn:
        row = conn.execute(sql, {"acq": acquisition_id, "dist_m": proximity_meters}).mappings().one()
    return {
        "acquisition_id": acquisition_id,
        "proximity_meters": proximity_meters,
        "total_meltwater": int(row["total_meltwater"]),
        "total_crevasses": int(row["total_crevasses"]),
        "meltwater_near_crevasses": int(row["meltwater_near_crevasses"]),
    }
