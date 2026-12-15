"""SQLAlchemy + PostGIS spatial repository for CryoRisk pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely import force_2d
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from cryorisk.config import CryoRiskConfig
from cryorisk.detection.postprocess import GeoHazardDetection
from cryorisk.velocity.correlator import VelocityField
from cryorisk.velocity.strain_rate import StrainRateField


def _as_multipolygon_wkt(geom: BaseGeometry) -> str:
    geom_2d = force_2d(geom)
    if isinstance(geom_2d, Polygon):
        return MultiPolygon([geom_2d]).wkt
    if isinstance(geom_2d, MultiPolygon):
        return geom_2d.wkt
    raise TypeError(f"Expected Polygon or MultiPolygon, got {type(geom_2d).__name__}")


def _latlng_to_h3(lat: float, lon: float, resolution: int = 8) -> str:
    if hasattr(h3, "latlng_to_cell"):
        return str(h3.latlng_to_cell(lat, lon, resolution))
    return str(h3.geo_to_h3(lat, lon, resolution))


class CryoRiskRepository:
    """Idempotent PostGIS data access layer for glacier boundaries, hazards, velocities, and risk."""

    def __init__(self, config: CryoRiskConfig, engine: Engine | None = None) -> None:
        self.config = config
        self.engine = engine or create_engine(config.database.sqlalchemy_url, future=True)

    def healthcheck(self) -> str:
        with self.engine.connect() as conn:
            return str(conn.execute(text("SELECT PostGIS_Version()")).scalar_one())

    def init_schema(self, schema_path: Path | None = None) -> None:
        sql_path = schema_path or (Path(__file__).parent / "schema.sql")
        sql_text = sql_path.read_text(encoding="utf-8")
        with self.engine.begin() as conn:
            conn.exec_driver_sql(sql_text)

    def upsert_glacier(
        self,
        rgi_id: str,
        name: str,
        region: str,
        geom_wgs84: BaseGeometry,
        epoch_year: int = 2000,
    ) -> int:
        wkt = _as_multipolygon_wkt(geom_wgs84)
        stmt = text(
            """
            INSERT INTO glaciers (rgi_id, name, region, rgi_epoch_year, reference_area_km2, geom)
            VALUES (
                :rgi_id, :name, :region, :epoch_year,
                ST_Area(ST_Force2D(ST_GeomFromText(:wkt, 4326))::geography) / 1e6,
                ST_Multi(ST_Force2D(ST_GeomFromText(:wkt, 4326)))
            )
            ON CONFLICT (rgi_id) DO UPDATE SET
                name = EXCLUDED.name,
                region = EXCLUDED.region,
                reference_area_km2 = EXCLUDED.reference_area_km2,
                geom = EXCLUDED.geom
            RETURNING id
            """
        )
        with self.engine.begin() as conn:
            return int(
                conn.execute(
                    stmt,
                    {"rgi_id": rgi_id, "name": name, "region": region, "epoch_year": epoch_year, "wkt": wkt},
                ).scalar_one()
            )

    def upsert_acquisition(
        self,
        scene_id: str,
        glacier_rgi_id: str | None,
        sensor: str,
        acquired_at: str,
        footprint_wgs84: Polygon,
        cloud_cover_pct: float = 0.0,
        gsd_meters: float = 10.0,
        source_path: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        stmt = text(
            """
            INSERT INTO acquisitions (
                scene_id, glacier_rgi_id, sensor, acquired_at,
                cloud_cover_pct, gsd_meters, source_path, footprint, metadata
            )
            VALUES (
                :scene_id, :glacier_rgi_id, :sensor, :acquired_at,
                :cloud_cover_pct, :gsd_meters, :source_path,
                ST_GeomFromText(:wkt, 4326),
                CAST(:metadata AS jsonb)
            )
            ON CONFLICT (scene_id) DO UPDATE SET
                glacier_rgi_id = EXCLUDED.glacier_rgi_id,
                cloud_cover_pct = EXCLUDED.cloud_cover_pct,
                source_path = EXCLUDED.source_path,
                footprint = EXCLUDED.footprint,
                metadata = EXCLUDED.metadata
            RETURNING id
            """
        )
        with self.engine.begin() as conn:
            return int(
                conn.execute(
                    stmt,
                    {
                        "scene_id": scene_id,
                        "glacier_rgi_id": glacier_rgi_id,
                        "sensor": sensor,
                        "acquired_at": acquired_at,
                        "cloud_cover_pct": cloud_cover_pct,
                        "gsd_meters": gsd_meters,
                        "source_path": source_path,
                        "wkt": footprint_wgs84.wkt,
                        "metadata": json.dumps(metadata or {}),
                    },
                ).scalar_one()
            )

    def upsert_glacier_boundary(
        self,
        acquisition_id: int,
        glacier_rgi_id: str | None,
        model_name: str,
        modality: str,
        geom_wgs84: BaseGeometry,
        area_km2: float,
        rgi_iou: float | None = None,
        rgi_dice: float | None = None,
        retreat_km2: float | None = None,
        retreat_pct: float | None = None,
    ) -> int:
        wkt = _as_multipolygon_wkt(geom_wgs84)
        stmt = text(
            """
            INSERT INTO glacier_boundaries (
                acquisition_id, glacier_rgi_id, model_name, modality,
                area_km2, rgi_iou, rgi_dice, retreat_km2, retreat_pct, geom
            )
            VALUES (
                :acquisition_id, :glacier_rgi_id, :model_name, :modality,
                :area_km2, :rgi_iou, :rgi_dice, :retreat_km2, :retreat_pct,
                ST_Multi(ST_GeomFromText(:wkt, 4326))
            )
            ON CONFLICT (acquisition_id, model_name) DO UPDATE SET
                modality = EXCLUDED.modality,
                area_km2 = EXCLUDED.area_km2,
                rgi_iou = EXCLUDED.rgi_iou,
                rgi_dice = EXCLUDED.rgi_dice,
                retreat_km2 = EXCLUDED.retreat_km2,
                retreat_pct = EXCLUDED.retreat_pct,
                geom = EXCLUDED.geom
            RETURNING id
            """
        )
        with self.engine.begin() as conn:
            return int(
                conn.execute(
                    stmt,
                    {
                        "acquisition_id": acquisition_id,
                        "glacier_rgi_id": glacier_rgi_id,
                        "model_name": model_name,
                        "modality": modality,
                        "area_km2": area_km2,
                        "rgi_iou": rgi_iou,
                        "rgi_dice": rgi_dice,
                        "retreat_km2": retreat_km2,
                        "retreat_pct": retreat_pct,
                        "wkt": wkt,
                    },
                ).scalar_one()
            )

    def replace_detected_hazards(
        self,
        acquisition_id: int,
        hazards: list[GeoHazardDetection],
        model_name: str = "rfdetr",
    ) -> int:
        with self.engine.begin() as conn:
            conn.execute(
                text("DELETE FROM detected_hazards WHERE acquisition_id = :acq_id AND model_name = :model_name"),
                {"acq_id": acquisition_id, "model_name": model_name},
            )
            if not hazards:
                return 0
            insert_sql = text(
                """
                INSERT INTO detected_hazards (
                    acquisition_id, hazard_type, confidence, area_m2,
                    h3_index, model_name, geom, centroid
                )
                VALUES (
                    :acquisition_id, :hazard_type, :confidence, :area_m2,
                    :h3_index, :model_name,
                    ST_GeomFromText(:geom_wkt, 4326),
                    ST_GeomFromText(:centroid_wkt, 4326)
                )
                """
            )
            rows = [
                {
                    "acquisition_id": acquisition_id,
                    "hazard_type": h.hazard_type,
                    "confidence": float(h.confidence),
                    "area_m2": float(h.area_m2),
                    "h3_index": h.h3_index,
                    "model_name": model_name,
                    "geom_wkt": h.geom_wgs84.wkt,
                    "centroid_wkt": h.centroid_wgs84.wkt,
                }
                for h in hazards
            ]
            conn.execute(insert_sql, rows)
            return len(rows)

    def replace_velocity_vectors(
        self,
        t1_acquisition_id: int,
        t2_acquisition_id: int,
        field: VelocityField,
        strain: StrainRateField | None = None,
        h3_resolution: int | None = None,
    ) -> int:
        if field.transform is None:
            raise ValueError("VelocityField.transform is required to geo-project vectors into PostGIS.")
        res = h3_resolution if h3_resolution is not None else self.config.database.h3_resolution

        # Collect valid grid points in raster CRS and batch-reproject to WGS84
        ys, xs = np.where(field.valid_mask & np.isfinite(field.speed_m_yr))
        if len(ys) == 0:
            return 0

        utm_pts = []
        for iy, ix in zip(ys, xs, strict=True):
            r = int(field.rows[iy])
            c = int(field.cols[ix])
            wx, wy = field.transform @ (c + 0.5, r + 0.5)
            utm_pts.append(Point(wx, wy))

        wgs_pts = gpd.GeoSeries(utm_pts, crs=field.crs).to_crs("EPSG:4326")

        payload = []
        for (iy, ix), pt in zip(zip(ys, xs, strict=True), wgs_pts, strict=True):
            eff_s = (
                float(strain.effective_strain_yr[iy, ix])
                if strain is not None and np.isfinite(strain.effective_strain_yr[iy, ix])
                else None
            )
            dil_s = (
                float(strain.dilatation_yr[iy, ix])
                if strain is not None and np.isfinite(strain.dilatation_yr[iy, ix])
                else None
            )
            max_p = (
                float(strain.max_principal_strain_yr[iy, ix])
                if strain is not None and np.isfinite(strain.max_principal_strain_yr[iy, ix])
                else None
            )
            payload.append(
                {
                    "t1_id": t1_acquisition_id,
                    "t2_id": t2_acquisition_id,
                    "vx": float(field.vx_m_yr[iy, ix]),
                    "vy": float(field.vy_m_yr[iy, ix]),
                    "speed": float(field.speed_m_yr[iy, ix]),
                    "bearing": float(field.bearing_deg[iy, ix]),
                    "snr": float(field.snr[iy, ix]),
                    "corr": float(field.correlation[iy, ix]),
                    "eff_s": eff_s,
                    "dil_s": dil_s,
                    "max_p": max_p,
                    "on_glacier": bool(field.on_glacier[iy, ix]),
                    "h3_index": _latlng_to_h3(float(pt.y), float(pt.x), resolution=res),
                    "wkt": pt.wkt,
                }
            )

        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "DELETE FROM velocity_vectors WHERE t1_acquisition_id = :t1 AND t2_acquisition_id = :t2"
                ),
                {"t1": t1_acquisition_id, "t2": t2_acquisition_id},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO velocity_vectors (
                        t1_acquisition_id, t2_acquisition_id,
                        vx_m_yr, vy_m_yr, speed_m_yr, bearing_deg,
                        snr, correlation, effective_strain_yr, dilatation_yr,
                        max_principal_strain_yr, on_glacier, h3_index, geom
                    )
                    VALUES (
                        :t1_id, :t2_id, :vx, :vy, :speed, :bearing,
                        :snr, :corr, :eff_s, :dil_s, :max_p,
                        :on_glacier, :h3_index, ST_GeomFromText(:wkt, 4326)
                    )
                    """
                ),
                payload,
            )
        return len(payload)

    def fetch_temporal_summary(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(text("SELECT * FROM v_glacier_temporal_summary"), conn)

    def fetch_geojson_layer(self, query_sql: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a PostGIS query returning GeoJSON FeatureCollection."""
        with self.engine.connect() as conn:
            row = conn.execute(text(query_sql), params or {}).scalar_one_or_none()
        if row is None:
            return {"type": "FeatureCollection", "features": []}
        return row if isinstance(row, dict) else json.loads(row)

    def fetch_risk_zones_geojson(self, acquisition_id: int) -> dict[str, Any]:
        sql = """
        SELECT jsonb_build_object(
            'type', 'FeatureCollection',
            'features', COALESCE(jsonb_agg(
                jsonb_build_object(
                    'type', 'Feature',
                    'geometry', ST_AsGeoJSON(geom)::jsonb,
                    'properties', jsonb_build_object(
                        'h3_index', h3_index,
                        'cryorisk_score', round(cryorisk_score::numeric, 2),
                        'risk_level', risk_level,
                        'meltwater_count', meltwater_count,
                        'crevasse_count', crevasse_count,
                        'mean_speed_m_yr', round(mean_speed_m_yr::numeric, 2),
                        'max_tensile_strain_yr', round(max_tensile_strain_yr::numeric, 4),
                        'hydrofracture_overlap', hydrofracture_overlap
                    )
                )
            ), '[]'::jsonb)
        )
        FROM risk_zones
        WHERE acquisition_id = :acq_id
        """
        return self.fetch_geojson_layer(sql, {"acq_id": acquisition_id})

    def fetch_hazards_geojson(self, acquisition_id: int) -> dict[str, Any]:
        sql = """
        SELECT jsonb_build_object(
            'type', 'FeatureCollection',
            'features', COALESCE(jsonb_agg(
                jsonb_build_object(
                    'type', 'Feature',
                    'geometry', ST_AsGeoJSON(geom)::jsonb,
                    'properties', jsonb_build_object(
                        'hazard_type', hazard_type,
                        'confidence', round(confidence::numeric, 3),
                        'area_m2', round(area_m2::numeric, 1),
                        'h3_index', h3_index
                    )
                )
            ), '[]'::jsonb)
        )
        FROM detected_hazards
        WHERE acquisition_id = :acq_id
        """
        return self.fetch_geojson_layer(sql, {"acq_id": acquisition_id})

    def fetch_boundaries_geojson(self, acquisition_id: int) -> dict[str, Any]:
        sql = """
        SELECT jsonb_build_object(
            'type', 'FeatureCollection',
            'features', COALESCE(jsonb_agg(
                jsonb_build_object(
                    'type', 'Feature',
                    'geometry', ST_AsGeoJSON(geom)::jsonb,
                    'properties', jsonb_build_object(
                        'model_name', model_name,
                        'area_km2', round(area_km2::numeric, 3),
                        'rgi_iou', round(COALESCE(rgi_iou, 0)::numeric, 3),
                        'retreat_pct', round(COALESCE(retreat_pct, 0)::numeric, 2)
                    )
                )
            ), '[]'::jsonb)
        )
        FROM glacier_boundaries
        WHERE acquisition_id = :acq_id
        """
        return self.fetch_geojson_layer(sql, {"acq_id": acquisition_id})

    def fetch_rgi_geojson(self) -> dict[str, Any]:
        sql = """
        SELECT jsonb_build_object(
            'type', 'FeatureCollection',
            'features', COALESCE(jsonb_agg(
                jsonb_build_object(
                    'type', 'Feature',
                    'geometry', ST_AsGeoJSON(geom)::jsonb,
                    'properties', jsonb_build_object(
                        'rgi_id', rgi_id,
                        'name', name,
                        'epoch', rgi_epoch_year,
                        'reference_area_km2', round(COALESCE(reference_area_km2, 0)::numeric, 3)
                    )
                )
            ), '[]'::jsonb)
        )
        FROM glaciers
        """
        return self.fetch_geojson_layer(sql)

    def fetch_velocity_df(self, acquisition_id: int) -> pd.DataFrame:
        sql = text(
            """
            SELECT
                ST_X(geom) AS lon,
                ST_Y(geom) AS lat,
                vx_m_yr, vy_m_yr, speed_m_yr, bearing_deg,
                snr, correlation, effective_strain_yr,
                dilatation_yr, max_principal_strain_yr, on_glacier, h3_index
            FROM velocity_vectors
            WHERE t2_acquisition_id = :acq_id OR t1_acquisition_id = :acq_id
            """
        )
        with self.engine.connect() as conn:
            return pd.read_sql(sql, conn, params={"acq_id": acquisition_id})
