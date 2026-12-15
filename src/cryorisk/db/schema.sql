-- CryoRisk PostgreSQL + PostGIS Spatial Schema
-- Stores multi-temporal glacier boundaries, RGI 7.0 baselines, RF-DETR hazard
-- detections, sub-pixel surface velocity vectors, 2D strain-rate fields,
-- and physics-coupled H3 hex-grid CryoRisk assessments.

CREATE EXTENSION IF NOT EXISTS postgis;

-- 1. Reference glaciers (Randolph Glacier Inventory v7.0 baseline)
CREATE TABLE IF NOT EXISTS glaciers (
    id SERIAL PRIMARY KEY,
    rgi_id VARCHAR(64) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    region VARCHAR(128) NOT NULL,
    rgi_epoch_year INTEGER NOT NULL DEFAULT 2000,
    reference_area_km2 DOUBLE PRECISION,
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_glaciers_geom ON glaciers USING GIST (geom);

-- 2. Satellite scene acquisitions (Sentinel-1/-2 + DEM stacks)
CREATE TABLE IF NOT EXISTS acquisitions (
    id SERIAL PRIMARY KEY,
    scene_id VARCHAR(128) UNIQUE NOT NULL,
    glacier_rgi_id VARCHAR(64) REFERENCES glaciers(rgi_id) ON DELETE SET NULL,
    sensor VARCHAR(64) NOT NULL,               -- e.g. 'S2_S1_DEM'
    acquired_at TIMESTAMPTZ NOT NULL,
    cloud_cover_pct DOUBLE PRECISION,
    gsd_meters DOUBLE PRECISION NOT NULL DEFAULT 10.0,
    source_path TEXT,
    footprint GEOMETRY(Polygon, 4326) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_acquisitions_geom ON acquisitions USING GIST (footprint);
CREATE INDEX IF NOT EXISTS idx_acquisitions_time ON acquisitions (acquired_at);

-- 3. Predicted glacier boundaries (DeepLabV3+ & baseline models)
CREATE TABLE IF NOT EXISTS glacier_boundaries (
    id SERIAL PRIMARY KEY,
    acquisition_id INTEGER NOT NULL REFERENCES acquisitions(id) ON DELETE CASCADE,
    glacier_rgi_id VARCHAR(64) REFERENCES glaciers(rgi_id) ON DELETE SET NULL,
    model_name VARCHAR(128) NOT NULL,          -- e.g. 'deeplabv3plus_s2_s1_dem'
    modality VARCHAR(64) NOT NULL DEFAULT 's2_s1_dem',
    area_km2 DOUBLE PRECISION NOT NULL,
    rgi_iou DOUBLE PRECISION,
    rgi_dice DOUBLE PRECISION,
    retreat_km2 DOUBLE PRECISION,              -- positive = ice lost vs RGI baseline
    retreat_pct DOUBLE PRECISION,
    geom GEOMETRY(MultiPolygon, 4326) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (acquisition_id, model_name)
);
CREATE INDEX IF NOT EXISTS idx_boundaries_geom ON glacier_boundaries USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_boundaries_acq ON glacier_boundaries (acquisition_id);

-- 4. Transformer-detected glacial hazards (RF-DETR crevasses & meltwater pools)
CREATE TABLE IF NOT EXISTS detected_hazards (
    id SERIAL PRIMARY KEY,
    acquisition_id INTEGER NOT NULL REFERENCES acquisitions(id) ON DELETE CASCADE,
    hazard_type VARCHAR(64) NOT NULL CHECK (hazard_type IN ('glacial_crevasse', 'meltwater_pool')),
    confidence DOUBLE PRECISION NOT NULL,
    area_m2 DOUBLE PRECISION NOT NULL,
    h3_index VARCHAR(32),
    model_name VARCHAR(128) NOT NULL DEFAULT 'rfdetr',
    geom GEOMETRY(Polygon, 4326) NOT NULL,
    centroid GEOMETRY(Point, 4326) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_hazards_geom ON detected_hazards USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_hazards_centroid ON detected_hazards USING GIST (centroid);
CREATE INDEX IF NOT EXISTS idx_hazards_type_acq ON detected_hazards (acquisition_id, hazard_type);
CREATE INDEX IF NOT EXISTS idx_hazards_h3 ON detected_hazards (h3_index);

-- 5. Sub-pixel cross-correlation surface velocity vectors & 2D strain rate
CREATE TABLE IF NOT EXISTS velocity_vectors (
    id SERIAL PRIMARY KEY,
    t1_acquisition_id INTEGER NOT NULL REFERENCES acquisitions(id) ON DELETE CASCADE,
    t2_acquisition_id INTEGER NOT NULL REFERENCES acquisitions(id) ON DELETE CASCADE,
    vx_m_yr DOUBLE PRECISION NOT NULL,
    vy_m_yr DOUBLE PRECISION NOT NULL,
    speed_m_yr DOUBLE PRECISION NOT NULL,
    bearing_deg DOUBLE PRECISION NOT NULL,
    snr DOUBLE PRECISION NOT NULL,
    correlation DOUBLE PRECISION NOT NULL,
    effective_strain_yr DOUBLE PRECISION,      -- 2D effective strain rate (1/yr)
    dilatation_yr DOUBLE PRECISION,            -- exx + eyy (>0 extensional / opening)
    max_principal_strain_yr DOUBLE PRECISION,  -- tensile strain driving crevasse opening
    on_glacier BOOLEAN NOT NULL DEFAULT TRUE,
    h3_index VARCHAR(32),
    geom GEOMETRY(Point, 4326) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_velocity_geom ON velocity_vectors USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_velocity_pair ON velocity_vectors (t1_acquisition_id, t2_acquisition_id);
CREATE INDEX IF NOT EXISTS idx_velocity_h3 ON velocity_vectors (h3_index);

-- 6. Physics-coupled CryoRisk assessments aggregated on an H3 hexagonal grid
CREATE TABLE IF NOT EXISTS risk_zones (
    id SERIAL PRIMARY KEY,
    acquisition_id INTEGER NOT NULL REFERENCES acquisitions(id) ON DELETE CASCADE,
    h3_index VARCHAR(32) NOT NULL,
    h3_resolution INTEGER NOT NULL DEFAULT 8,
    meltwater_count INTEGER NOT NULL DEFAULT 0,
    meltwater_area_m2 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    crevasse_count INTEGER NOT NULL DEFAULT 0,
    crevasse_area_m2 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mean_speed_m_yr DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    max_tensile_strain_yr DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    hydrofracture_overlap BOOLEAN NOT NULL DEFAULT FALSE,
    cryorisk_score DOUBLE PRECISION NOT NULL,  -- 0.0 to 100.0 composite risk index
    risk_level VARCHAR(16) NOT NULL CHECK (risk_level IN ('LOW', 'MODERATE', 'HIGH', 'CRITICAL')),
    geom GEOMETRY(Polygon, 4326) NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (acquisition_id, h3_index)
);
CREATE INDEX IF NOT EXISTS idx_risk_zones_geom ON risk_zones USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_risk_zones_score ON risk_zones (cryorisk_score DESC);

-- Helpful analytical view summarizing glacier retreat & hazard evolution over time
CREATE OR REPLACE VIEW v_glacier_temporal_summary AS
SELECT
    a.id AS acquisition_id,
    a.scene_id,
    a.acquired_at,
    gb.glacier_rgi_id,
    gb.model_name,
    gb.area_km2,
    gb.rgi_iou,
    gb.retreat_km2,
    gb.retreat_pct,
    COALESCE(h.meltwater_count, 0) AS meltwater_count,
    COALESCE(h.meltwater_area_m2, 0.0) AS meltwater_area_m2,
    COALESCE(h.crevasse_count, 0) AS crevasse_count,
    COALESCE(h.crevasse_area_m2, 0.0) AS crevasse_area_m2,
    COALESCE(r.max_cryorisk_score, 0.0) AS max_cryorisk_score,
    COALESCE(r.high_risk_cells, 0) AS high_risk_cells
FROM acquisitions a
LEFT JOIN glacier_boundaries gb ON gb.acquisition_id = a.id
LEFT JOIN (
    SELECT
        acquisition_id,
        COUNT(*) FILTER (WHERE hazard_type = 'meltwater_pool') AS meltwater_count,
        COALESCE(SUM(area_m2) FILTER (WHERE hazard_type = 'meltwater_pool'), 0.0) AS meltwater_area_m2,
        COUNT(*) FILTER (WHERE hazard_type = 'glacial_crevasse') AS crevasse_count,
        COALESCE(SUM(area_m2) FILTER (WHERE hazard_type = 'glacial_crevasse'), 0.0) AS crevasse_area_m2
    FROM detected_hazards
    GROUP BY acquisition_id
) h ON h.acquisition_id = a.id
LEFT JOIN (
    SELECT
        acquisition_id,
        MAX(cryorisk_score) AS max_cryorisk_score,
        COUNT(*) FILTER (WHERE risk_level IN ('HIGH', 'CRITICAL')) AS high_risk_cells
    FROM risk_zones
    GROUP BY acquisition_id
) r ON r.acquisition_id = a.id
ORDER BY a.acquired_at;
