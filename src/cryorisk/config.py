"""Configuration management for CryoRisk using Pydantic and YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class GlacierSpec(BaseModel):
    name: str
    rgi_name: str
    rgi_id: str
    split: Literal["train", "val", "test"]


class RegionConfig(BaseModel):
    name: str = "Khumbu_Imja_Glacier"
    rgi_region: str = "15_south_asia_east"
    rgi_ids: list[str] = Field(
        default_factory=lambda: ["RGI2000-v7.0-G-15-08331", "RGI2000-v7.0-G-15-06763"]
    )
    glaciers_config: str = "configs/glaciers.yaml"
    geojson_path: str = "configs/regions/khumbu_imja.geojson"
    target_crs: str = "EPSG:32645"
    gsd_meters: float = 10.0


class IngestionConfig(BaseModel):
    mode: Literal["auto", "gee", "stac", "sample"] = "auto"
    gee_project: str | None = None
    start_date: str = "2024-09-01"
    end_date: str = "2026-10-31"
    max_cloud_cover: float = 20.0
    s2_bands: list[str] = Field(default_factory=lambda: ["B2", "B3", "B4", "B8", "B11", "B12"])
    s1_polarizations: list[str] = Field(default_factory=lambda: ["VV", "VH"])
    include_dem: bool = True
    include_alphaearth: bool = False
    tile_size: int = 256
    tile_overlap: int = 32


class LabelingConfig(BaseModel):
    ndsi_glacier_threshold: float = 0.40
    ndwi_meltwater_threshold: float = 0.25
    max_meltwater_slope_deg: float = 6.0
    nerd_window_size: int = 24
    nerd_damage_threshold: float = 0.35
    min_hazard_area_m2: float = 400.0
    sam2_model_id: str = "facebook/sam2-hiera-tiny"
    val_split_ratio: float = 0.20
    test_split_ratio: float = 0.15


class SegmentationConfig(BaseModel):
    architecture: str = "DeepLabV3Plus"
    encoder_name: str = "resnet34"
    encoder_weights: str | None = None
    modality: Literal["s2_only", "s2_s1", "s2_s1_dem"] = "s2_s1_dem"
    batch_size: int = 4
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dice_weight: float = 0.5
    bce_weight: float = 0.5
    threshold: float = 0.5
    checkpoint_path: str = "outputs/models/deeplabv3plus_best.pt"


class DetectionConfig(BaseModel):
    model_variant: str = "rfdetr_base"
    classes: list[str] = Field(default_factory=lambda: ["glacial_crevasse", "meltwater_pool"])
    confidence_threshold: float = 0.35
    nms_iou_threshold: float = 0.45
    batch_size: int = 4
    epochs: int = 5
    learning_rate: float = 2e-4
    checkpoint_path: str = "outputs/models/rfdetr_best.pt"


class VelocityConfig(BaseModel):
    chip_size: int = 32
    search_radius: int = 10
    step_size: int = 8
    method: Literal["ncc_parabolic", "fft_upsampled"] = "fft_upsampled"
    upsample_factor: int = 16
    min_snr: float = 1.8
    min_correlation: float = 0.35
    max_speed_m_yr: float = 500.0
    median_filter_size: int = 3
    strain_smoothing_sigma: float = 1.0


class DatabaseConfig(BaseModel):
    host: str = "localhost"
    port: int = 5439
    dbname: str = "cryorisk"
    user: str = "cryorisk"
    password: str = ""
    h3_resolution: int = 8

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.dbname}"
        )


class RiskWeightsConfig(BaseModel):
    meltwater_proximity: float = 0.35
    crevasse_density: float = 0.30
    tensile_strain: float = 0.25
    velocity_anomaly: float = 0.10


class CryoRiskConfig(BaseModel):
    project_name: str = "CryoRisk"
    data_dir: str = "data"
    outputs_dir: str = "outputs"
    region: RegionConfig = Field(default_factory=RegionConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    velocity: VelocityConfig = Field(default_factory=VelocityConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    risk_weights: RiskWeightsConfig = Field(default_factory=RiskWeightsConfig)

    def resolve_path(self, rel_or_abs: str, root: Path | None = None) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        base = root if root is not None else Path.cwd()
        return base / p


def load_config(config_path: str | Path | None = None) -> CryoRiskConfig:
    """Load YAML configuration with environment-variable overrides."""
    raw: dict = {}
    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
    else:
        default_path = Path("configs/default.yaml")
        if default_path.exists():
            with default_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}

    cfg = CryoRiskConfig.model_validate(raw)

    # Apply environment variable overrides for DB and GEE credentials
    if env_host := os.getenv("CRYORISK_DB_HOST"):
        cfg.database.host = env_host
    if env_port := os.getenv("CRYORISK_DB_PORT"):
        cfg.database.port = int(env_port)
    if env_name := os.getenv("CRYORISK_DB_NAME"):
        cfg.database.dbname = env_name
    if env_user := os.getenv("CRYORISK_DB_USER"):
        cfg.database.user = env_user
    if env_pass := os.getenv("CRYORISK_DB_PASSWORD"):
        cfg.database.password = env_pass
    if env_gee := os.getenv("CRYORISK_GEE_PROJECT"):
        cfg.ingestion.gee_project = env_gee

    return cfg


def load_glaciers_config(path: str | Path = "configs/glaciers.yaml") -> list[GlacierSpec]:
    """Load verified RGI v7.0 glacier specs with glacier-level train/val/test splits."""
    p = Path(path)
    if not p.exists():
        return []
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return [GlacierSpec.model_validate(item) for item in raw.get("glaciers", [])]
