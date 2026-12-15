"""End-to-end integration tests against live PostGIS and the full CryoRisk pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from cryorisk.config import load_config
from cryorisk.db.repository import CryoRiskRepository
from cryorisk.pipeline import run_full_pipeline


def _postgis_available() -> bool:
    try:
        cfg = load_config("configs/default.yaml")
        repo = CryoRiskRepository(cfg)
        repo.healthcheck()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _postgis_available(), reason="PostGIS container is not reachable on configured port.")
def test_end_to_end_pipeline_with_live_postgis(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    cfg.data_dir = str(tmp_path / "data")
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.ingestion.mode = "sample"
    cfg.ingestion.tile_size = 128
    cfg.ingestion.tile_overlap = 16
    cfg.segmentation.encoder_name = "resnet18"

    summary = run_full_pipeline(
        cfg,
        project_root=tmp_path,
        skip_db=False,
        run_ablation=True,
        epochs=8,
    )

    assert summary["scenes_processed"] == 3
    assert summary["velocity_validation"]["synthetic_benchmark"]["overall_passed"] is True
    assert summary["velocity_validation"]["pairs"][0]["bedrock_passed"] is True

    # Verify PostGIS populated all analytical layers
    pg = summary["postgis"]
    assert pg["enabled"] is True
    assert "3.4" in pg["postgis_version"]
    assert pg["acquisitions_stored"] == 3
    assert pg["velocity_vectors_stored"] > 50
    assert pg["latest_h3_risk_zones"] > 0
    assert pg["max_cryorisk_score"] > 0.0
    assert pg["retreat_trend"]["epochs"] == 3

    # Verify all generated figures exist
    for fig_path in summary["figures"].values():
        assert fig_path is not None and Path(fig_path).exists()

    # Verify live GeoJSON endpoints used by the Streamlit dashboard
    repo = CryoRiskRepository(cfg)
    df = repo.fetch_temporal_summary()
    assert len(df) >= 3
    latest_acq = int(df["acquisition_id"].iloc[-1])
    assert len(repo.fetch_risk_zones_geojson(latest_acq)["features"]) > 0
    assert len(repo.fetch_hazards_geojson(latest_acq)["features"]) > 0
    assert len(repo.fetch_boundaries_geojson(latest_acq)["features"]) > 0
