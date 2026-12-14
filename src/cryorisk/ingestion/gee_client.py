"""Google Earth Engine ingestion client for Sentinel-1, Sentinel-2, Copernicus DEM & AlphaEarth."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd

from cryorisk.config import CryoRiskConfig


@dataclass(slots=True)
class SceneArtifact:
    """Metadata record for an ingested multi-sensor CryoRisk GeoTIFF scene."""

    scene_id: str
    acquired_at: str
    geotiff_path: Path
    metadata_path: Path
    rgi_baseline_path: Path | None = None
    alphaearth_path: Path | None = None
    sensor: str = "S2_S1_DEM"
    cloud_cover_pct: float = 0.0
    gsd_meters: float = 10.0


class GEEIngestionClient:
    """Ingests aligned Sentinel-2 L2A, Sentinel-1 GRD, and Copernicus DEM stacks via GEE API."""

    S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
    CLOUD_SCORE_PLUS_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
    S1_COLLECTION = "COPERNICUS/S1_GRD"
    DEM_COLLECTION = "COPERNICUS/DEM/GLO30"
    RGI_V7_COLLECTION = "projects/sat-io/open-datasets/RGI/RGI_VECTOR_MERGED_V7"
    ALPHAEARTH_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"

    def __init__(self, config: CryoRiskConfig) -> None:
        self.config = config
        self._ee: Any = None

    def initialize(self) -> Any:
        """Import and authenticate Google Earth Engine."""
        if self._ee is not None:
            return self._ee
        try:
            import ee
        except ImportError as exc:
            raise RuntimeError(
                "earthengine-api is not installed. Install via `pip install -e '.[gee]'` "
                "or run in sample mode."
            ) from exc

        project = self.config.ingestion.gee_project
        try:
            if project:
                ee.Initialize(project=project)
            else:
                ee.Initialize()
        except Exception as exc:
            raise RuntimeError(
                "Google Earth Engine is not authenticated. Run `earthengine authenticate` "
                "and set CRYORISK_GEE_PROJECT, or use `ingestion.mode: sample`."
            ) from exc
        self._ee = ee
        return ee

    def _load_aoi_geometry(self, ee: Any, project_root: Path | None = None) -> Any:
        geojson_path = self.config.resolve_path(self.config.region.geojson_path, root=project_root)
        gdf = gpd.read_file(geojson_path).to_crs("EPSG:4326")
        bounds = gdf.total_bounds  # minx, miny, maxx, maxy
        return ee.Geometry.Rectangle([float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])])

    @staticmethod
    def _mask_s2_clouds(ee: Any, image: Any) -> Any:
        scl = image.select("SCL")
        # Keep clear vegetation(4), bare soil(5), water(6), unclassified(7), snow/ice(11)
        clear = (
            scl.neq(0)
            .And(scl.neq(1))
            .And(scl.neq(3))
            .And(scl.neq(8))
            .And(scl.neq(9))
            .And(scl.neq(10))
        )
        optical = image.select(["B2", "B3", "B4", "B8", "B11", "B12"]).divide(10000.0)
        ndsi = optical.normalizedDifference(["B3", "B11"]).rename("NDSI")
        ndwi = optical.normalizedDifference(["B3", "B8"]).rename("NDWI")
        return optical.addBands([ndsi, ndwi]).updateMask(clear).toFloat()

    @staticmethod
    def _mask_s2_cloud_score_plus(ee: Any, image: Any, cs_threshold: float = 0.60) -> Any:
        """Mask clouds/shadows with Google Cloud Score+ (`cs_cdf`), preserving bright snow/ice."""
        clear = image.select("cs_cdf").gte(cs_threshold)
        optical = image.select(["B2", "B3", "B4", "B8", "B11", "B12"]).divide(10000.0)
        ndsi = optical.normalizedDifference(["B3", "B11"]).rename("NDSI")
        ndwi = optical.normalizedDifference(["B3", "B8"]).rename("NDWI")
        return optical.addBands([ndsi, ndwi]).updateMask(clear).toFloat()

    @staticmethod
    def _select_dominant_s1_orbit(ee: Any, s1_col: Any) -> Any:
        """Keep only the dominant Sentinel-1 orbit pass (ASCENDING/DESCENDING) for consistent geometry."""
        asc = s1_col.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        desc = s1_col.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        return ee.ImageCollection(ee.Algorithms.If(asc.size().gte(desc.size()), asc, desc))

    def build_multimodal_composite(
        self,
        start_date: str,
        end_date: str,
        project_root: Path | None = None,
        use_cloud_score_plus: bool = True,
    ) -> Any:
        """Build a 12-band Cloud Score+ masked S2 + dominant-orbit S1 + Copernicus DEM ee.Image."""
        ee = self.initialize()
        aoi = self._load_aoi_geometry(ee, project_root=project_root)

        s2_raw = (
            ee.ImageCollection(self.S2_COLLECTION)
            .filterBounds(aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", self.config.ingestion.max_cloud_cover))
        )
        if use_cloud_score_plus:
            cs_plus = ee.ImageCollection(self.CLOUD_SCORE_PLUS_COLLECTION)
            s2 = (
                s2_raw.linkCollection(cs_plus, ["cs_cdf"])
                .map(lambda img: self._mask_s2_cloud_score_plus(ee, img))
                .median()
                .clip(aoi)
            )
        else:
            s2 = s2_raw.map(lambda img: self._mask_s2_clouds(ee, img)).median().clip(aoi)

        s1_raw = (
            ee.ImageCollection(self.S1_COLLECTION)
            .filterBounds(aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        )
        s1 = (
            self._select_dominant_s1_orbit(ee, s1_raw)
            .select(["VV", "VH"])
            .map(lambda img: img.focal_median(30, "circle", "meters"))
            .median()
            .rename(["S1_VV", "S1_VH"])
            .clip(aoi)
            .toFloat()
        )

        dem_elev = (
            ee.ImageCollection(self.DEM_COLLECTION)
            .filterBounds(aoi)
            .select("DEM")
            .mosaic()
            .rename("DEM_elev")
            .clip(aoi)
            .toFloat()
        )
        dem_slope = ee.Terrain.slope(dem_elev).rename("DEM_slope").toFloat()

        return ee.Image.cat([s2, s1, dem_elev, dem_slope]).toFloat()

    def fetch_rgi_v7_geojson(self, output_path: Path, project_root: Path | None = None) -> Path:
        """Download RGI 7.0 glacier outlines intersecting the AOI directly from GEE."""
        ee = self.initialize()
        aoi = self._load_aoi_geometry(ee, project_root=project_root)
        rgi = ee.FeatureCollection(self.RGI_V7_COLLECTION).filterBounds(aoi)
        fc_dict = rgi.getInfo()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(fc_dict, indent=2), encoding="utf-8")
        return output_path

    def export_alphaearth_embeddings(
        self,
        year: int,
        output_path: Path,
        project_root: Path | None = None,
    ) -> Path:
        """Download 64-band Google DeepMind AlphaEarth Satellite Embeddings for a given year."""
        ee = self.initialize()
        aoi = self._load_aoi_geometry(ee, project_root=project_root)
        emb = (
            ee.ImageCollection(self.ALPHAEARTH_COLLECTION)
            .filterBounds(aoi)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .mosaic()
            .clip(aoi)
            .toFloat()
        )
        return self._download_ee_image(ee, emb, aoi, output_path)

    def _download_ee_image(self, ee: Any, image: Any, aoi: Any, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        url = image.getDownloadURL(
            {
                "region": aoi,
                "scale": self.config.region.gsd_meters,
                "crs": self.config.region.target_crs,
                "format": "GEO_TIFF",
            }
        )
        tmp_path = output_path.with_suffix(".download")
        urllib.request.urlretrieve(url, tmp_path)
        if zipfile.is_zipfile(tmp_path):
            with zipfile.ZipFile(tmp_path, "r") as zf:
                tifs = [n for n in zf.namelist() if n.endswith(".tif")]
                if not tifs:
                    raise RuntimeError("GEE download archive did not contain a GeoTIFF.")
                with zf.open(tifs[0]) as src, output_path.open("wb") as dst:
                    dst.write(src.read())
            tmp_path.unlink(missing_ok=True)
        else:
            tmp_path.replace(output_path)
        return output_path

    def ingest_time_series(
        self,
        output_dir: Path,
        windows: list[tuple[str, str, str]],
        project_root: Path | None = None,
    ) -> list[SceneArtifact]:
        """Download co-registered S2+S1+DEM GeoTIFF composites for each (scene_id, start, end)."""
        ee = self.initialize()
        aoi = self._load_aoi_geometry(ee, project_root=project_root)
        output_dir.mkdir(parents=True, exist_ok=True)

        rgi_path = output_dir / "rgi_v7_baseline.geojson"
        try:
            self.fetch_rgi_v7_geojson(rgi_path, project_root=project_root)
        except Exception:
            rgi_path = None

        artifacts: list[SceneArtifact] = []
        for scene_id, start_date, end_date in windows:
            img = self.build_multimodal_composite(start_date, end_date, project_root=project_root)
            tif_path = output_dir / f"{scene_id}.tif"
            self._download_ee_image(ee, img, aoi, tif_path)

            alpha_path: Path | None = None
            if self.config.ingestion.include_alphaearth:
                year = int(start_date[:4])
                alpha_path = output_dir / f"{scene_id}_alphaearth_{year}.tif"
                self.export_alphaearth_embeddings(year, alpha_path, project_root=project_root)

            meta = {
                "scene_id": scene_id,
                "acquired_at": f"{end_date}T05:00:00Z",
                "window_start": start_date,
                "window_end": end_date,
                "sensor": "S2_S1_DEM",
                "gsd_meters": self.config.region.gsd_meters,
                "target_crs": self.config.region.target_crs,
                "source": "google_earth_engine",
            }
            meta_path = output_dir / f"{scene_id}.meta.json"
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            artifacts.append(
                SceneArtifact(
                    scene_id=scene_id,
                    acquired_at=meta["acquired_at"],
                    geotiff_path=tif_path,
                    metadata_path=meta_path,
                    rgi_baseline_path=rgi_path,
                    alphaearth_path=alpha_path,
                    gsd_meters=self.config.region.gsd_meters,
                )
            )
        return artifacts
