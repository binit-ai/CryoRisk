<div align="center">

# CryoRisk

**Validated geospatial AI pipeline for Himalayan glacier boundary segmentation, hazard detection (crevasses & meltwater pools), sub-pixel surface velocity and strain tracking, and PostGIS spatial risk analytics.**

[![CI](https://github.com/binit-ai/CryoRisk/actions/workflows/ci.yml/badge.svg)](https://github.com/binit-ai/CryoRisk/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLabV3%2B%20%7C%20RF--DETR-ee4c2c)
![PostGIS](https://img.shields.io/badge/PostGIS-3.4-336791)

<img src="docs/img/glacier_boundary_and_hazards.png" alt="CryoRisk DeepLabV3+ Glacier Boundary vs RGI 7.0 and RF-DETR Hazard Detections" width="88%">

<sub><b>Left:</b> Multi-channel DeepLabV3+ glacier boundary (cyan) vs. RGI v7.0 (~2000) reference outline (yellow). <b>Right:</b> RF-DETR meltwater pools (slope-filtered to reject dark mountain shadows) and crevasse detections.</sub>

</div>

---

## Repository Structure

```text
.
├── configs/
│   ├── default.yaml                  # Master pipeline, model, velocity, DB, and risk-weight settings
│   ├── glaciers.yaml                 # 9 verified Everest/Khumbu RGI v7.0 glaciers (split by glacier)
│   └── regions/khumbu_imja.geojson   # Study area bounding geometry (WGS84)
├── docker/
│   └── docker-compose.yml            # Multi-arch (arm64/amd64) PostgreSQL 16 + PostGIS 3.4 container
├── docs/img/                         # Verified pipeline output figures
├── src/cryorisk/
│   ├── config.py                     # Pydantic v2 settings models with env-var secret overrides
│   ├── ingestion/
│   │   ├── gee_client.py             # Sentinel-2 (Cloud Score+), Sentinel-1 (dominant orbit), DEM, RGI, AlphaEarth
│   │   ├── datasets.py               # Hugging Face (CryoSentinel-GLOF v3, DL4GAM) & NASA ITS_LIVE v2.0 STAC loaders
│   │   ├── preprocessing.py          # 12-band normalization, NDSI/NDWI, Lee SAR speckle filter, DEM slope
│   │   ├── tiling.py                 # Geo-referenced overlapping chip slicer & Hann-weighted stitcher
│   │   └── sample_generator.py       # Physically coherent Khumbu/Imja offline multi-epoch GeoTIFF generator
│   ├── labeling/
│   │   ├── nerd_fractures.py         # Normalised Radon Transform (NeRD) crevasse & slope-filtered meltwater prompter
│   │   ├── sam2_annotator.py         # SAM 2 prompted mask/box refiner with deterministic offline fallback
│   │   └── dataset_builder.py        # Leakage-free train/val/test exporter (DeepLabV3+ masks & RF-DETR COCO JSON)
│   ├── segmentation/
│   │   ├── model.py                  # Multi-channel DeepLabV3+ (8/10/12 ch) & combined Dice+BCE loss
│   │   ├── train.py                  # PyTorch training loop, AMP support & automated modality ablation runner
│   │   ├── infer.py                  # Sliding-window tiled inference & vector polygonization (UTM/WGS84)
│   │   ├── rgi_benchmark.py          # RGI v7.0 vector IoU, Dice, Hausdorff distance & area retreat calculation
│   │   └── alphaearth_baseline.py    # Linear/MLP probe over GEE AlphaEarth 64-D embeddings for comparison
│   ├── detection/
│   │   ├── rf_detr.py                # Official RF-DETR wrapper + built-in PyTorch CryoDETR (Hungarian + GIoU loss)
│   │   ├── postprocess.py            # Cross-tile Weighted Boxes Fusion (WBF), pixel-to-CRS projection & H3 indexing
│   │   └── evaluate.py               # COCO mAP@50, mAP@50:95, and per-class precision/recall evaluator
│   ├── velocity/
│   │   ├── correlator.py             # Wallis-normalized coarse NCC + Upsampled-DFT sub-pixel feature tracker
│   │   ├── strain_rate.py            # 2D velocity gradient tensor (dilatation, effective & max tensile strain)
│   │   ├── filtering.py              # SNR, correlation peak, speed cap & local MAD outlier rejection
│   │   └── validation.py             # 3-layer validation: synthetic shifts, bedrock 0-check & ITS_LIVE cross-check
│   ├── db/
│   │   ├── schema.sql                # Spatially indexed (GIST) PostGIS tables & temporal summary view
│   │   ├── repository.py             # Idempotent SQLAlchemy/psycopg PostGIS ingestion & GeoJSON query layer
│   │   └── analytics.py              # H3 hex-grid CryoRisk scoring (ST_DWithin) & retreat trends (ST_Difference)
│   ├── visualization/maps.py         # Publication-grade boundary, hazard, velocity/strain & ablation figures
│   ├── app/dashboard.py              # Interactive Streamlit + Folium + Plotly explorer reading live from PostGIS
│   ├── pipeline.py                   # End-to-end stage orchestrator & JSON report writer
│   └── cli.py                        # Unified Typer CLI (`cryorisk`)
├── tests/                            # 15 automated pytest unit & live PostGIS integration tests
├── .github/workflows/ci.yml          # Ruff lint + pytest GitHub Actions CI
└── pyproject.toml                    # Package metadata, optional extras & lint/test configuration
```

---

## Architecture Pipeline

1. **Multimodal Ingestion & Alignment:** Pulls co-registered 12-band stacks on a fixed 10 m UTM grid (`EPSG:32645`): Sentinel-2 SR (`B2–B4, B8, B11, B12`, `NDSI`, `NDWI`) masked via Google **Cloud Score+** (`cs_cdf >= 0.60`), Sentinel-1 GRD (`VV, VH`) filtered to the dominant orbit pass with Lee speckle filtering, and **Copernicus DEM GLO-30** (`elevation`, `slope`). Supports live GEE export, Hugging Face streaming (**CryoSentinel-GLOF v3**, **DL4GAM**), **NASA ITS_LIVE v2.0** STAC queries, and an offline physical Khumbu sample mode.
2. **Physics-Guided Auto-Labeling:** Eliminates manual labeling bottlenecks by combining `NDWI >= 0.25` with `DEM slope <= 6°` (rejecting steep dark mountain shadows) for meltwater pools, **NeRD** (Normalised Radon Transform) for oriented linear crevasses, and **SAM 2** (`samgeo`) refinement to export DeepLabV3+ masks and RF-DETR COCO datasets.
3. **Glacier Boundary Segmentation & RGI Benchmarking:** Fine-tunes a multi-channel **DeepLabV3+** (`Dice + BCE` loss) across `s2_only`, `s2_s1`, and `s2_s1_dem` stacks, stitches overlapping predictions with a 2D Hann window, polygonizes to UTM/WGS84, and benchmarks against **RGI v7.0** (IoU, Dice, Hausdorff distance, and area retreat since ~2000) alongside an **AlphaEarth** embedding probe.
4. **Transformer Hazard Detection:** Runs **RF-DETR** (official `rfdetr` or built-in PyTorch `CryoDETR` trained with Hungarian bipartite matching + GIoU/L1 loss) to detect `glacial_crevasse` and `meltwater_pool` features, merges tile-edge duplicates via Weighted Boxes Fusion, and projects boxes into georeferenced polygons with H3 cell indices.
5. **Sub-Pixel Surface Velocity & 2D Strain-Rate Physics:** Applies Wallis local contrast normalization (suppressing glacier-margin surface locking) followed by coarse NCC and **Upsampled-DFT phase cross-correlation** to resolve sub-pixel motion, then differentiates the 2D velocity field to extract max principal tensile strain rate (crevasse-opening stress). Validated against synthetic displacement benchmarks, off-glacier bedrock (`0 m/yr` check), and reference/ITS_LIVE velocity fields.
6. **PostGIS Spatial Analytics & Explorer:** Stores boundaries, hazards, and velocity/strain vectors in spatially indexed (`GIST`) PostGIS tables. Runs `ST_Difference` for annual retreat rates and `ST_DWithin` (200 m) to detect meltwater-crevasse hydrofracture overlap on an **H3 hexagonal grid** (`0–100` CryoRisk score), served live in a **Streamlit + Folium** time-series dashboard.

<p align="center">
  <img src="docs/img/velocity_and_strain.png" alt="Sub-Pixel Ice Velocity and 2D Tensile Strain Rate" width="48%">
  <img src="docs/img/trends_and_ablation.png" alt="Glacier Retreat Trends and Sensor Modality Ablation" width="48%">
</p>

---

## Study Area & Input Stack

Nine Everest/Khumbu glaciers in [`configs/glaciers.yaml`](configs/glaciers.yaml) are **split strictly by glacier** so validation and test metrics measure generalization to unseen glaciers:

| Split | Glaciers (Verified RGI v7.0) | Count |
| :--- | :--- | :---: |
| **Train** | Ngozumpa · Lhotse · Nuptse · Changri Shar-Nup · Bhote Kosi · Melung | 6 |
| **Val** | Imja–Lhotse Shar (`RGI2000-v7.0-G-15-06763`) | 1 |
| **Test** | Khumbu (`RGI2000-v7.0-G-15-08331`) · Hungu–Merala (`RGI2000-v7.0-G-15-06769`) | 2 |

| Channels | Source | Processing |
| :--- | :--- | :--- |
| `B2, B3, B4, B8, B11, B12` | Sentinel-2 SR (`COPERNICUS/S2_SR_HARMONIZED`) | Cloud Score+ (`cs_cdf >= 0.60`), median composite |
| `NDSI, NDWI` | Derived from Sentinel-2 | `(B3 - B11)/(B3 + B11)` and `(B3 - B8)/(B3 + B8)` |
| `S1_VV, S1_VH` | Sentinel-1 GRD (`COPERNICUS/S1_GRD`) | Dominant orbit pass, Lee/median speckle filter (dB) |
| `DEM_elev, DEM_slope` | Copernicus DEM (`COPERNICUS/DEM/GLO30`) | Elevation (m) & terrain slope (deg) at 10 m |

---

## Verified Benchmarks

Recorded locally on CPU (`15/15` `pytest` tests passing, `ruff` clean):

- **Sensor Modality Ablation (Val IoU):** `NDSI Threshold` (`0.545`) → `DeepLabV3+ S2` (`0.666`) → `DeepLabV3+ S2+S1` (`0.815`)
- **Sub-Pixel Velocity Synthetic Suite (`fft_upsampled`):**
  - Uniform sub-pixel Fourier shift: **`0.0158 px` RMSE** (`+0.005 / +0.015 px` bias)
  - Curved parabolic glacier channel flow: **`0.0630 px` RMSE**
  - Noisy SAR-speckle shift: **`0.1890 px` RMSE**
- **Scene Velocity & Bedrock Checks:** Off-glacier bedrock median **`1.25 m/yr`** (PASS); reference velocity correlation **$R^2$ = `0.928`** (`5.28 m/yr` RMSE)
- **PostGIS Spatial Analytics:** `3` epochs ingested, `2,126` velocity/strain vectors stored, `10` H3 hex risk zones scored (peak **`94.98 / 100`** with `ST_DWithin` meltwater-crevasse overlap flagged)

---

## Quickstart

```bash
cp .env.example .env
docker compose -f docker/docker-compose.yml up -d --wait

python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

cryorisk validate-velocity          # Synthetic sub-pixel displacement benchmarks
cryorisk run-pipeline --epochs 12   # End-to-end pipeline + PostGIS + figures
cryorisk dashboard                  # Launch Streamlit + Folium map on :8501
```

### Live Google Earth Engine & Open Datasets

```bash
pip install -e ".[gee,datasets,detection]"
earthengine authenticate
export CRYORISK_GEE_PROJECT="your-gcp-project-id"
cryorisk ingest --mode gee
```

### Testing & Linting

```bash
ruff check src tests
pytest -v
```

---

## License

MIT
