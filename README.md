<div align="center">

# CryoRisk

**Validated geospatial AI pipeline for Himalayan glacier boundary segmentation, hazard detection (crevasses & meltwater pools), sub-pixel surface velocity and strain tracking, and PostGIS spatial risk analytics.**

[![CI](https://github.com/binit-ai/CryoRisk/actions/workflows/ci.yml/badge.svg)](https://github.com/binit-ai/CryoRisk/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLabV3%2B%20%7C%20RF--DETR%20%7C%20SAM2-ee4c2c)
![PostGIS](https://img.shields.io/badge/PostGIS-3.4-336791)

<img src="docs/img/glacier_boundary_and_hazards.png" alt="Real Khumbu Glacier 2024-12-07 DeepLabV3+ Boundary vs RGI v7.0 and RF-DETR Hazards" width="90%">

<sub><b>Real Khumbu Glacier, Everest Region, Nepal (Sentinel-2 L2A <code>2024-12-07</code> + Descending Sentinel-1 RTC + Copernicus DEM).</b> <b>Left:</b> ImageNet-pretrained DeepLabV3+ (cyan) vs. official RGI v7.0 outlines (yellow dashed). <b>Right:</b> RF-DETR meltwater pools (blue) and crevasse zones (red).</sub>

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
├── docs/img/                         # Real Khumbu Glacier pipeline output figures
├── src/cryorisk/
│   ├── config.py                     # Pydantic v2 settings models with env-var secret overrides
│   ├── ingestion/
│   │   ├── gee_client.py             # Sentinel-2 (Cloud Score+), Sentinel-1 (dominant orbit), DEM, RGI, AlphaEarth
│   │   ├── stac_client.py            # Planetary Computer STAC (S2 L2A, S1 RTC, DEM), UNESCO RGI v7.0 & NASA ITS_LIVE v2.0
│   │   ├── datasets.py               # Hugging Face (CryoSentinel-GLOF v3, DL4GAM) & STAC dataset loaders
│   │   ├── preprocessing.py          # 12-band normalization, NDSI/NDWI, Lee SAR speckle filter, DEM slope
│   │   ├── tiling.py                 # Geo-referenced overlapping chip slicer & Hann-weighted stitcher
│   │   └── sample_generator.py       # Offline physical Khumbu/Imja multi-epoch generator for CI & unit tests
│   ├── labeling/
│   │   ├── nerd_fractures.py         # Normalised Radon Transform (NeRD) crevasse & slope-filtered meltwater prompter
│   │   ├── sam2_annotator.py         # Meta SAM 2 (`facebook/sam2.1-hiera-tiny`) refiner with physics fallback
│   │   └── dataset_builder.py        # Leakage-free spatial/temporal splitter (DeepLabV3+ masks & RF-DETR COCO JSON)
│   ├── segmentation/
│   │   ├── model.py                  # Multi-channel DeepLabV3+ (8/10/12 ch) & combined Dice+BCE loss
│   │   ├── train.py                  # PyTorch training loop, ImageNet fine-tuning & modality ablation runner
│   │   ├── infer.py                  # Sliding-window tiled inference & vector polygonization (UTM/WGS84)
│   │   ├── rgi_benchmark.py          # RGI v7.0 vector IoU, Dice, Hausdorff distance & area retreat calculation
│   │   └── alphaearth_baseline.py    # Linear/MLP probe over GEE AlphaEarth 64-D embeddings for comparison
│   ├── detection/
│   │   ├── rf_detr.py                # Official Roboflow RF-DETR (`RFDETRNano`/`Base`/`Large`) + built-in CryoDETR
│   │   ├── postprocess.py            # Cross-tile Weighted Boxes Fusion (WBF), pixel-to-CRS projection & H3 indexing
│   │   └── evaluate.py               # COCO mAP@50, mAP@50:95, and per-class precision/recall evaluator
│   ├── velocity/
│   │   ├── correlator.py             # Wallis-normalized coarse NCC + Upsampled-DFT sub-pixel feature tracker
│   │   ├── strain_rate.py            # 2D velocity gradient tensor (dilatation, effective & max tensile strain)
│   │   ├── filtering.py              # SNR, MAD outlier filtering & stable-terrain bedrock shift correction
│   │   └── validation.py             # 3-layer validation: synthetic shifts, bedrock 0-check & NASA ITS_LIVE v2.0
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

1. **Multimodal Ingestion & Alignment:** Pulls co-registered 12-band stacks on a fixed 10 m UTM grid (`EPSG:32645`): Sentinel-2 L2A (`B2–B4, B8, B11, B12`, `NDSI`, `NDWI`), terrain-corrected descending Sentinel-1 SAR (`VV, VH`) with Lee speckle filtering, and **Copernicus DEM GLO-30** (`elevation`, `slope`). Supports both **Google Earth Engine** (with Cloud Score+ & AlphaEarth embeddings) and zero-auth **Microsoft Planetary Computer STAC** + official **UNESCO RGI v7.0** + **NASA ITS_LIVE v2.0** COGs.
2. **Physics-Guided Auto-Labeling (`SAM 2` + `NeRD`):** Combines `NDWI` + flat DEM slope (`<= 10°`, rejecting steep dark mountain shadows) for supraglacial meltwater pools, **NeRD** (Normalised Radon Transform) for linear crevasses, and **Meta SAM 2 (`facebook/sam2.1-hiera-tiny`)** with positive/negative prompts to generate leakage-free DeepLabV3+ masks and RF-DETR COCO datasets.
3. **Glacier Boundary Segmentation & RGI v7.0 Benchmarking:** Fine-tunes ImageNet-pretrained multi-channel **DeepLabV3+** (`Dice + BCE` loss) across `s2_only`, `s2_s1`, and `s2_s1_dem` stacks, blends overlapping tiles with a 2D Hann window, polygonizes to UTM/WGS84, and benchmarks against official **RGI v7.0** outlines.
4. **Transformer Hazard Detection (`RF-DETR`):** Runs **Roboflow RF-DETR** (`RFDETRNano`/`Base`/`Large`, with built-in PyTorch `CryoDETR` Hungarian + GIoU fallback for lightweight CPU tests) to detect `glacial_crevasse` and `meltwater_pool` hazards, merges tile-edge duplicates via Weighted Boxes Fusion, and projects boxes into georeferenced polygons with H3 cell indices.
5. **Sub-Pixel Surface Velocity & 2D Strain-Rate Physics:** Applies Wallis local contrast normalization, coarse NCC + **Upsampled-DFT phase cross-correlation**, and off-glacier stable-terrain co-registration (`correct_stable_terrain_shift`), then differentiates the velocity field to derive 2D max principal tensile strain rate. Validated against synthetic displacement suites, real Mount Everest bedrock (`0 m/yr` check), and **NASA ITS_LIVE v2.0**.
6. **PostGIS Spatial Analytics & Explorer:** Stores boundaries, hazards, and velocity/strain vectors in spatially indexed (`GIST`) PostGIS 3.4 tables. Computes retreat trends (`ST_Difference`) and meltwater-crevasse hydrofracture overlap (`ST_DWithin` 200 m) on an **H3 hexagonal grid**, served live in a **Streamlit + Folium** dashboard.

<p align="center">
  <img src="docs/img/velocity_and_strain.png" alt="Real Khumbu Glacier Sub-Pixel Ice Velocity and 2D Tensile Strain Rate" width="48%">
  <img src="docs/img/trends_and_ablation.png" alt="Real Khumbu Glacier Temporal Trends and Multimodal Sensor Ablation" width="48%">
</p>

---

## Verified Real-Data Benchmarks (Khumbu Glacier, Nepal · 2023–2025)

Evaluated end-to-end on real 10 m **Sentinel-2 L2A (`T45RVL`, `100%` coverage, `0.0–0.4%` cloud)**, descending **Sentinel-1 RTC (`100%` valid)**, **Copernicus DEM GLO-30 (`4,719–7,796 m`)**, official **UNESCO RGI v7.0** (`21` Everest/Khumbu glaciers), and **NASA ITS_LIVE v2.0** (`RGI14A`):

- **Real Acquisitions Used:** `S2A 2023-12-03` + `S1A 2023-11-20` · `S2A 2024-12-07` + `S1A 2024-11-14` · `S2A 2025-12-04` + `S1A 2025-11-21`
- **Auto-Labeling & Detection Backends Verified Live:** Meta **SAM 2** (`facebook/sam2.1-hiera-tiny`, `411` hazard boxes across `192` tiles) and official Roboflow **RF-DETR** (`rf-detr-nano.pth`)
- **Real Multimodal Sensor Ablation (Held-Out Unseen Glacier Tiles, ImageNet `DeepLabV3+`):**

| Model / Sensor Stack | Validation IoU | Validation Dice | Notes |
| :--- | :---: | :---: | :--- |
| `NDSI Threshold Baseline` | `0.528` | `0.651` | Misses boulder-covered Khumbu ablation tongue |
| `DeepLabV3+ (S2 only)` | `0.719` | `0.835` | `+0.191` IoU over optical NDSI |
| `DeepLabV3+ (S2 + S1 RTC)` | `0.733` | `0.845` | Descending SAR separates rough debris-covered ice |
| **`DeepLabV3+ (S2 + S1 + DEM)`** | **`0.749`** | **`0.856`** | **Best overall (`+0.221` IoU vs. NDSI)** |

- **Sub-Pixel Velocity 3-Layer Validation:**
  - **Synthetic Benchmarks (`fft_upsampled`):** Uniform Fourier shift **`0.0158 px` RMSE** · Curved glacier flow **`0.0630 px` RMSE** · Noisy SAR speckle **`0.1890 px` RMSE**
  - **Real Everest Bedrock 0-Check (`2023 → 2024`):** **`0.873 m/yr` median** (`0.087 px` across a 370-day baseline — PASS)
  - **Real NASA ITS_LIVE v2.0 Cross-Validation (`2023 → 2024`):** **`5.18 m/yr` RMSE**, **`R² = 0.55`** directly against NASA's 120 m `autoRIFT` velocity mosaic
- **Live PostGIS 3.4 Outputs:** `3` real Khumbu epochs, `2,650` velocity/strain vectors, `92` H3 hex CryoRisk zones (peak **`90.53 / 100`**), `7/7` meltwater pools flagged within 200 m of crevasses (`ST_DWithin`); `15/15` `pytest` tests passing & `ruff` clean

---

## Study Area (9 Verified Everest / Khumbu Glaciers)

Defined in [`configs/glaciers.yaml`](configs/glaciers.yaml) with verified **RGI v7.0** IDs and split strictly by glacier:

| Split | Glaciers (Verified RGI v7.0) | Count |
| :--- | :--- | :---: |
| **Train** | Ngozumpa · Lhotse · Nuptse · Changri Shar-Nup · Bhote Kosi · Melung | 6 |
| **Val** | Imja–Lhotse Shar (`RGI2000-v7.0-G-15-06763`) | 1 |
| **Test** | Khumbu (`RGI2000-v7.0-G-15-08331`) · Hungu–Merala (`RGI2000-v7.0-G-15-06769`) | 2 |

---

## Quickstart

```bash
cp .env.example .env
docker compose -f docker/docker-compose.yml up -d --wait

python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app,datasets,detection,labeling]"

# Run on 100% real Khumbu Glacier Sentinel-2 + Sentinel-1 + DEM + RGI v7.0 + NASA ITS_LIVE (no login needed)
cryorisk run-pipeline --mode stac --use-imagenet --use-sam2 --epochs 8

# Or run live Google Earth Engine ingestion (requires `earthengine authenticate`)
export CRYORISK_GEE_PROJECT="your-gcp-project-id"
cryorisk ingest --mode gee

# Launch the interactive PostGIS map dashboard on :8501
cryorisk dashboard

# Lint & automated test suite
ruff check src tests && pytest -v
```

---

## License

MIT
