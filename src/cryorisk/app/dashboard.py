"""CryoRisk Interactive Geospatial Explorer (Streamlit + Folium + Plotly + PostGIS)."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from cryorisk.config import load_config
from cryorisk.db.repository import CryoRiskRepository

st.set_page_config(page_title="CryoRisk Glacier Monitor", layout="wide")
st.title("CryoRisk — Glacier Monitoring & Hazard Risk Explorer")

cfg = load_config("configs/default.yaml")
repo = CryoRiskRepository(cfg)

try:
    pg_ver = repo.healthcheck()
    summary_df = repo.fetch_temporal_summary()
except Exception as exc:
    st.error(f"Could not connect to PostGIS ({cfg.database.host}:{cfg.database.port}): {exc}")
    st.info("Start PostGIS via `docker compose -f docker/docker-compose.yml up -d` and run `cryorisk run-pipeline`.")
    st.stop()

st.caption(f"Connected to PostGIS `{pg_ver}` | Study Site: **{cfg.region.name}**")

if summary_df.empty:
    st.warning("No CryoRisk scenes found in PostGIS yet. Run `cryorisk run-pipeline` first.")
    st.stop()

# Sidebar controls
st.sidebar.header("Map Controls")
scene_labels = [
    f"{row['scene_id']} ({str(row['acquired_at'])[:10]})" for _, row in summary_df.iterrows()
]
selected_idx = st.sidebar.select_slider(
    "Select Acquisition Date",
    options=list(range(len(scene_labels))),
    value=len(scene_labels) - 1,
    format_func=lambda i: scene_labels[i],
)
selected_row = summary_df.iloc[selected_idx]
acq_id = int(selected_row["acquisition_id"])

show_rgi = st.sidebar.checkbox("RGI 7.0 Baseline (~2000)", value=True)
show_boundary = st.sidebar.checkbox("DeepLabV3+ Glacier Boundary", value=True)
show_hazards = st.sidebar.checkbox("RF-DETR Hazards (Crevasses & Meltwater)", value=True)
show_risk = st.sidebar.checkbox("H3 CryoRisk Danger Heatmap", value=True)
show_vel = st.sidebar.checkbox("Sub-Pixel Velocity Samples", value=True)

# Top KPI strip
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Glacier Area", f"{float(selected_row['area_km2'] or 0):.2f} km²")
c2.metric("RGI 7.0 IoU", f"{float(selected_row['rgi_iou'] or 0):.3f}")
c3.metric("Retreat vs ~2000", f"{float(selected_row['retreat_pct'] or 0):.1f}%")
c4.metric("Meltwater / Crevasses", f"{int(selected_row['meltwater_count'])} / {int(selected_row['crevasse_count'])}")
c5.metric("Peak CryoRisk Score", f"{float(selected_row['max_cryorisk_score'] or 0):.1f} / 100")

# Interactive Folium Map centered on Khumbu / Imja Glacier
m = folium.Map(location=[27.99, 86.835], zoom_start=13, tiles="Esri.WorldImagery")

if show_rgi:
    rgi_gj = repo.fetch_rgi_geojson()
    if rgi_gj["features"]:
        folium.GeoJson(
            rgi_gj,
            name="RGI 7.0 (~2000)",
            style_function=lambda _: {"color": "#FFEA00", "weight": 2, "dashArray": "5 5", "fillOpacity": 0.05},
        ).add_to(m)

if show_boundary:
    bnd_gj = repo.fetch_boundaries_geojson(acq_id)
    if bnd_gj["features"]:
        folium.GeoJson(
            bnd_gj,
            name="DeepLabV3+ Boundary",
            style_function=lambda _: {"color": "#00E5FF", "weight": 2.5, "fillColor": "#00E5FF", "fillOpacity": 0.12},
            tooltip=folium.GeoJsonTooltip(fields=["model_name", "area_km2", "rgi_iou", "retreat_pct"]),
        ).add_to(m)

if show_risk:
    risk_gj = repo.fetch_risk_zones_geojson(acq_id)
    risk_colors = {"LOW": "#66BB6A", "MODERATE": "#FFA726", "HIGH": "#EF5350", "CRITICAL": "#B71C1C"}
    if risk_gj["features"]:
        folium.GeoJson(
            risk_gj,
            name="H3 CryoRisk Heatmap",
            style_function=lambda feat: {
                "color": "#FFFFFF",
                "weight": 0.7,
                "fillColor": risk_colors.get(feat["properties"]["risk_level"], "#90A4AE"),
                "fillOpacity": 0.52,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "risk_level",
                    "cryorisk_score",
                    "meltwater_count",
                    "crevasse_count",
                    "mean_speed_m_yr",
                    "hydrofracture_overlap",
                ]
            ),
        ).add_to(m)

if show_hazards:
    haz_gj = repo.fetch_hazards_geojson(acq_id)
    if haz_gj["features"]:
        folium.GeoJson(
            haz_gj,
            name="RF-DETR Hazards",
            style_function=lambda feat: {
                "color": "#29B6F6" if feat["properties"]["hazard_type"] == "meltwater_pool" else "#FF3D00",
                "weight": 2,
                "fillOpacity": 0.35,
            },
            tooltip=folium.GeoJsonTooltip(fields=["hazard_type", "confidence", "area_m2"]),
        ).add_to(m)

if show_vel:
    vel_df = repo.fetch_velocity_df(acq_id)
    on_ice = vel_df[vel_df["on_glacier"] == True]  # noqa: E712
    for _, vrow in on_ice.iloc[::4].iterrows():
        folium.CircleMarker(
            location=[float(vrow["lat"]), float(vrow["lon"])],
            radius=3.5,
            color="#FFFFFF",
            fill=True,
            fill_color="#FFEB3B",
            fill_opacity=0.85,
            popup=f"Speed: {vrow['speed_m_yr']:.1f} m/yr | Tensile Strain: {(vrow['max_principal_strain_yr'] or 0):.3f}/yr",
        ).add_to(m)

folium.LayerControl().add_to(m)
st_folium(m, width=None, height=560)

# Bottom analytics charts
col_left, col_right = st.columns(2)
with col_left:
    fig_area = px.line(
        summary_df,
        x="acquired_at",
        y="area_km2",
        markers=True,
        title="Glacier Area Retreat Over Time (PostGIS)",
        labels={"acquired_at": "Date", "area_km2": "Area (km²)"},
    )
    st.plotly_chart(fig_area, use_container_width=True)

with col_right:
    report_file = Path("outputs/reports/pipeline_summary.json")
    if report_file.exists():
        rep = json.loads(report_file.read_text(encoding="utf-8"))
        ablation = rep.get("segmentation", {}).get("ablation", [])
        if ablation:
            fig_ab = px.bar(
                ablation,
                x="model",
                y="val_iou",
                color="val_iou",
                title="Sensor Modality Ablation (IoU)",
                range_y=[0, 1.05],
            )
            st.plotly_chart(fig_ab, use_container_width=True)
