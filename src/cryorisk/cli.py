"""Unified Typer CLI for the CryoRisk geospatial AI pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from cryorisk.config import load_config
from cryorisk.db.repository import CryoRiskRepository
from cryorisk.ingestion.sample_generator import generate_sample_time_series
from cryorisk.pipeline import run_full_pipeline
from cryorisk.velocity.validation import run_synthetic_displacement_benchmark

app = typer.Typer(
    name="cryorisk",
    help="CryoRisk: Validated geospatial AI pipeline for glacier & hazard monitoring.",
    no_args_is_help=True,
)
console = Console()


@app.command("ingest")
def cmd_ingest(
    config_path: Path = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
    mode: str = typer.Option("sample", "--mode", "-m", help="'sample' or 'gee'"),
) -> None:
    """Ingest multi-temporal Sentinel-1/-2 + DEM scenes."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg.data_dir) / "raw"
    if mode == "gee":
        from cryorisk.ingestion.gee_client import GEEIngestionClient

        client = GEEIngestionClient(cfg)
        artifacts = client.ingest_time_series(
            raw_dir,
            windows=[
                ("khumbu_20241015", "2024-09-15", "2024-10-31"),
                ("khumbu_20250415", "2025-03-15", "2025-04-30"),
                ("khumbu_20251015", "2025-09-15", "2025-10-31"),
            ],
        )
    else:
        artifacts, _ = generate_sample_time_series(
            raw_dir,
            gsd_meters=cfg.region.gsd_meters,
            target_crs=cfg.region.target_crs,
        )
    console.print(f"[green]Ingested {len(artifacts)} multimodal scenes into {raw_dir}[/green]")


@app.command("validate-velocity")
def cmd_validate_velocity(
    method: str = typer.Option("fft_upsampled", "--method", help="'fft_upsampled' or 'ncc_parabolic'"),
) -> None:
    """Run synthetic sub-pixel displacement tests to verify velocity tracking accuracy."""
    report = run_synthetic_displacement_benchmark(method=method)  # type: ignore[arg-type]
    table = Table(title=f"CryoRisk Sub-Pixel Velocity Synthetic Validation ({method})")
    table.add_column("Scenario")
    table.add_column("RMSE (px)", justify="right")
    table.add_column("MAE (px)", justify="right")
    table.add_column("Bias dx/dy (px)", justify="right")
    table.add_column("Status")

    for s in report.scenarios:
        status = "[green]PASS[/green]" if s.passed else "[red]FAIL[/red]"
        table.add_row(
            s.scenario,
            f"{s.rmse_px:.4f}",
            f"{s.mae_px:.4f}",
            f"{s.bias_dx_px:+.4f} / {s.bias_dy_px:+.4f}",
            status,
        )
    console.print(table)
    if not report.overall_passed:
        raise typer.Exit(code=1)


@app.command("db-init")
def cmd_db_init(
    config_path: Path = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
) -> None:
    """Initialize PostgreSQL/PostGIS schema and verify connectivity."""
    cfg = load_config(config_path)
    repo = CryoRiskRepository(cfg)
    repo.init_schema()
    console.print(f"[green]PostGIS ready:[/green] {repo.healthcheck()}")


@app.command("run-pipeline")
def cmd_run_pipeline(
    config_path: Path = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
    epochs: int = typer.Option(12, "--epochs", "-e", help="Training epochs for DeepLabV3+ & RF-DETR"),
    skip_db: bool = typer.Option(False, "--skip-db", help="Run without writing to PostGIS"),
    no_ablation: bool = typer.Option(False, "--no-ablation", help="Skip sensor modality ablation study"),
) -> None:
    """Run the complete CryoRisk pipeline end-to-end and write figures + JSON summary."""
    cfg = load_config(config_path)
    console.print(f"[bold cyan]Running CryoRisk pipeline for {cfg.region.name}...[/bold cyan]")
    summary = run_full_pipeline(
        cfg,
        skip_db=skip_db,
        run_ablation=not no_ablation,
        epochs=epochs,
    )
    console.print_json(json.dumps(summary, indent=2))
    console.print(f"[bold green]Report saved to {summary['report_path']}[/bold green]")


@app.command("dashboard")
def cmd_dashboard(
    port: int = typer.Option(8501, "--port", "-p"),
) -> None:
    """Launch the interactive Streamlit + Folium geospatial dashboard."""
    app_file = Path(__file__).parent / "app" / "dashboard.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port)],
        check=True,
    )


if __name__ == "__main__":
    app()
