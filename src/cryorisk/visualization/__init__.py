"""Matplotlib visualizations for CryoRisk segmentation, hazards, velocity, and trends."""

from cryorisk.visualization.maps import (
    plot_boundary_and_hazards,
    plot_trends_and_ablation,
    plot_velocity_and_strain,
)

__all__ = [
    "plot_boundary_and_hazards",
    "plot_trends_and_ablation",
    "plot_velocity_and_strain",
]
