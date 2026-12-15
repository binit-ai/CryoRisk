"""Sub-pixel cross-correlation surface velocity tracking, 2D strain rates, and 3-layer validation."""

from cryorisk.velocity.correlator import VelocityField, estimate_surface_velocity
from cryorisk.velocity.filtering import correct_stable_terrain_shift, filter_velocity_field
from cryorisk.velocity.strain_rate import StrainRateField, compute_strain_rate_field
from cryorisk.velocity.validation import (
    StableTerrainReport,
    SyntheticValidationReport,
    VelocityCrossValidationReport,
    cross_validate_with_reference_velocity,
    evaluate_stable_terrain_bias,
    run_synthetic_displacement_benchmark,
)

__all__ = [
    "StableTerrainReport",
    "StrainRateField",
    "SyntheticValidationReport",
    "VelocityCrossValidationReport",
    "VelocityField",
    "compute_strain_rate_field",
    "correct_stable_terrain_shift",
    "cross_validate_with_reference_velocity",
    "estimate_surface_velocity",
    "evaluate_stable_terrain_bias",
    "filter_velocity_field",
    "run_synthetic_displacement_benchmark",
]
