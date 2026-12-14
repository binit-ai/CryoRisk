"""Physics-guided auto-labeling using NeRD fracture detection and SAM 2."""

from cryorisk.labeling.dataset_builder import DatasetBuildSummary, build_training_datasets
from cryorisk.labeling.nerd_fractures import (
    compute_nerd_damage_map,
    detect_crevasse_candidates,
    detect_meltwater_candidates,
)
from cryorisk.labeling.sam2_annotator import AutoLabelResult, SAM2GlacierAnnotator

__all__ = [
    "AutoLabelResult",
    "DatasetBuildSummary",
    "SAM2GlacierAnnotator",
    "build_training_datasets",
    "compute_nerd_damage_map",
    "detect_crevasse_candidates",
    "detect_meltwater_candidates",
]
