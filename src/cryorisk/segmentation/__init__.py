"""DeepLabV3+ glacier boundary segmentation, RGI 7.0 benchmarking, and AlphaEarth baseline."""

from cryorisk.segmentation.alphaearth_baseline import AlphaEarthProbe, evaluate_alphaearth_baseline
from cryorisk.segmentation.dataset import GlacierSegmentationDataset
from cryorisk.segmentation.infer import SegmentationPrediction, predict_scene_glacier_boundary
from cryorisk.segmentation.model import DiceBCELoss, build_deeplabv3plus, compute_binary_metrics
from cryorisk.segmentation.rgi_benchmark import RGIBenchmarkReport, benchmark_against_rgi
from cryorisk.segmentation.train import TrainResult, run_modality_ablation, train_deeplabv3plus

__all__ = [
    "AlphaEarthProbe",
    "DiceBCELoss",
    "GlacierSegmentationDataset",
    "RGIBenchmarkReport",
    "SegmentationPrediction",
    "TrainResult",
    "benchmark_against_rgi",
    "build_deeplabv3plus",
    "compute_binary_metrics",
    "evaluate_alphaearth_baseline",
    "predict_scene_glacier_boundary",
    "run_modality_ablation",
    "train_deeplabv3plus",
]
