"""
Traditional Counterfactuals: A Python package for generating counterfactual explanations
for object detection models using superpixel-based perturbations.

This package provides tools to understand what causes object detection models
to change their predictions by applying minimal perturbations to images.
"""

__version__ = "1.0.0"
__author__ = "Günel Aghakishiyeva"
__email__ = "gunel.aghakishiyeva@duke.edu"

from .core.counterfactual_generator import CounterfactualGenerator
from .core.model_wrappers import YOLOWrapper, FasterRCNNWrapper
from .core.perturbation_engine import PerturbationEngine
from .core.superpixel_generator import SuperpixelGenerator
from .utils.batch_processor import run_batch, run_single

__all__ = [
    "CounterfactualGenerator",
    "YOLOWrapper", 
    "FasterRCNNWrapper",
    "PerturbationEngine",
    "SuperpixelGenerator",
    "run_batch",
    "run_single"
]
