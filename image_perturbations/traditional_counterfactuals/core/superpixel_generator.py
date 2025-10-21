"""
Superpixel generation using SLIC algorithm.

This module provides functionality for generating superpixels from images
which are used as the basic units for counterfactual perturbations.
"""

import logging
from typing import Tuple

import numpy as np
from skimage.segmentation import slic
from skimage.util import img_as_float

logger = logging.getLogger(__name__)


class SuperpixelGenerator:
    """Generates superpixels using SLIC algorithm"""

    def __init__(self, n_segments: int = 300, compactness: float = 20):
        """
        Initialize superpixel generator.
        
        Args:
            n_segments: Number of superpixels to generate
            compactness: Compactness parameter for SLIC algorithm
        """
        self.n_segments = n_segments
        self.compactness = compactness

    def generate(self, image: np.ndarray) -> np.ndarray:
        """
        Generate superpixels from an image.
        
        Args:
            image: Input image as numpy array (H, W, C)
            
        Returns:
            Superpixel segmentation as numpy array (H, W) with integer labels
        """
        try:
            # Convert to float and ensure proper format
            image_float = img_as_float(image).astype(np.float32)
            
            # Generate superpixels using SLIC
            segments = slic(
                image_float,
                n_segments=self.n_segments,
                compactness=self.compactness,
                start_label=1,
                channel_axis=2,
            )
            
            logger.debug(f"Generated {len(np.unique(segments))} superpixels")
            return segments
            
        except Exception as e:
            logger.error(f"Error generating superpixels: {e}")
            # Return a simple grid as fallback
            h, w = image.shape[:2]
            grid_h = int(np.sqrt(self.n_segments * h / w))
            grid_w = int(self.n_segments / grid_h)
            segments = np.zeros((h, w), dtype=int)
            
            for i in range(grid_h):
                for j in range(grid_w):
                    y1, y2 = i * h // grid_h, (i + 1) * h // grid_h
                    x1, x2 = j * w // grid_w, (j + 1) * w // grid_w
                    segments[y1:y2, x1:x2] = i * grid_w + j + 1
                    
            return segments
