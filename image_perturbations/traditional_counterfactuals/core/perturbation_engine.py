"""
Perturbation engine for generating different types of image perturbations.

This module provides methods for applying various perturbations to images
including masking, blurring, and noise addition for counterfactual generation.
"""

import logging
from typing import Optional

import cv2
import numpy as np
from skimage.filters import gaussian

logger = logging.getLogger(__name__)


class PerturbationEngine:
    """Handles different types of image perturbations"""

    @staticmethod
    def _dilate(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
        """Dilate a binary mask by the specified number of pixels."""
        if pixels <= 0:
            return mask
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1)
        )
        return cv2.dilate(mask.astype(np.uint8) * 255, k, iterations=1).astype(bool)

    @staticmethod
    def _bg_color(image: np.ndarray, bbox: list) -> np.ndarray:
        """Mean color outside the bbox as a crude background proxy."""
        h, w, _ = image.shape
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        outside = np.ones((h, w), bool)
        outside[y1:y2, x1:x2] = False
        if outside.any():
            c = image[outside].mean(axis=0)
            return c.astype(np.uint8)
        return np.array([127, 127, 127], dtype=np.uint8)

    @staticmethod
    def white_mask(
        image: np.ndarray,
        superpixel_mask: np.ndarray,
        fill_color: Optional[np.ndarray] = None,
        dilate_px: int = 2,
    ) -> np.ndarray:
        """
        Apply white masking to specified superpixels.
        
        Args:
            image: Input image as numpy array
            superpixel_mask: Binary mask indicating superpixels to perturb
            fill_color: Color to fill the masked area (default: gray)
            dilate_px: Number of pixels to dilate the mask
            
        Returns:
            Perturbed image with masked areas
        """
        perturbed = image.copy()
        m = PerturbationEngine._dilate(superpixel_mask, dilate_px)
        if fill_color is None:
            fill_color = np.array([127, 127, 127], dtype=np.uint8)
        perturbed[m] = fill_color
        return perturbed

    @staticmethod
    def blur(
        image: np.ndarray,
        superpixel_mask: np.ndarray,
        sigma: float = 3.0,
        dilate_px: int = 2,
    ) -> np.ndarray:
        """
        Apply Gaussian blur to specified superpixels.
        
        Args:
            image: Input image as numpy array
            superpixel_mask: Binary mask indicating superpixels to perturb
            sigma: Standard deviation for Gaussian blur
            dilate_px: Number of pixels to dilate the mask
            
        Returns:
            Perturbed image with blurred areas
        """
        try:
            perturbed = image.copy().astype(float)
            blurred = gaussian(perturbed / 255.0, sigma=sigma, channel_axis=2) * 255.0
            m = PerturbationEngine._dilate(superpixel_mask, dilate_px)
            perturbed[m] = blurred[m]
            return perturbed.astype(np.uint8)
        except Exception as e:
            logger.error(f"Error applying blur perturbation: {e}")
            return image

    @staticmethod
    def noise(
        image: np.ndarray,
        superpixel_mask: np.ndarray,
        noise_level: float = 0.3,
        dilate_px: int = 2,
    ) -> np.ndarray:
        """
        Apply noise to specified superpixels.
        
        Args:
            image: Input image as numpy array
            superpixel_mask: Binary mask indicating superpixels to perturb
            noise_level: Standard deviation of noise (0-1)
            dilate_px: Number of pixels to dilate the mask
            
        Returns:
            Perturbed image with noise added to specified areas
        """
        try:
            perturbed = image.copy().astype(float)
            noise = np.random.normal(0, noise_level * 255, image.shape)
            m = PerturbationEngine._dilate(superpixel_mask, dilate_px)
            perturbed[m] = np.clip(perturbed[m] + noise[m], 0, 255)
            return perturbed.astype(np.uint8)
        except Exception as e:
            logger.error(f"Error applying noise perturbation: {e}")
            return image
