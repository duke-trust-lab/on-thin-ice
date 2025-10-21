"""
Batch processing utilities for counterfactual generation.

This module provides functions for processing multiple images in batch
and single image processing with proper error handling.
"""

import csv
import glob
import logging
import os
from typing import Dict, List, Optional

from ..core.counterfactual_generator import CounterfactualGenerator

logger = logging.getLogger(__name__)


def run_batch(
    input_dir: str,
    model_type: str,
    model_path: str,
    perturbation: str = "blur",
    label_map: Optional[Dict[int, str]] = None,
    nms_threshold: float = 0.5,
    num_classes: Optional[int] = None,
    target_detection_idx: int = 0,
    confidence_threshold: float = 0.45,
):
    """
    Run counterfactual generation on a batch of images.
    
    Args:
        input_dir: Directory containing input images
        model_type: Type of model ('yolo' or 'fasterrcnn')
        model_path: Path to model file
        perturbation: Type of perturbation ('mask', 'blur', 'noise')
        label_map: Mapping from class IDs to class names
        nms_threshold: NMS threshold
        num_classes: Number of classes (for Faster R-CNN)
        target_detection_idx: Index of target detection to perturb
        confidence_threshold: Confidence threshold for detections
        
    Returns:
        List of result dictionaries
    """
    images_out = os.path.join(input_dir, "result_images")
    stats_out = os.path.join(input_dir, "result_stats")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(stats_out, exist_ok=True)

    try:
        gen = CounterfactualGenerator(
            model_type=model_type,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            label_map=label_map,
            nms_threshold=nms_threshold,
            num_classes=num_classes,
        )
    except Exception as e:
        logger.error(f"Failed to initialize CounterfactualGenerator: {e}")
        return []

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_paths.extend(glob.glob(os.path.join(input_dir, ext)))

    if not img_paths:
        logger.warning(f"No images found in {input_dir}")
        return []

    out_csv = os.path.join(stats_out, "all_results.csv")
    fieldnames = [
        "image_name",
        "success",
        "flip_successful",
        "original_confidence",
        "final_confidence",
        "superpixels_used",
        "area_changed_pct",
        "side_by_side_path",
    ]
    results_batch: List[Dict] = []

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for img_path in img_paths:
            name = os.path.splitext(os.path.basename(img_path))[0]
            logger.info(f"Processing {name}...")
            side_path = os.path.join(images_out, f"{name}_sidebyside.png")

            try:
                res = gen.generate_counterfactual(
                    image_path=img_path,
                    perturbation_type=perturbation,
                    target_detection_idx=target_detection_idx,
                    save_path=side_path,
                    csv_dir=stats_out,
                    save_overlays=False,
                )

                row = {
                    "image_name": name,
                    "success": res.get("success"),
                    "flip_successful": res.get("flip_successful"),
                    "original_confidence": res.get("original_confidence"),
                    "final_confidence": res.get("final_confidence"),
                    "superpixels_used": res.get("superpixels_used"),
                    "area_changed_pct": res.get("area_changed_pct"),
                    "side_by_side_path": res.get("side_by_side_path"),
                }
                w.writerow(row)
                results_batch.append(row)

            except Exception as e:
                logger.error(f"Error processing {name}: {e}")
                row = {
                    "image_name": name,
                    "success": False,
                    "flip_successful": None,
                    "original_confidence": None,
                    "final_confidence": None,
                    "superpixels_used": None,
                    "area_changed_pct": None,
                    "side_by_side_path": "",
                }
                w.writerow(row)
                results_batch.append(row)

    logger.info(f"Batch processing complete. Results saved to {out_csv}")
    return results_batch


def run_single(
    image_path: str,
    model_type: str,
    model_path: str,
    perturbation: str = "blur",
    output_dir: Optional[str] = None,
    label_map: Optional[Dict[int, str]] = None,
    nms_threshold: float = 0.5,
    num_classes: Optional[int] = None,
    target_detection_idx: int = 0,
    confidence_threshold: float = 0.5,
):
    """
    Run counterfactual generation on a single image.
    
    Args:
        image_path: Path to input image
        model_type: Type of model ('yolo' or 'fasterrcnn')
        model_path: Path to model file
        perturbation: Type of perturbation ('mask', 'blur', 'noise')
        output_dir: Directory to save outputs (default: same as image)
        label_map: Mapping from class IDs to class names
        nms_threshold: NMS threshold
        num_classes: Number of classes (for Faster R-CNN)
        target_detection_idx: Index of target detection to perturb
        confidence_threshold: Confidence threshold for detections
        
    Returns:
        Result dictionary
    """
    if output_dir is None:
        output_dir = os.path.dirname(image_path) or "."

    images_out = os.path.join(output_dir, "result_images")
    stats_out = os.path.join(output_dir, "result_stats")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(stats_out, exist_ok=True)

    try:
        gen = CounterfactualGenerator(
            model_type=model_type,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            label_map=label_map,
            nms_threshold=nms_threshold,
            num_classes=num_classes,
        )
    except Exception as e:
        logger.error(f"Failed to initialize CounterfactualGenerator: {e}")
        return {
            "success": False,
            "message": f"Failed to initialize generator: {e}",
        }

    img_name = os.path.splitext(os.path.basename(image_path))[0]
    side_path = os.path.join(images_out, f"{img_name}_sidebyside.png")

    try:
        result = gen.generate_counterfactual(
            image_path=image_path,
            perturbation_type=perturbation,
            target_detection_idx=target_detection_idx,
            save_path=side_path,
            csv_dir=stats_out,
            save_overlays=False,
        )
        return result
    except Exception as e:
        logger.error(f"Error processing single image {image_path}: {e}")
        return {
            "success": False,
            "message": f"Error processing image: {e}",
        }
