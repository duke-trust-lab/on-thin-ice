"""
Main counterfactual generator for creating explanations.

This module provides the core functionality for generating counterfactual
explanations by finding minimal perturbations that change model predictions.
"""

import csv
import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from .model_wrappers import ModelWrapper, YOLOWrapper, FasterRCNNWrapper
from .perturbation_engine import PerturbationEngine
from .superpixel_generator import SuperpixelGenerator

logger = logging.getLogger(__name__)


def _get_frcnn_builder():
    """
    Import get_fasterrcnn_model from the core module.
    """
    from .fasterrcnn_builder import get_fasterrcnn_model
    return get_fasterrcnn_model


class CounterfactualGenerator:
    """Main class for generating counterfactual explanations"""

    def __init__(
        self,
        model_type: str,
        model_path: str,
        confidence_threshold: float = 0.5,
        label_map: Optional[Dict[int, str]] = None,
        nms_threshold: float = 0.5,  # kept for API symmetry; wrapper doesn't use it
        num_classes: Optional[int] = None,
    ):
        """
        Initialize counterfactual generator.
        
        Args:
            model_type: Type of model ('yolo' or 'fasterrcnn')
            model_path: Path to model file
            confidence_threshold: Confidence threshold for detections
            label_map: Mapping from class IDs to class names
            nms_threshold: NMS threshold (for API compatibility)
            num_classes: Number of classes (for Faster R-CNN)
        """
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize model wrapper
        if model_type.lower() == "yolo":
            self.model = YOLOWrapper(model_path, confidence_threshold)
        elif model_type.lower() in ["fasterrcnn", "faster_rcnn"]:
            get_model_fn = _get_frcnn_builder()
            self.model = FasterRCNNWrapper(
                model_path=model_path,
                confidence_threshold=confidence_threshold,
                label_map=label_map,
                num_classes=num_classes,  # wrapper can also infer from ckpt
                get_model_fn=get_model_fn,  # <-- critical: use your builder
                force_cpu=True,  # parity with your original script
            )
        else:
            raise ValueError("model_type must be 'yolo' or 'fasterrcnn'")

        self.model.load_model()
        self.superpixel_gen = SuperpixelGenerator()
        self.perturbation_engine = PerturbationEngine()

    def load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess an image."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Could not read image at {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise

    def get_superpixels_for_detection(
        self, superpixels: np.ndarray, detection: Dict
    ) -> List[int]:
        """Get superpixels that overlap with a detection bounding box."""
        x1, y1, x2, y2 = detection["bbox"]
        H, W = superpixels.shape

        x1 = max(0, min(int(x1), W - 1))
        x2 = max(0, min(int(x2), W - 1))
        y1 = max(0, min(int(y1), H - 1))
        y2 = max(0, min(int(y2), H - 1))

        if x2 <= x1 or y2 <= y1:
            return []

        bbox_mask = np.zeros(superpixels.shape, dtype=bool)
        bbox_mask[y1:y2, x1:x2] = True

        overlapping_superpixels = np.unique(superpixels[bbox_mask])
        return overlapping_superpixels.tolist()

    def create_superpixel_mask(
        self, superpixels: np.ndarray, selected_ids: List[int]
    ) -> np.ndarray:
        """Create a binary mask for selected superpixels."""
        mask = np.zeros(superpixels.shape, dtype=bool)
        for sp_id in selected_ids:
            mask[superpixels == sp_id] = True
        return mask

    def find_minimal_perturbation(
        self,
        image: np.ndarray,
        target_detection: Dict,
        perturbation_type: str = "mask",
        max_iterations: int = 80,
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Find minimal perturbation to change the target detection.
        
        Args:
            image: Input image
            target_detection: Target detection to perturb
            perturbation_type: Type of perturbation ('mask', 'blur', 'noise')
            max_iterations: Maximum number of iterations
            
        Returns:
            Tuple of (perturbed_image, selected_superpixel_ids)
        """
        superpixels = self.superpixel_gen.generate(image)
        candidate_superpixels = self.get_superpixels_for_detection(
            superpixels, target_detection
        )

        # If bbox is tiny relative to segments, include a 1-superpixel ring around it
        if len(candidate_superpixels) < 5:
            x1, y1, x2, y2 = target_detection["bbox"]
            pad = max(2, int(0.02 * max(image.shape[:2])))
            x1p, y1p, x2p, y2p = x1 - pad, y1 - pad, x2 + pad, y2 + pad
            bbox_mask2 = np.zeros_like(superpixels, dtype=bool)
            H, W = superpixels.shape
            x1p = max(0, min(x1p, W - 1))
            x2p = max(0, min(x2p, W - 1))
            y1p = max(0, min(y1p, H - 1))
            y2p = max(0, min(y2p, H - 1))
            if x2p > x1p and y2p > y1p:
                bbox_mask2[y1p:y2p, x1p:x2p] = True
                ring = np.unique(superpixels[bbox_mask2]).tolist()
                s = set(candidate_superpixels)
                candidate_superpixels += [r for r in ring if r not in s]

        selected: List[int] = []
        bg_fill = self.perturbation_engine._bg_color(image, target_detection["bbox"])

        for _ in range(min(max_iterations, len(candidate_superpixels))):
            best_sp = None
            best_conf_this_round = float("inf")

            for sp_id in candidate_superpixels:
                if sp_id in selected:
                    continue
                temp_sel = selected + [sp_id]
                temp_mask = self.create_superpixel_mask(superpixels, temp_sel)

                if perturbation_type == "mask":
                    perturbed_image = self.perturbation_engine.white_mask(
                        image, temp_mask, fill_color=bg_fill, dilate_px=2
                    )
                elif perturbation_type == "blur":
                    perturbed_image = self.perturbation_engine.blur(
                        image, temp_mask, sigma=5.0, dilate_px=2
                    )
                elif perturbation_type == "noise":
                    perturbed_image = self.perturbation_engine.noise(
                        image, temp_mask, noise_level=0.6, dilate_px=2
                    )
                else:
                    raise ValueError(
                        "perturbation_type must be 'mask', 'blur', or 'noise'"
                    )

                new_detections = self.model.predict(perturbed_image)
                conf = self.get_matching_detection_confidence(
                    new_detections, target_detection
                )

                if conf < best_conf_this_round:
                    best_conf_this_round = conf
                    best_sp = sp_id

            if best_sp is None:
                break
            selected.append(best_sp)

            if best_conf_this_round < self.confidence_threshold:
                final_mask = self.create_superpixel_mask(superpixels, selected)
                if perturbation_type == "mask":
                    final_image = self.perturbation_engine.white_mask(
                        image, final_mask, fill_color=bg_fill, dilate_px=2
                    )
                elif perturbation_type == "blur":
                    final_image = self.perturbation_engine.blur(
                        image, final_mask, sigma=5.0, dilate_px=2
                    )
                else:
                    final_image = self.perturbation_engine.noise(
                        image, final_mask, noise_level=0.6, dilate_px=2
                    )
                return final_image, selected

        final_mask = self.create_superpixel_mask(superpixels, selected)
        if perturbation_type == "mask":
            final_image = self.perturbation_engine.white_mask(
                image, final_mask, fill_color=bg_fill, dilate_px=2
            )
        elif perturbation_type == "blur":
            final_image = self.perturbation_engine.blur(
                image, final_mask, sigma=5.0, dilate_px=2
            )
        else:
            final_image = self.perturbation_engine.noise(
                image, final_mask, noise_level=0.6, dilate_px=2
            )
        return final_image, selected

    def get_matching_detection_confidence(
        self, detections: List[Dict], target_detection: Dict
    ) -> float:
        """
        Return confidence of the detection that best matches target by IoU and class_id.
        If no adequate overlap (IoU < 0.2), treat as disappearance -> confidence 0.0.
        """
        target_bbox = target_detection["bbox"]
        target_id = target_detection.get("class_id", None)
        best_iou, best_conf = 0.0, 0.0
        for d in detections:
            if target_id is not None and d.get("class_id") != target_id:
                continue
            iou = self.calculate_iou(d["bbox"], target_bbox)
            if iou > best_iou:
                best_iou = iou
                best_conf = d["confidence"]
        return best_conf if best_iou >= 0.2 else 0.0

    @staticmethod
    def calculate_iou(bbox1: List[int], bbox2: List[int]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def visualize_results(
        self,
        original_image: np.ndarray,
        perturbed_image: np.ndarray,
        original_detections: List[Dict],
        perturbed_detections: List[Dict],
        target_detection: Dict,
        save_path: Optional[str] = None,
        selected_superpixel_ids: Optional[List[int]] = None,
        save_overlays: bool = False,
    ):
        """
        Create side-by-side visualization of original and perturbed results.
        """
        if save_path:
            root, ext = os.path.splitext(save_path)
            stem = root if root else "counterfactual"
            side_by_side_path = (
                save_path if ext.lower() == ".png" else f"{stem}_side_by_side.png"
            )
            before_overlay_path = f"{stem}_before_overlay.png"
            after_overlay_path = f"{stem}_after_overlay.png"
        else:
            stem = "counterfactual"
            side_by_side_path = "counterfactual_side_by_side.png"
            before_overlay_path = "counterfactual_before_overlay.png"
            after_overlay_path = "counterfactual_after_overlay.png"

        os.makedirs(os.path.dirname(side_by_side_path) or ".", exist_ok=True)

        def _best_match(dets, target, iou_thr=0.3):
            best = None
            best_iou = 0.0
            tid = target.get("class_id", None)
            for d in dets:
                if tid is not None and d.get("class_id") != tid:
                    continue
                iou = self.calculate_iou(d["bbox"], target["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best = d
            return best if best_iou >= iou_thr else None

        def _draw_one(ax, det, edge_color, label_bg):
            x1, y1, x2, y2 = det["bbox"]
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    edgecolor=edge_color,
                    facecolor="none",
                    linewidth=3,
                    zorder=5,
                )
            )
            label_txt = f"{det['confidence']:.2f}"
            ax.text(
                x1,
                max(y1 - 5, 0),
                label_txt,
                fontsize=10,
                color="white",
                bbox=dict(facecolor=label_bg, alpha=0.8, pad=2, edgecolor="none"),
                va="bottom",
                zorder=10,
                clip_on=True,
            )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

        ax1.imshow(original_image)
        ax1.set_title("Original Image")
        ax1.axis("off")
        m_orig = _best_match(original_detections, target_detection, iou_thr=0.3)
        if m_orig is not None:
            _draw_one(ax1, m_orig, edge_color="lime", label_bg="green")

        ax2.imshow(perturbed_image)
        ax2.set_title("Perturbed Image")
        ax2.axis("off")
        m_pert = _best_match(perturbed_detections, target_detection, iou_thr=0.3)
        if m_pert is not None:
            _draw_one(ax2, m_pert, edge_color="red", label_bg="red")

        plt.tight_layout()
        plt.savefig(side_by_side_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        if save_overlays and selected_superpixel_ids:
            superpixels = self.superpixel_gen.generate(original_image)
            mask = self.create_superpixel_mask(superpixels, selected_superpixel_ids)

            before = original_image.copy()
            before[mask] = (
                0.6 * before[mask] + 0.4 * np.array([127, 127, 127])
            ).astype(np.uint8)
            plt.figure(figsize=(6, 6))
            plt.imshow(before)
            plt.axis("off")
            plt.title("Mask overlay (before)")
            plt.tight_layout()
            plt.savefig(before_overlay_path, dpi=200)
            plt.close()

            after = perturbed_image.copy()
            after[mask] = (0.6 * after[mask] + 0.4 * np.array([127, 127, 127])).astype(
                np.uint8
            )
            plt.figure(figsize=(6, 6))
            plt.imshow(after)
            plt.axis("off")
            plt.title("Mask overlay (after)")
            plt.tight_layout()
            plt.savefig(after_overlay_path, dpi=200)
            plt.close()

    def _select_target_detection(
        self, detections: List[Dict], target_idx: int
    ) -> Optional[Dict]:
        """Select target detection by index."""
        if not detections:
            return None
        ds = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        return ds[min(max(target_idx, 0), len(ds) - 1)]

    def _write_results_csv(
        self,
        csv_path: str,
        image_path: str,
        image_shape: Tuple[int, int, int],
        detections_found: int,
        target_bbox: List[int],
        original_conf: float,
        final_conf: float,
        flip_successful: bool,
        superpixels_used: int,
        selected_ids: List[int],
        perturbation_type: str,
        area_changed_pct: float,
        files_out: Dict[str, str],
        iou_disappear_threshold: float = 0.2,
    ):
        """Write results to CSV file."""
        fieldnames = [
            "image_path",
            "image_h",
            "image_w",
            "image_c",
            "detections_found",
            "target_bbox",
            "original_conf",
            "final_conf",
            "flip_successful",
            "confidence_threshold",
            "iou_disappear_threshold",
            "perturbation_type",
            "superpixels_used",
            "selected_superpixel_ids",
            "area_changed_pct",
            "side_by_side_path",
            "before_overlay_path",
            "after_overlay_path",
        ]
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    "image_path": image_path,
                    "image_h": image_shape[0],
                    "image_w": image_shape[1],
                    "image_c": image_shape[2] if len(image_shape) == 3 else 1,
                    "detections_found": detections_found,
                    "target_bbox": str(target_bbox),
                    "original_conf": f"{original_conf:.6f}",
                    "final_conf": f"{final_conf:.6f}",
                    "flip_successful": flip_successful,
                    "confidence_threshold": f"{self.confidence_threshold:.6f}",
                    "iou_disappear_threshold": f"{iou_disappear_threshold:.6f}",
                    "perturbation_type": perturbation_type,
                    "superpixels_used": superpixels_used,
                    "selected_superpixel_ids": ";".join(map(str, selected_ids)),
                    "area_changed_pct": f"{area_changed_pct:.6f}",
                    "side_by_side_path": files_out.get("side_by_side", ""),
                    "before_overlay_path": files_out.get("before_overlay", ""),
                    "after_overlay_path": files_out.get("after_overlay", ""),
                }
            )

    def generate_counterfactual(
        self,
        image_path: str,
        perturbation_type: str = "mask",
        target_detection_idx: int = 0,
        save_path: Optional[str] = None,
        csv_dir: Optional[str] = None,
        save_overlays: bool = False,
    ) -> Dict:
        """
        Generate counterfactual explanation for a single image.
        
        Args:
            image_path: Path to input image
            perturbation_type: Type of perturbation ('mask', 'blur', 'noise')
            target_detection_idx: Index of target detection to perturb
            save_path: Path to save visualization
            csv_dir: Directory to save CSV results
            save_overlays: Whether to save overlay visualizations
            
        Returns:
            Dictionary with results
        """
        try:
            image = self.load_image(image_path)
            logger.info(f"Loaded image: {image.shape}")

            original_detections = self.model.predict(image)
            logger.info(f"Detections found: {len(original_detections)}")
            for i, det in enumerate(original_detections):
                disp = det.get("class_name", det.get("class_id"))
                logger.info(f"  {i}: {disp} conf={det['confidence']:.3f} bbox={det['bbox']}")

            if not original_detections:
                return {
                    "success": False,
                    "message": "No detections found",
                    "all_detections": [],
                }

            target_detection = self._select_target_detection(
                original_detections, target_detection_idx
            )
            if target_detection is None:
                return {
                    "success": False,
                    "message": "No suitable target detection",
                    "all_detections": original_detections,
                }

            disp_target = target_detection.get(
                "class_name", target_detection.get("class_id")
            )
            logger.info(f"Targeting: {disp_target} conf={target_detection['confidence']:.3f}")

            perturbed_image, selected_superpixels = self.find_minimal_perturbation(
                image, target_detection, perturbation_type
            )

            perturbed_detections = self.model.predict(perturbed_image)
            target_conf_after = self.get_matching_detection_confidence(
                perturbed_detections, target_detection
            )
            flip_successful = target_conf_after < self.confidence_threshold

            logger.info("Results:")
            logger.info(f"  Original confidence: {target_detection['confidence']:.3f}")
            logger.info(f"  Final confidence:    {target_conf_after:.3f}")
            logger.info(f"  Flip successful:     {flip_successful}")
            logger.info(f"  Superpixels used:    {len(selected_superpixels)}")

            img_root = os.path.splitext(os.path.basename(image_path))[0]

            if save_path:
                side_path = save_path
                base_dir = os.path.dirname(save_path)
                os.makedirs(base_dir or ".", exist_ok=True)
                stem = os.path.join(base_dir, f"{img_root}_counterfactual")
            else:
                out_dir = os.path.dirname(image_path) or "."
                os.makedirs(out_dir, exist_ok=True)
                stem = os.path.join(out_dir, f"{img_root}_counterfactual")
                side_path = f"{stem}_side_by_side.png"

            self.visualize_results(
                original_image=image,
                perturbed_image=perturbed_image,
                original_detections=original_detections,
                perturbed_detections=perturbed_detections,
                target_detection=target_detection,
                save_path=side_path,
                selected_superpixel_ids=selected_superpixels if save_overlays else None,
                save_overlays=save_overlays,
            )

            superpixels = self.superpixel_gen.generate(image)
            mask = self.create_superpixel_mask(superpixels, selected_superpixels)
            area_changed_pct = float(mask.mean() * 100.0)

            files_out = {"side_by_side": side_path}
            if save_overlays:
                files_out["before_overlay"] = f"{stem}_before_overlay.png"
                files_out["after_overlay"] = f"{stem}_after_overlay.png"

            csv_folder = (
                csv_dir if csv_dir is not None else os.path.dirname(side_path) or "."
            )
            os.makedirs(csv_folder, exist_ok=True)
            results_csv = os.path.join(csv_folder, f"{img_root}_results.csv")

            self._write_results_csv(
                csv_path=results_csv,
                image_path=image_path,
                image_shape=image.shape,
                detections_found=len(original_detections),
                target_bbox=target_detection["bbox"],
                original_conf=target_detection["confidence"],
                final_conf=target_conf_after,
                flip_successful=flip_successful,
                superpixels_used=len(selected_superpixels),
                selected_ids=selected_superpixels,
                perturbation_type=perturbation_type,
                area_changed_pct=area_changed_pct,
                files_out=files_out,
                iou_disappear_threshold=0.2,
            )

            return {
                "success": True,
                "flip_successful": flip_successful,
                "original_confidence": target_detection["confidence"],
                "final_confidence": target_conf_after,
                "superpixels_used": len(selected_superpixels),
                "selected_superpixel_ids": selected_superpixels,
                "perturbation_type": perturbation_type,
                "original_detections": len(original_detections),
                "final_detections": len(perturbed_detections),
                "all_detections": original_detections,
                "side_by_side_path": files_out["side_by_side"],
                "results_csv": results_csv,
                "area_changed_pct": area_changed_pct,
            }
            
        except Exception as e:
            logger.error(f"Error generating counterfactual: {e}")
            return {
                "success": False,
                "message": str(e),
                "all_detections": [],
            }
