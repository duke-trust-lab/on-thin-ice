from abc import ABC, abstractmethod
import time
import numpy as np
from PIL import Image
from tqdm import tqdm
from tqdm.auto import tqdm
import torch
import torchvision
from torchvision import transforms
import cv2
from sklearn.linear_model import Ridge
from typing import List, Optional
from ultralytics import YOLO
from ultralytics.engine.results import Results
from pytorch_grad_cam import LayerCAM, HiResCAM
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget
from lime import lime_image
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic
import torch.nn.functional as F
from skimage import color
from skimage import filters
import traceback
from ultralytics.utils import nms
from ultralytics.utils.nms import non_max_suppression
from skimage.segmentation import mark_boundaries
from skimage.color import rgb2lab
from scipy.ndimage import distance_transform_edt, gaussian_filter


class ExplanationStrategy(ABC):
    """Abstract base class for an explanation strategy.

    Defines the interface for all explanation methods like GradCAM, LIME, etc.
    """

    def __init__(self, model_adapter, device: str, **kwargs):
        """Initializes the strategy.

        Args:
            model_adapter (ModelAdapter): An adapter for the model to be explained.
            device (str): The device the model is on.
        """
        self.model_adapter = model_adapter
        self.model = model_adapter.get_model()
        self.device = device

    @abstractmethod
    def explain(self, image_pil, image_np, results, **kwargs):
        """Generates the explanation. Must be implemented by subclasses.

        Args:
            image_pil (PIL.Image.Image): The input image as a PIL object.
            image_np (np.ndarray): The input image as a NumPy array (RGB).
            results: The prediction results from the model for the input image.
            **kwargs: Strategy-specific arguments.

        Returns:
            tuple[np.ndarray, np.ndarray]: A tuple containing the raw
            explanation map and the overlay image.
        """
        pass


class LIMEStrategy:
    """LIME Strategy with segmentation, filtering, and multi-instance support."""

    def __init__(
        self,
        adapter,
        device="cpu",
        n_segments=100,
        num_samples=200,
        batch_size=32,
        cache_predictions=True,
        black_threshold=15,
        min_segment_size=30,
        compactness=20,
        sigma=1.0,
        min_iou_threshold=0.1,
        instance_weight_mode="confidence",
        spatial_focus=1.0,
        exclude_black_segments=True,
        **kwargs,
    ):
        self.adapter = adapter
        self.device = device
        self.n_segments = n_segments
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.cache_predictions = cache_predictions
        self.black_threshold = black_threshold
        self.min_segment_size = min_segment_size
        self.compactness = compactness
        self.sigma = sigma
        self.min_iou_threshold = min_iou_threshold
        self.instance_weight_mode = instance_weight_mode
        self.spatial_focus = spatial_focus
        self.exclude_black_segments = exclude_black_segments
        self.explainer = lime_image.LimeImageExplainer(random_state=42)

    def _create_segments(self, image_np):
        """Creates superpixels using the LAB color space."""
        if len(image_np.shape) == 3 and image_np.shape[2] == 3:
            lab_image = color.rgb2lab(image_np)
            segments = slic(
                lab_image,
                n_segments=self.n_segments,
                compactness=self.compactness,
                sigma=self.sigma,
                start_label=1,
                enforce_connectivity=True,
                max_num_iter=15,
                convert2lab=False,
            )
        else:
            segments = slic(
                image_np,
                n_segments=self.n_segments,
                compactness=self.compactness,
                sigma=self.sigma,
                start_label=1,
            )
        return segments

    def _improved_segmentation(self, image_np):
        """Segmentation using multiple criteria and post-processing."""
        from skimage.color import rgb2lab

        if len(image_np.shape) == 3:
            lab_image = rgb2lab(image_np)
        else:
            lab_image = image_np

        segments = slic(
            lab_image,
            n_segments=self.n_segments,
            compactness=self.compactness,
            sigma=self.sigma,
            start_label=1,
            enforce_connectivity=True,
            max_num_iter=30,
            slic_zero=True,
        )

        return segments

    def _identify_black_segments(self, image_np, segments):
        """Black segment detection with stricter criteria."""
        unique_segments = np.unique(segments)
        black_segments = set()

        for segment_id in unique_segments:
            if segment_id == 0:
                continue
            mask = segments == segment_id
            segment_size = np.sum(mask)
            if segment_size < self.min_segment_size:
                black_segments.add(segment_id)
                continue
            segment_pixels = image_np[mask]
            if len(segment_pixels.shape) == 2:
                pixel_values = segment_pixels.flatten()
            else:
                pixel_values = segment_pixels.reshape(-1, segment_pixels.shape[-1])
                mean_per_channel = np.mean(pixel_values, axis=0)
                max_per_channel = np.max(pixel_values, axis=0)
            if len(segment_pixels.shape) == 2:
                mean_intensity = np.mean(pixel_values)
                max_intensity = np.max(pixel_values)
                std_intensity = np.std(pixel_values)
                is_black = (
                    (max_intensity < 10)
                    or (mean_intensity < 20 and std_intensity < 15)
                    or (mean_intensity < 30 and segment_size > 1000)
                )
            else:
                all_channels_dark = np.all(max_per_channel < 15)
                mean_intensity = np.mean(mean_per_channel)
                max_intensity = np.max(max_per_channel)
                color_variation = np.std(mean_per_channel)
                is_black = (
                    all_channels_dark
                    or (max_intensity < 20)
                    or (mean_intensity < 25 and color_variation < 8)
                    or (
                        mean_intensity < 35
                        and segment_size > 1500
                        and color_variation < 12
                    )
                )
            if is_black:
                black_segments.add(segment_id)
        return black_segments

    def _get_target_instances(self, results, target_class_id, conf_threshold=0.5):
        """Get all instances of the target class meeting a confidence threshold."""
        if results.boxes is None or len(results.boxes.conf) == 0:
            return []
        high_conf_mask = results.boxes.conf >= conf_threshold
        if target_class_id is not None:
            class_mask = results.boxes.cls == target_class_id
            valid_mask = high_conf_mask & class_mask
        else:
            valid_mask = high_conf_mask
        if not valid_mask.any():
            return []
        valid_indices = torch.where(valid_mask)[0]
        instances = []
        for idx in valid_indices:
            box = results.boxes.xyxy[idx].cpu().numpy()
            conf = float(results.boxes.conf[idx])
            class_id = int(results.boxes.cls[idx])
            area = (box[2] - box[0]) * (box[3] - box[1])
            instances.append(
                {
                    "idx": int(idx),
                    "box": box,
                    "confidence": conf,
                    "class_id": class_id,
                    "area": area,
                }
            )
        if self.instance_weight_mode == "confidence":
            total_conf = sum(inst["confidence"] for inst in instances)
            for inst in instances:
                inst["weight"] = (
                    inst["confidence"] / total_conf
                    if total_conf > 0
                    else 1.0 / len(instances)
                )
        elif self.instance_weight_mode == "area":
            total_area = sum(inst["area"] for inst in instances)
            for inst in instances:
                inst["weight"] = (
                    inst["area"] / total_area
                    if total_area > 0
                    else 1.0 / len(instances)
                )
        else:
            weight = 1.0 / len(instances)
            for inst in instances:
                inst["weight"] = weight
        return instances

    def _prediction_function_multi_instance(
        self, images, target_instances, progress_bar=None
    ):
        """Prediction function that handles multiple target instances."""
        predictions = []
        for i in range(0, len(images), self.batch_size):
            batch_end = min(i + self.batch_size, len(images))
            batch_images = images[i:batch_end]
            batch_predictions = []
            for img in batch_images:
                try:
                    if img.dtype != np.uint8:
                        img = (
                            (img * 255).astype(np.uint8)
                            if img.max() <= 1.0
                            else img.astype(np.uint8)
                        )
                    pil_img = Image.fromarray(img)
                    pred_results = self.adapter.predict(pil_img)
                    combined_score = self._calculate_multi_instance_score(
                        pred_results, target_instances
                    )
                    num_classes = len(self.adapter.get_class_names())
                    if num_classes == 0:
                        num_classes = 2
                    class_probs = np.zeros(num_classes)
                    if combined_score > 0:
                        primary_class_id = target_instances[0]["class_id"]
                        class_probs[primary_class_id] = combined_score
                        remaining_prob = 1.0 - combined_score
                        other_classes = num_classes - 1
                        if other_classes > 0:
                            class_probs += remaining_prob / num_classes
                            class_probs[primary_class_id] = combined_score
                    else:
                        class_probs.fill(1.0 / num_classes)
                    batch_predictions.append(class_probs)
                    if progress_bar:
                        progress_bar.update(1)
                except Exception as e:
                    print(f"    ... Warning: Prediction failed: {str(e)}")
                    num_classes = len(self.adapter.get_class_names())
                    if num_classes == 0:
                        num_classes = 2
                    default_probs = np.zeros(num_classes)
                    default_probs.fill(1.0 / num_classes)
                    batch_predictions.append(default_probs)
                    if progress_bar:
                        progress_bar.update(1)
            predictions.extend(batch_predictions)
        return np.array(predictions)

    def _calculate_multi_instance_score(self, pred_results, target_instances):
        """Calculate combined target score for multiple instances."""
        if pred_results.boxes is None or len(pred_results.boxes.conf) == 0:
            return 0.0
        instance_scores = []
        for target_inst in target_instances:
            target_class_id = target_inst["class_id"]
            target_box = target_inst["box"]
            target_weight = target_inst["weight"]
            class_matches = pred_results.boxes.cls == target_class_id
            if class_matches.any():
                target_boxes = pred_results.boxes.xyxy[class_matches]
                target_confs = pred_results.boxes.conf[class_matches]
                best_score = 0.0
                for box, conf in zip(target_boxes, target_confs):
                    iou = self._calculate_iou(box.cpu().numpy(), target_box)
                    if iou > self.min_iou_threshold:
                        spatial_weight = 0.7 + 0.3 * iou
                        confidence_bonus = min(float(conf), 0.95)
                        weighted_score = confidence_bonus * spatial_weight
                        best_score = max(best_score, weighted_score)
                instance_score = best_score * target_weight
                instance_scores.append(instance_score)
            else:
                instance_scores.append(0.0)
        combined_score = sum(instance_scores)
        return min(combined_score, 1.0)

    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box1[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    def _create_multi_instance_explanation_map(
        self,
        image_np,
        lime_explanation,
        target_instances,
        segments,
        black_segments,
        spatial_focus=1.0,
    ):
        """Create explanation map combining contributions from all target instances."""
        explanation_map = np.zeros(image_np.shape[:2])
        h, w = image_np.shape[:2]
        for target_inst in target_instances:
            target_box = target_inst["box"]
            target_weight = target_inst["weight"]
            target_x1, target_y1, target_x2, target_y2 = target_box.astype(int)
            target_center_x = (target_x1 + target_x2) // 2
            target_center_y = (target_y1 + target_y2) // 2
            y_coords, x_coords = np.ogrid[:h, :w]
            dist_from_target = np.sqrt(
                (x_coords - target_center_x) ** 2 + (y_coords - target_center_y) ** 2
            )
            relevance_radius = max(target_x2 - target_x1, target_y2 - target_y1) * 2
            spatial_weight = np.exp(-dist_from_target / (relevance_radius / 3))
            instance_explanation_map = np.zeros(image_np.shape[:2])
            for segment_id, importance in lime_explanation:
                actual_segment_id = segment_id + 1 if segment_id >= 0 else segment_id
                if actual_segment_id in black_segments:
                    continue
                mask = segments == actual_segment_id
                if not np.any(mask):
                    continue
                detection_mask = np.zeros_like(mask)
                detection_mask[target_y1:target_y2, target_x1:target_x2] = True
                target_overlap = np.sum(mask & detection_mask)
                total_segment = np.sum(mask)
                if total_segment == 0:
                    continue
                overlap_ratio = target_overlap / total_segment
                original_overlap_weight = 0.3
                if overlap_ratio > 0.1:
                    original_overlap_weight = 1.0 + (overlap_ratio * 2.0)
                elif overlap_ratio > 0.01:
                    original_overlap_weight = 1.0 + (overlap_ratio * 1.0)
                original_distance_weight = 0.1
                segment_coords = np.where(mask)
                segment_center_y, segment_center_x = np.mean(
                    segment_coords[0]
                ), np.mean(segment_coords[1])
                segment_dist = np.sqrt(
                    (segment_center_x - target_center_x) ** 2
                    + (segment_center_y - target_center_y) ** 2
                )
                if segment_dist < relevance_radius:
                    original_distance_weight = 1.0 - (segment_dist / relevance_radius)
                overlap_weight = (original_overlap_weight * spatial_focus) + (
                    1.0 * (1.0 - spatial_focus)
                )
                distance_weight = (original_distance_weight * spatial_focus) + (
                    1.0 * (1.0 - spatial_focus)
                )
                final_importance = (
                    importance * overlap_weight * distance_weight * target_weight
                )
                if final_importance > 0:
                    final_pixel_weighting = (spatial_weight[mask] * spatial_focus) + (
                        1.0 * (1.0 - spatial_focus)
                    )
                    instance_explanation_map[mask] = np.maximum(
                        instance_explanation_map[mask],
                        final_importance * final_pixel_weighting,
                    )
            explanation_map = np.maximum(explanation_map, instance_explanation_map)
        return explanation_map

    def explain(
        self,
        image_pil,
        image_np,
        results=None,
        target_class_id=None,
        conf_threshold=0.5,
        spatial_focus=None,
        **kwargs,
    ):
        """Generate LIME explanation for multiple instances."""
        try:
            print(
                f"    ... LIME using {self.num_samples} samples with {self.n_segments} segments"
            )
            print(f"    ... Processing in batches of {self.batch_size}")
            current_spatial_focus = (
                spatial_focus if spatial_focus is not None else self.spatial_focus
            )
            if spatial_focus is not None:
                print(
                    f"    ... Using spatial focus override: {current_spatial_focus:.2f}"
                )
            start_time = time.time()
            if results.boxes is None or len(results.boxes.conf) == 0:
                print("    ... No detections found for LIME analysis")
                return None, None
            target_instances = self._get_target_instances(
                results, target_class_id, conf_threshold
            )
            if not target_instances:
                if target_class_id is not None:
                    print(
                        f"    ... No instances of class ID {target_class_id} found above confidence threshold {conf_threshold}"
                    )
                else:
                    print(
                        f"    ... No detections above confidence threshold {conf_threshold}"
                    )
                return None, None
            print(
                f"    ... Found {len(target_instances)} target instance(s) for analysis"
            )
            print(f"    ... Instance weighting mode: {self.instance_weight_mode}")
            for i, inst in enumerate(target_instances):
                print(
                    f"    ... Instance {i+1}: conf={inst['confidence']:.3f}, weight={inst['weight']:.3f}"
                )
            primary_class_id = target_instances[0]["class_id"]
            print(f"    ... LIME analyzing class ID: {primary_class_id}")
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            print("    ... Generating improved superpixels and identifying regions...")
            segments = self._improved_segmentation(image_np)
            black_segments = set()
            if self.exclude_black_segments:
                print("    ... Identifying and excluding black/empty segments...")
                black_segments = self._identify_black_segments(image_np, segments)
                print(f"    ... Identified {len(black_segments)} segments to exclude.")
            else:
                print("    ... Black segment exclusion is turned OFF.")
            total_predictions = self.num_samples
            print(f"    ... Running {total_predictions} predictions...")
            with tqdm(
                total=total_predictions,
                desc="    LIME Progress",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                ncols=80,
            ) as pbar:

                def predict_fn(images):
                    return self._prediction_function_multi_instance(
                        images, target_instances, pbar
                    )

                explanation = self.explainer.explain_instance(
                    image_np,
                    predict_fn,
                    top_labels=1,
                    hide_color=0.5,
                    num_samples=self.num_samples,
                    segmentation_fn=lambda img: self._improved_segmentation(img),
                )
            print("    ... Processing explanation results...")
            lime_explanation = explanation.local_exp.get(primary_class_id, [])
            explanation_map = self._create_multi_instance_explanation_map(
                image_np,
                lime_explanation,
                target_instances,
                segments,
                black_segments,
                spatial_focus=current_spatial_focus,
            )
            explanation_threshold = (
                np.percentile(explanation_map[explanation_map > 0], 25)
                if np.any(explanation_map > 0)
                else 0
            )
            explanation_map = np.where(
                explanation_map > explanation_threshold, explanation_map, 0
            )
            if explanation_map.max() > 0:
                explanation_map = explanation_map / explanation_map.max()
            explanation_map = gaussian_filter(explanation_map, sigma=1.0)
            overlay_img = self._create_lime_overlay(image_np, explanation_map)
            elapsed_time = time.time() - start_time
            print(f"    ... LIME completed in {elapsed_time:.1f}s")
            return explanation_map, overlay_img
        except Exception as e:
            print(f"    ... LIME failed: {str(e)}")
            import traceback

            traceback.print_exc()
            return None, None

    def _create_lime_overlay(self, image_np, explanation_map):
        """Create LIME overlay visualization."""
        if not np.any(explanation_map > 0):
            return image_np.copy()
        explanation_values = explanation_map[explanation_map > 0]
        p95 = np.percentile(explanation_values, 95)
        p5 = np.percentile(explanation_values, 5)
        if p95 > p5:
            normalized_map = np.clip((explanation_map - p5) / (p95 - p5), 0, 1)
        else:
            normalized_map = explanation_map
        heatmap = cv2.applyColorMap(
            (normalized_map * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        mask = normalized_map > 0.05
        overlay = image_np.copy()
        if np.any(mask):
            overlay[mask] = cv2.addWeighted(image_np[mask], 0.6, heatmap[mask], 0.4, 0)
        return overlay

    def get_lime_visualization(
        self, image_np, results, target_class_id=None, num_features=5
    ):
        """Get LIME's built-in visualization."""
        try:
            if results.boxes is None or len(results.boxes.conf) == 0:
                return None
            target_instances = self._get_target_instances(results, target_class_id, 0.5)
            if not target_instances:
                return None
            primary_class_id = target_instances[0]["class_id"]
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            print(
                f"    ... Generating LIME visualization with top {num_features} features for {len(target_instances)} instance(s)..."
            )
            with tqdm(
                total=self.num_samples,
                desc="    LIME Viz Progress",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                ncols=80,
            ) as pbar:

                def predict_fn(images):
                    return self._prediction_function_multi_instance(
                        images, target_instances, pbar
                    )

                explanation = self.explainer.explain_instance(
                    image_np,
                    predict_fn,
                    top_labels=1,
                    hide_color=0.5,
                    num_samples=self.num_samples,
                    segmentation_fn=lambda img: self._improved_segmentation(img),
                )
            temp_img, mask = explanation.get_image_and_mask(
                primary_class_id,
                positive_only=True,
                num_features=num_features,
                hide_rest=False,
            )
            return temp_img
        except Exception as e:
            print(f"    ... LIME visualization failed: {str(e)}")
            return None


class CPUFasterRCNNBoxScoreTarget:
    """CPU-only target class for device consistency."""

    def __init__(self, labels, bounding_boxes, iou_threshold=0.5):
        self.labels = labels
        self.bounding_boxes = []
        for box in bounding_boxes:
            if hasattr(box, "device") and box.device.type != "cpu":
                self.bounding_boxes.append(box.detach().clone().to("cpu"))
            else:
                self.bounding_boxes.append(box)
        self.iou_threshold = iou_threshold

    def __call__(self, model_outputs):
        if (
            not model_outputs
            or "boxes" not in model_outputs
            or model_outputs["boxes"] is None
        ):
            return torch.tensor(0.0, device="cpu", requires_grad=True)

        if "scores" not in model_outputs or model_outputs["scores"] is None:
            return torch.tensor(0.0, device="cpu", requires_grad=True)

        if len(model_outputs["boxes"]) == 0:
            return torch.tensor(0.0, device="cpu", requires_grad=True)

        cpu_outputs = {}
        for key, value in model_outputs.items():
            if value is None:
                cpu_outputs[key] = value
            elif hasattr(value, "device") and value.device.type != "cpu":
                cpu_outputs[key] = value.detach().clone().to("cpu")
            else:
                cpu_outputs[key] = value

        output = torch.tensor(0.0, device="cpu", requires_grad=True)

        for box, label in zip(self.bounding_boxes, self.labels):
            if hasattr(box, "device") and box.device.type != "cpu":
                box = box.detach().clone().to("cpu")

            if box.dim() == 1:
                box = box.unsqueeze(0)

            try:
                boxes_tensor = cpu_outputs["boxes"]
                if boxes_tensor.dim() == 1:
                    boxes_tensor = boxes_tensor.unsqueeze(0)

                if box.shape[1] != boxes_tensor.shape[1]:
                    print(
                        f"Warning: Box shape mismatch - box: {box.shape}, boxes: {boxes_tensor.shape}"
                    )
                    continue

                ious = torchvision.ops.box_iou(box, boxes_tensor)

                if ious.numel() > 0:
                    index = torch.argmax(ious)
                    max_iou = ious[0, index].item()

                    if max_iou > self.iou_threshold:
                        score = cpu_outputs["scores"][index]
                        output = output + score

            except Exception as e:
                print(f"Warning: IoU computation failed: {e}")
                continue

        return output


class PerInstanceGradCAMStrategy(ExplanationStrategy):
    """
    Enhanced strategy that computes separate CAM for each detected object
    and combines them using different combination methods.
    """

    CAM_METHODS = {"layercam": LayerCAM, "hirescam": HiResCAM}

    COMBINATION_METHODS = {
        "additive": "Add all instance CAMs together",
        "max": "Take maximum activation across all instance CAMs",
        "weighted": "Weight CAMs by detection confidence",
        "separate": "Return individual CAMs (for debugging)",
    }

    def __init__(
        self,
        model_adapter,
        device: str,
        cam_method: str = "layercam",
        combination_method: str = "additive",
        **kwargs,
    ):
        super().__init__(model_adapter, device, **kwargs)
        self.cam_method_name = cam_method.lower()
        self.combination_method = combination_method.lower()

        target_layer_names = kwargs.get("target_layer_names")
        if not target_layer_names:
            raise ValueError("This strategy requires 'target_layer_names'.")
        self.target_layer_names = (
            [target_layer_names]
            if isinstance(target_layer_names, str)
            else target_layer_names
        )

    def explain(self, image_pil: Image.Image, image_np: np.ndarray, results, **kwargs):
        conf_threshold = kwargs.get("conf_threshold", 0.5)

        if hasattr(results, "boxes") and hasattr(results.boxes, "conf"):
            detections = results[0] if isinstance(results, list) else results.boxes
            if detections is None or len(detections.conf) == 0:
                return None, None

            valid_detections = []
            for i in range(len(detections.conf)):
                if detections.conf[i] >= conf_threshold:
                    box = detections.xyxy[i].detach().clone().to("cpu")
                    label = int(detections.cls[i])
                    conf = float(detections.conf[i])
                    valid_detections.append(
                        {"box": box, "label": label, "confidence": conf, "index": i}
                    )
        else:
            if not results or len(results) == 0:
                return None, None

            result = results[0] if isinstance(results, list) else results
            if (
                "boxes" not in result
                or "scores" not in result
                or "labels" not in result
            ):
                return None, None

            boxes = result["boxes"]
            scores = result["scores"]
            labels = result["labels"]

            if len(scores) == 0:
                return None, None

            valid_detections = []
            for i in range(len(scores)):
                if scores[i] >= conf_threshold:
                    box = boxes[i].detach().clone().to("cpu")
                    label = int(labels[i])
                    conf = float(scores[i])
                    valid_detections.append(
                        {"box": box, "label": label, "confidence": conf, "index": i}
                    )

        if not valid_detections:
            print("    ... No objects detected above threshold.")
            return None, None

        print(f"    ... Processing {len(valid_detections)} detected objects")

        original_device = next(self.model.parameters()).device
        self.model.to("cpu")
        self.model.train()

        try:
            target_layers = [
                self.model_adapter.get_target_layer_by_name(name)
                for name in self.target_layer_names
            ]

            preprocess = transforms.Compose([transforms.ToTensor()])
            input_tensor = preprocess(image_pil).unsqueeze(0).to("cpu")
            input_tensor.requires_grad_(True)

            cam_algorithm = self.CAM_METHODS[self.cam_method_name]

            individual_cams = []

            with torch.enable_grad():
                with cam_algorithm(
                    model=self.model, target_layers=target_layers
                ) as cam:
                    for i, detection in enumerate(valid_detections):
                        try:
                            target = CPUFasterRCNNBoxScoreTarget(
                                labels=[detection["label"]],
                                bounding_boxes=[detection["box"]],
                            )

                            instance_cam = cam(
                                input_tensor=input_tensor, targets=[target]
                            )

                            if instance_cam is not None and instance_cam.size > 0:
                                instance_cam = instance_cam[0, :]
                                individual_cams.append(
                                    {
                                        "cam": instance_cam,
                                        "detection": detection,
                                        "index": i,
                                    }
                                )
                                print(
                                    f"      ... CAM computed for detection {i+1}/{len(valid_detections)}"
                                )
                        except Exception as e:
                            print(f"      ... CAM failed for detection {i+1}: {e}")
                            continue

        except Exception as e:
            print(f"    ... CAM computation failed: {e}")
            individual_cams = []

        finally:
            self.model.to(original_device)
            self.model.eval()

        if not individual_cams:
            return None, None

        combined_cam = self._combine_cams(individual_cams, image_np.shape[:2])

        if combined_cam is None:
            return None, None

        cam_image = self._create_visualization(
            combined_cam, image_np, valid_detections, conf_threshold
        )

        return combined_cam, cam_image

    def _combine_cams(self, individual_cams, target_shape):
        """Combine individual CAMs using the specified combination method."""
        if not individual_cams:
            return None

        resized_cams = []
        confidences = []

        for cam_data in individual_cams:
            try:
                cam_resized = cv2.resize(
                    cam_data["cam"], (target_shape[1], target_shape[0])
                )
                resized_cams.append(cam_resized)
                confidences.append(cam_data["detection"]["confidence"])
            except Exception as e:
                print(f"Warning: Failed to resize CAM: {e}")
                continue

        if not resized_cams:
            return None

        if self.combination_method == "additive":
            combined = np.sum(resized_cams, axis=0)

        elif self.combination_method == "max":
            combined = np.maximum.reduce(resized_cams)

        elif self.combination_method == "weighted":
            weighted_cams = []
            total_weight = sum(confidences)

            if total_weight > 0:
                for cam, conf in zip(resized_cams, confidences):
                    weight = conf / total_weight
                    weighted_cams.append(cam * weight)
                combined = np.sum(weighted_cams, axis=0)
            else:
                combined = np.sum(resized_cams, axis=0)

        elif self.combination_method == "separate":
            combined = resized_cams[0]
            print(f"    ... Using separate mode - showing first detection only")

        else:
            combined = np.sum(resized_cams, axis=0)

        if combined.max() > combined.min():
            combined = (combined - combined.min()) / (combined.max() - combined.min())
        else:
            combined = np.zeros_like(combined)

        print(
            f"    ... Combined {len(individual_cams)} CAMs using '{self.combination_method}' method"
        )
        return combined

    def _create_visualization(
        self, combined_cam, image_np, valid_detections, conf_threshold
    ):
        """Create the final visualization with combined CAM and bounding boxes."""
        heatmap_normalized = cv2.normalize(
            combined_cam, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        heatmap_color = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

        cam_image = cv2.addWeighted(
            cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR), 0.6, heatmap_color, 0.4, 0
        )
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_BGR2RGB)

        for detection in valid_detections:
            box = detection["box"].cpu().numpy().astype(int)
            conf = detection["confidence"]
            cls_id = detection["label"]

            class_name = self.model_adapter.get_class_names().get(cls_id, "N/A")
            label = f"{class_name} {conf:.2f}"

            cv2.rectangle(
                cam_image, (box[0], box[1]), (box[2], box[3]), (255, 255, 255), 2
            )
            cv2.putText(
                cam_image,
                label,
                (box[0], box[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        return cam_image
