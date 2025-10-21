"""
Model wrapper classes for object detection models.

This module provides wrappers for different object detection models including
YOLO and Faster R-CNN, with a common interface for counterfactual generation.
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import functional as F

# Handle API differences across torchvision versions for FastRCNNPredictor
try:
    from torchvision.models.detection import FastRCNNPredictor  # old path
except ImportError:
    try:
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor  # alt path
    except ImportError:
        # Final fallback: define a minimal predictor compatible with torchvision heads
        class FastRCNNPredictor(nn.Module):
            def __init__(self, in_channels: int, num_classes: int):
                super().__init__()
                self.cls_score = nn.Linear(in_channels, num_classes)
                self.bbox_pred = nn.Linear(in_channels, num_classes * 4)

            def forward(self, x):
                if x.dim() == 4:
                    x = torch.flatten(x, 1)
                scores = self.cls_score(x)
                bbox_deltas = self.bbox_pred(x)
                return scores, bbox_deltas

logger = logging.getLogger(__name__)


class ModelWrapper(ABC):
    """Abstract base class for object detection models"""

    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backend = None  # 'u8', 'v5', or 'raw'

    @abstractmethod
    def load_model(self):
        """Load the model from the specified path."""
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> List[Dict]:
        """
        Returns a list of dicts:
        [{
            'bbox':[x1,y1,x2,y2],
            'confidence': float,
            'class_id': int,
            'class_name': str   # optional, for display
        }, ...]
        """
        pass

    def get_names(self):
        """Get class names from the model."""
        names = getattr(self.model, "names", None)
        if names is None:
            return None
        if isinstance(names, dict):
            return names
        if isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
        return None

    def decode_name(self, class_idx: int) -> str:
        """Decode class index to class name."""
        names = self.get_names()
        if isinstance(names, dict):
            return names.get(class_idx, str(class_idx))
        return str(class_idx)


class YOLOWrapper(ModelWrapper):
    """YOLO wrapper supporting Ultralytics v8/v9, YOLOv5 hub, and raw torch models."""

    def load_model(self):
        """Load YOLO model with fallback support for different backends."""
        # Try Ultralytics v8/v9
        try:
            from ultralytics import YOLO as U8YOLO
            self.model = U8YOLO(self.model_path)
            self.model.to(self.device)
            self.backend = "u8"
            logger.info("Loaded YOLO model using Ultralytics v8/v9")
            return
        except ImportError:
            logger.warning("Ultralytics not available, trying YOLOv5 hub")
        except Exception as e:
            logger.warning(f"Failed to load with Ultralytics: {e}")

        # Try YOLOv5 hub
        try:
            self.model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=self.model_path,
                trust_repo=True,
                force_reload=False,
            )
            self.model.to(self.device).eval()
            self.backend = "v5"
            logger.info("Loaded YOLO model using YOLOv5 hub")
            return
        except Exception as e:
            logger.warning(f"Failed to load with YOLOv5 hub: {e}")

        # Fallback: generic torch model (expects torchvision-style outputs)
        try:
            ckpt = torch.load(self.model_path, map_location=self.device)
            if isinstance(ckpt, dict) and "model" in ckpt:
                self.model = ckpt["model"]
            else:
                self.model = ckpt
            if hasattr(self.model, "to"):
                self.model.to(self.device)
            if hasattr(self.model, "eval"):
                self.model.eval()
            self.backend = "raw"
            logger.info("Loaded YOLO model as raw torch model")
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from {self.model_path}: {e}")

    def _results_names(self, results):
        """Try to read names from results (ultralytics often attaches names here)."""
        try:
            return getattr(results[0], "names", None)
        except Exception:
            return None

    def predict(self, image: np.ndarray) -> List[Dict]:
        """Use official inference paths to get decoded boxes with NMS."""
        # Ensure uint8 RGB HWC
        if image.dtype != np.uint8:
            if float(image.max()) <= 1.0:
                img = (np.clip(image, 0, 1) * 255).astype(np.uint8)
            else:
                img = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img = image

        detections: List[Dict] = []

        if self.backend == "u8":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            results = self.model.predict(
                source=img,
                conf=self.confidence_threshold,
                verbose=False,
                device=dev,
            )
            # Try to get names from model or results
            names = self.get_names() or self._results_names(results)
            if isinstance(names, list):
                names = {i: n for i, n in enumerate(names)}

            for r in results:
                boxes_obj = getattr(r, "boxes", None)
                if boxes_obj is None:
                    continue
                xyxy = boxes_obj.xyxy.detach().cpu().numpy()
                confs = boxes_obj.conf.detach().cpu().numpy()
                clss = boxes_obj.cls.detach().cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                    detections.append(
                        {
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "confidence": float(c),
                            "class_id": int(k),
                            "class_name": (
                                names.get(int(k), str(int(k)))
                                if isinstance(names, dict)
                                else str(int(k))
                            ),
                        }
                    )
            return detections

        if self.backend == "v5":
            results = self.model(img)
            names = self.get_names()
            if hasattr(results, "xyxy") and len(results.xyxy) > 0:
                preds = results.xyxy[0].detach().cpu().numpy()
                for x1, y1, x2, y2, conf, cls_idx in preds:
                    if conf >= self.confidence_threshold:
                        k = int(cls_idx)
                        detections.append(
                            {
                                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                                "confidence": float(conf),
                                "class_id": k,
                                "class_name": (
                                    names.get(k, str(k))
                                    if isinstance(names, dict)
                                    else str(k)
                                ),
                            }
                        )
            return detections

        # Fallback: assume torchvision detection dicts
        with torch.no_grad():
            tensor = (
                torch.from_numpy(img.transpose(2, 0, 1))
                .float()
                .unsqueeze(0)
                .to(self.device)
                / 255.0
            )
            out = self.model(tensor)
        boxes = out[0]["boxes"].detach().cpu().numpy()
        scores = out[0]["scores"].detach().cpu().numpy()
        labels = out[0]["labels"].detach().cpu().numpy()
        for b, s, k in zip(boxes, scores, labels):
            if s >= self.confidence_threshold:
                k = int(k)
                detections.append(
                    {
                        "bbox": [int(x) for x in b],
                        "confidence": float(s),
                        "class_id": k,
                        "class_name": self.decode_name(k),
                    }
                )
        return detections


class FasterRCNNWrapper(ModelWrapper):
    """Faster R-CNN model wrapper that mirrors the behavior of the reference script."""

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        label_map: Optional[Dict[int, str]] = None,
        num_classes: Optional[int] = None,
        get_model_fn=None,
        force_cpu: bool = True,  # script used CPU; set False if you want CUDA when available
    ):
        super().__init__(model_path, confidence_threshold)
        self.label_map = label_map or {}
        self.num_classes = num_classes
        self.get_model_fn = get_model_fn
        self.force_cpu = force_cpu

        # match the script's device behavior by default
        if self.force_cpu:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.get_model_fn is None:
            raise ValueError(
                "get_model_fn must be provided to mirror the script behavior."
            )

    def load_model(self):
        """Load Faster R-CNN model from checkpoint."""
        try:
            logger.info("Loading FasterRCNN checkpoint...")
            checkpoint = torch.load(self.model_path, map_location=self.device)
            logger.info(f"Checkpoint loaded. Keys: {list(checkpoint.keys())}")

            if "model_state_dict" not in checkpoint:
                raise ValueError(
                    f"Expected 'model_state_dict' in checkpoint. Found keys: {list(checkpoint.keys())}"
                )

            state_dict = checkpoint["model_state_dict"]
            logger.info("Extracted model_state_dict from checkpoint")

            # Infer num_classes from the checkpoint if not provided.
            if self.num_classes is None:
                cls_key = "roi_heads.box_predictor.cls_score.weight"
                if cls_key in state_dict:
                    self.num_classes = state_dict[cls_key].shape[0]
                    logger.info(f"Detected num_classes={self.num_classes} from checkpoint")
                else:
                    raise ValueError(
                        f"Could not find {cls_key} to infer num_classes. Pass num_classes explicitly."
                    )

            # Build the exact same model as the script
            self.model = self.get_model_fn(self.num_classes)
            logger.info("Created FasterRCNN model via get_model_fn")

            # Load weights (strict=True by default, like the script)
            self.model.load_state_dict(state_dict)
            logger.info("Loaded state_dict into model")

            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model ready on {self.device}")

        except Exception as e:
            logger.error(f"Error loading Faster R-CNN model: {e}")
            raise

    def predict(self, image: np.ndarray) -> List[Dict]:
        """Predict objects in the image using Faster R-CNN."""
        try:
            # Validate input format (script used PIL->tensor; we accept HWC numpy)
            if len(image.shape) != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected HWC RGB image, got shape {image.shape}")

            # Match script: convert to uint8 then PIL then F.to_tensor
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = np.clip(image, 0, 255).astype(np.uint8)

            pil_image = Image.fromarray(image).convert("RGB")
            image_tensor = F.to_tensor(pil_image).to(self.device)

            with torch.no_grad():
                preds = self.model([image_tensor])

            if not preds:
                return []

            pred = preds[0]
            boxes = pred["boxes"]
            scores = pred["scores"]
            labels = pred["labels"]

            detections = []
            for i in range(len(boxes)):
                score = scores[i].item()
                if score >= self.confidence_threshold:  # same gating as script's draw step
                    x1, y1, x2, y2 = boxes[i].detach().cpu().numpy().astype(int)
                    class_id = labels[i].item()
                    detections.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "confidence": float(score),
                            "class_id": class_id,
                            "class_name": self.label_map.get(class_id, str(class_id)),
                        }
                    )

            # No extra NMS here. Torchvision already applied NMS internally.
            return detections

        except Exception as e:
            logger.error(f"Error during Faster R-CNN prediction: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
