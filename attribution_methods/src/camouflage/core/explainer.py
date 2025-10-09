import numpy as np
import cv2
import torch
from PIL import Image

from .model_adapters import FasterRCNNAdapter
from .strategies import (
    PerInstanceGradCAMStrategy,
    LIMEStrategy,
)
from ..utils.image_loader import load_image
from ..utils.visualization import plot_explanation, draw_annotations


class Explainer:
    """The main user-facing class for generating model explanations for object detection."""

    _strategy_map = {
        "per_instance_gradcam": PerInstanceGradCAMStrategy,
        "lime": LIMEStrategy,
    }

    def __init__(
        self,
        model_path: str,
        device: str,
        model_definition,
        model_adapter: str = None,
        **adapter_kwargs,
    ):
        """
        Initializes the Explainer for a Faster R-CNN model.
        """
        if model_adapter is not None and model_adapter != "faster_rcnn":
            print(
                f"Warning: This explainer is configured for 'faster_rcnn'. "
                f"The provided adapter '{model_adapter}' will be ignored."
            )

        self.task = "detection"
        self.device = device
        self.adapter = FasterRCNNAdapter(
            model_path,
            device=self.device,
            model_definition=model_definition,
            **adapter_kwargs,
        )
        self.strategy = None

    def set_strategy(self, method: str, **kwargs):
        """Sets and configures the explanation strategy."""
        if method not in self._strategy_map:
            raise ValueError(
                f"Method '{method}' not supported. Available methods: {list(self._strategy_map.keys())}"
            )
        self.strategy = self._strategy_map[method](
            self.adapter, device=self.device, **kwargs
        )

    def run(
        self,
        source: str,
        source_type: str = "local",
        target_class_id: int = None,
        save_path: str = None,
        s3_bucket: str = None,
        return_data: bool = False,
        conf_threshold: float = 0.5,
        enhanced_viz: bool = True,
        **kwargs,
    ):
        """Runs the selected explanation method on a source image."""
        if self.strategy is None:
            raise RuntimeError(
                "Please set a strategy using set_strategy() before running."
            )

        image_pil, _ = load_image(source, source_type)
        image_np = np.array(image_pil)

        results = self.adapter.predict(image_pil, conf=0.01, verbose=False)
        detections = results[0] if isinstance(results, list) else results

        def _save_result_with_message(message: str):
            if save_path:
                output_image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    output_image_bgr,
                    message,
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imwrite(save_path, output_image_bgr)
                print(f"    Informative image saved to {save_path}")

        if detections.boxes is None or len(detections.boxes.conf) == 0:
            message = "No objects detected"
            print(f"    {message}. Skipping explanation.")
            _save_result_with_message(message)
            return None

        strategy_output = self.strategy.explain(
            image_pil,
            image_np,
            results=detections,
            target_class_id=target_class_id,
            conf_threshold=conf_threshold,
            **kwargs,
        )

        if len(strategy_output) == 3:
            explanation_map, overlay_img, strategy_kwargs = strategy_output
        else:
            explanation_map, overlay_img = strategy_output
            strategy_kwargs = {}

        if explanation_map is None and overlay_img is None:
            class_name = "N/A"
            if target_class_id is not None and self.adapter.get_class_names():
                class_name = self.adapter.get_class_names().get(
                    target_class_id, f"ID {target_class_id}"
                )
            _save_result_with_message(
                f"Explanation Skipped/Failed for class: {class_name}"
            )
            return None

        title_class_name, title_confidence, top_box = "N/A", None, None
        all_detections = strategy_kwargs.get("all_valid_detections")
        if all_detections:
            class_names = self.adapter.get_class_names()
            detected_cls_ids = {det["label"] for det in all_detections}
            unique_class_names = [
                class_names.get(cid, f"Class_{cid}") for cid in detected_cls_ids
            ]
            title_class_name = (
                " & ".join(sorted(unique_class_names))
                if len(unique_class_names) <= 2
                else f"{len(all_detections)} Detections"
            )
            title_confidence = max(det["confidence"] for det in all_detections)
            top_detection = max(all_detections, key=lambda x: x["confidence"])
            if isinstance(top_detection["box"], torch.Tensor):
                top_box = top_detection["box"].cpu().numpy()
            else:
                top_box = top_detection["box"]
        elif detections.boxes is not None and len(detections.boxes.conf) > 0:
            top_idx = detections.boxes.conf.argmax()
            top_box = detections.boxes.xyxy[top_idx].cpu().numpy()
            title_confidence = float(detections.boxes.conf[top_idx])
            title_class_name = self.adapter.get_class_names()[
                int(detections.boxes.cls[top_idx])
            ]

        prediction_img = self._create_enhanced_prediction_image(
            image_np, results, conf_threshold
        )

        if return_data:
            return {
                "explanation_map": explanation_map,
                "overlay_img": overlay_img,
                "prediction_img": prediction_img,
                "strategy_kwargs": strategy_kwargs,
            }
        else:
            method_name = self.strategy.__class__.__name__.replace("Strategy", "")
            if hasattr(self.strategy, "cam_method_name"):
                method_name = self.strategy.cam_method_name
            plot_explanation(
                original_img=image_np,
                explanation_map=explanation_map,
                overlay_img=overlay_img,
                method_name=method_name,
                box=top_box,
                class_name=title_class_name,
                confidence=title_confidence,
                save_path=save_path,
                enhanced=enhanced_viz,
                results=results,
                adapter=self.adapter,
                conf_threshold=conf_threshold,
                **strategy_kwargs,
            )

    def _create_enhanced_prediction_image(
        self, image_np: np.ndarray, results, conf_threshold: float
    ) -> np.ndarray:
        """
        Creates the 'Original Detection' panel by drawing all valid annotations
        onto a copy of the original image.
        """
        detections_to_draw = []
        detections = results[0] if isinstance(results, list) else results
        if detections.boxes is not None:
            for i in range(len(detections.boxes.conf)):
                if detections.boxes.conf[i] >= conf_threshold:
                    det_data = {
                        "box": detections.boxes.xyxy[i],
                        "confidence": float(detections.boxes.conf[i]),
                        "label": int(detections.boxes.cls[i]),
                    }
                    detections_to_draw.append(det_data)
        if detections_to_draw:
            font_scale = 0.5
            annotated_image = draw_annotations(
                image_np,
                detections_to_draw,
                self.adapter,
                font_scale,
                for_overlay=False,
            )
            return annotated_image
        return image_np.copy()
