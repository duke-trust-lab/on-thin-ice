import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import ImageGrid
import numpy as np
import cv2
import torch
from typing import Optional, List, Dict

# Reusable color palette for consistency
COLORS = [
    (255, 56, 56),
    (255, 157, 151),
    (255, 112, 31),
    (255, 178, 29),
    (207, 210, 49),
    (72, 249, 10),
    (146, 204, 23),
    (61, 219, 134),
    (26, 147, 242),
    (38, 192, 243),
    (113, 108, 243),
    (168, 100, 243),
]


def create_custom_colormap():
    """Creates a custom colormap that's more interpretable for explanations."""
    colors = ["#000033", "#0066CC", "#00CCFF", "#00FF99", "#FFFF00", "#FF3300"]
    return LinearSegmentedColormap.from_list("explanation", colors, N=256)


def enhance_heatmap_visualization(
    explanation_map: np.ndarray, original_img: np.ndarray, method_name: str
) -> np.ndarray:
    """Creates an enhanced heatmap with better contrast and clarity."""
    if len(explanation_map.shape) > 2:
        explanation_map = explanation_map.mean(axis=2)
    explanation_map = cv2.GaussianBlur(explanation_map, (5, 5), 0)
    explanation_map_8bit = (explanation_map * 255).astype(np.uint8)
    explanation_map = cv2.equalizeHist(explanation_map_8bit) / 255.0
    if "gradcam" in method_name.lower() or "layercam" in method_name.lower():
        kernel = np.array([[-0.1, -0.1, -0.1], [-0.1, 1.8, -0.1], [-0.1, -0.1, -0.1]])
        explanation_map = cv2.filter2D(explanation_map, -1, kernel)
        explanation_map = np.clip(explanation_map, 0, 1)
    if explanation_map.max() > 0:
        explanation_map /= explanation_map.max()
    return explanation_map


def remove_original_boxes(image: np.ndarray) -> np.ndarray:
    """Remove original white/light colored bounding boxes from overlay images."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    kernel = np.ones((3, 3), np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
    result = cv2.inpaint(image, white_mask, 3, cv2.INPAINT_TELEA)
    return result


def rectangles_overlap(rect1, rect2):
    """Check if two rectangles overlap."""
    x1, y1, x2, y2 = rect1
    x3, y3, x4, y4 = rect2
    return not (x2 <= x3 or x4 <= x1 or y2 <= y3 or y4 <= y1)


def find_best_label_position_improved(
    box, label_width, label_height, img_width, img_height, occupied_regions
):
    """Finds the best non-overlapping position for a label."""
    padding, min_margin = 6, 5
    positions_to_try = [
        (
            max(min_margin, box[0]),
            max(min_margin, box[1] - label_height),
            min(img_width - min_margin, box[0] + label_width),
            max(min_margin, box[1]),
            max(min_margin + (label_height - 2 * padding), box[1] - padding),
        ),
        (
            max(min_margin, box[0]),
            min(img_height - min_margin - label_height, box[3]),
            min(img_width - min_margin, box[0] + label_width),
            min(img_height - min_margin, box[3] + label_height),
            min(
                img_height - min_margin - padding,
                box[3] + padding + (label_height - 2 * padding),
            ),
        ),
    ]
    for pos in positions_to_try:
        bg_left, bg_top, bg_right, bg_bottom, label_y = pos
        if (
            bg_left >= min_margin
            and bg_top >= min_margin
            and bg_right <= img_width - min_margin
            and bg_bottom <= img_height - min_margin
            and bg_right > bg_left + 10
            and bg_bottom > bg_top + 10
            and label_y >= min_margin + (label_height - 2 * padding)
            and label_y <= img_height - min_margin - padding
        ):
            if not any(
                rectangles_overlap((bg_left, bg_top, bg_right, bg_bottom), occupied)
                for occupied in occupied_regions
            ):
                return (bg_left, bg_top, bg_right, bg_bottom, label_y)
    return None


def draw_annotations(
    image_np: np.ndarray,
    detections: List[Dict],
    adapter,
    font_scale: float,
    for_overlay: bool,
) -> np.ndarray:
    """A unified function to draw annotations for boxes and masks."""
    annotated_image = image_np.copy()
    if for_overlay:
        annotated_image = remove_original_boxes(annotated_image)
    img_height, img_width = annotated_image.shape[:2]
    occupied_regions, font = [], cv2.FONT_HERSHEY_SIMPLEX
    font_thickness = max(1, int(font_scale * 2.5))
    padding = 6
    for det in detections:
        box_data = det["box"]
        box = (
            box_data.cpu().numpy().astype(int)
            if isinstance(box_data, torch.Tensor)
            else box_data.astype(int)
        )
        conf, cls_id = det["confidence"], det["label"]
        class_name = adapter.get_class_names().get(cls_id, f"Class_{cls_id}")
        label = f"{class_name} {conf:.2f}"
        color = COLORS[cls_id % len(COLORS)]
        if "mask" in det:
            mask_np = det["mask"]
            if isinstance(mask_np, torch.Tensor):
                mask_np = mask_np.cpu().numpy()
            mask_uint8 = mask_np.astype(np.uint8)
            mask_resized = cv2.resize(
                mask_uint8, (img_width, img_height), interpolation=cv2.INTER_NEAREST
            )
            mask_colored = np.zeros_like(annotated_image, dtype=np.uint8)
            mask_colored[mask_resized > 0] = color
            annotated_image = cv2.addWeighted(
                annotated_image, 1.0, mask_colored, 0.6, 0
            )
        (text_width, text_height), _ = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        label_height, label_width = text_height + 2 * padding, text_width + 2 * padding
        pos = find_best_label_position_improved(
            box, label_width, label_height, img_width, img_height, occupied_regions
        )
        if pos:
            bg_left, bg_top, bg_right, bg_bottom, label_y = pos
            text_x = bg_left + padding
            occupied_regions.append((bg_left, bg_top, bg_right, bg_bottom))
            cv2.rectangle(
                annotated_image,
                (box[0], box[1]),
                (box[2], box[3]),
                color,
                max(2, int(img_width / 800)),
            )
            cv2.rectangle(
                annotated_image, (bg_left, bg_top), (bg_right, bg_bottom), color, -1
            )
            text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
            cv2.putText(
                annotated_image,
                label,
                (text_x, label_y),
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )
    return annotated_image


def plot_explanation(
    original_img: np.ndarray,
    explanation_map: np.ndarray,
    overlay_img: np.ndarray,
    method_name: str,
    results,
    adapter,
    **kwargs,
):
    """Main plotting router."""
    plot_explanation_enhanced(
        original_img,
        explanation_map,
        overlay_img,
        method_name,
        results,
        adapter,
        **kwargs,
    )


def plot_explanation_enhanced(
    original_img: np.ndarray,
    explanation_map: np.ndarray,
    overlay_img: np.ndarray,
    method_name: str,
    results,
    adapter,
    **kwargs,
):
    """Unified visualization with equal panel sizes and a cleaner title."""
    plt.close("all")

    detections_obj = results[0] if isinstance(results, list) else results

    conf_threshold = kwargs.get("conf_threshold", 0.5)
    class_name = kwargs.get("class_name", "")
    confidence = kwargs.get("confidence", 0.0)
    save_path = kwargs.get("save_path")
    all_valid_detections = kwargs.get("all_valid_detections")
    font_scale = kwargs.get("font_scale", 0.5)

    detections_to_draw = []
    if all_valid_detections:
        detections_to_draw = all_valid_detections
    elif detections_obj and detections_obj.boxes:
        for i in range(len(detections_obj.boxes.conf)):
            if detections_obj.boxes.conf[i] >= conf_threshold:
                detections_to_draw.append(
                    {
                        "box": detections_obj.boxes.xyxy[i],
                        "confidence": float(detections_obj.boxes.conf[i]),
                        "label": int(detections_obj.boxes.cls[i]),
                    }
                )

    original_img_annotated = original_img.copy()
    overlay_img_annotated = overlay_img.copy()
    if detections_to_draw:
        original_img_annotated = draw_annotations(
            original_img, detections_to_draw, adapter, font_scale, for_overlay=False
        )
        overlay_img_annotated = draw_annotations(
            overlay_img, detections_to_draw, adapter, font_scale, for_overlay=True
        )

    h, w = original_img.shape[:2]
    aspect_ratio = w / h if h > 0 else 1
    fig_width = 20
    fig_height = max(8, (fig_width / (aspect_ratio * 3)) + 2.0)

    fig = plt.figure(figsize=(fig_width, fig_height))
    title_text = f"{method_name} Explanation: {class_name}"
    if (
        confidence is not None
        and "&" not in title_text
        and "Detections" not in title_text
    ):
        title_text += f" (Confidence: {confidence:.2f})"
    fig.suptitle(title_text, fontsize=18, fontweight="bold", y=0.97)

    enhanced_map = enhance_heatmap_visualization(
        explanation_map, original_img, method_name
    )
    custom_cmap = create_custom_colormap()

    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(1, 3),
        axes_pad=0.4,
        cbar_location="right",
        cbar_mode="single",
        cbar_size="5%",
        cbar_pad=0.15,
    )

    grid[0].imshow(original_img_annotated)
    grid[0].set_title("Original Detection", fontsize=14, fontweight="bold", pad=10)
    im = grid[1].imshow(enhanced_map, cmap=custom_cmap, vmin=0, vmax=1)
    grid[1].set_title("Explanation Heatmap", fontsize=14, fontweight="bold", pad=10)
    grid[2].imshow(overlay_img_annotated)
    grid[2].set_title("Explanation Overlay", fontsize=14, fontweight="bold", pad=10)

    for ax in grid:
        ax.axis("off")

    cbar = grid.cbar_axes[0].colorbar(im)
    cbar.set_label(
        "Importance Level", rotation=270, labelpad=20, fontsize=12, fontweight="bold"
    )
    cbar.set_ticks(np.linspace(0, 1, 5))
    cbar.set_ticklabels(["Low", "Low-Med", "Medium", "Med-High", "High"], fontsize=10)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
        print(f"   ... Enhanced explanation plot saved to {save_path}")
    plt.close(fig)
