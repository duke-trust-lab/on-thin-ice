import os
import glob
import torch
import torchvision
import time
import numpy as np
import json
import csv
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from camouflage import Explainer
from camouflage.utils.image_loader import load_image
from camouflage.utils.visualization import plot_explanation

MODEL_PATH = "models/object_detection/seal_frcnn_final.pth"
IMAGES_DIR = "test_images/all_seal_test"
GROUND_TRUTH_PATH = "ground_truth/seal/test.jsonl"
RESULTS_DIR = "final_result/seal_v1_isolated_metrics"
DEVICE = "cpu"
NUM_CLASSES = 2
CONFIDENCE_THRESHOLD = 0.5
ATTRIBUTION_THRESHOLD = 0.3
IOU_MATCH_THRESHOLD = 0.5

LAYER_CONFIGS = {
    "layer4_backbone": {
        "layers": "backbone.body.layer4",
        "description": "Final ResNet layer",
    }
}
CAM_METHODS = {
    "layercam": {"name": "LayerCAM"},
    "hirescam": {"name": "HiResCAM"},
}


def load_ground_truth(jsonl_path):
    """Loads ground truth annotations from a .jsonl file."""
    print(f"\nLoading ground truth from {jsonl_path}...")
    gt_data = {}
    try:
        with open(jsonl_path, "r") as f:
            for line in f:
                data = json.loads(line)
                base_name = os.path.basename(data["file_name"])
                for ann in data["annotations"]:
                    ann["box_tensor"] = torch.tensor(ann["box"]).unsqueeze(0)
                gt_data[base_name] = data["annotations"]
        print(f"Loaded annotations for {len(gt_data)} images.")
        return gt_data
    except Exception as e:
        print(f"ERROR: Failed to load or parse ground truth file: {e}")
        return None


def get_custom_faster_rcnn_model(num_classes, model_path, device):
    """Load and return the Faster R-CNN model."""
    print(f"\n{'='*20} Loading Model {'='*20}")
    try:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        model.to(device)
        model.eval()
        print(f"Model loaded successfully on device '{device}'")
        return model
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise


def print_test_summary():
    """Print a summary of what will be tested."""
    print(f"\n{'='*60}")
    print("ISOLATED ATTRIBUTION METRICS TESTING")
    print(f"{'='*60}")
    print(f"Images Directory: {IMAGES_DIR}")
    print(f"Ground Truths: {GROUND_TRUTH_PATH}")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Attribution Threshold: {ATTRIBUTION_THRESHOLD}")
    print(f"IoU Match Threshold: {IOU_MATCH_THRESHOLD}")
    print(f"\nCAM METHODS TO TEST: {', '.join(CAM_METHODS.keys())}")
    print(f"{'='*60}\n")


def match_gt_to_preds(gt_annotations, pred_boxes_obj, conf_threshold, iou_threshold):
    """Matches ground truth boxes to predicted boxes using IoU."""
    if pred_boxes_obj is None or len(pred_boxes_obj.conf) == 0:
        return []

    pred_boxes = pred_boxes_obj.xyxy
    pred_scores = pred_boxes_obj.conf
    matches = []
    used_pred_indices = set()

    for gt_ann in gt_annotations:
        gt_box = gt_ann["box_tensor"]
        best_iou = -1
        best_pred_idx = -1

        for i in range(len(pred_boxes)):
            if i in used_pred_indices or pred_scores[i] < conf_threshold:
                continue
            iou = box_iou(gt_box, pred_boxes[i].unsqueeze(0)).item()
            if iou > best_iou:
                best_iou = iou
                best_pred_idx = i

        if best_iou > iou_threshold:
            matches.append((gt_ann, best_pred_idx))
            used_pred_indices.add(best_pred_idx)
    return matches


def calculate_detailed_gt_metrics(raw_heatmap, gt_box, attr_threshold):
    """Calculates detailed metrics for a single ground truth box against its own heatmap."""
    attribution_mask = raw_heatmap > attr_threshold
    total_attribution_pixels = np.sum(attribution_mask)
    x1, y1, x2, y2 = map(int, gt_box)
    gt_box_area = (x2 - x1) * (y2 - y1)

    box_mask = np.zeros_like(raw_heatmap, dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    attribution_in_box = np.sum(attribution_mask & box_mask)
    ratio = (
        attribution_in_box / total_attribution_pixels
        if total_attribution_pixels > 0
        else 0
    )

    max_saliency_y, max_saliency_x = np.unravel_index(
        np.argmax(raw_heatmap), raw_heatmap.shape
    )
    max_saliency_hit = x1 <= max_saliency_x < x2 and y1 <= max_saliency_y < y2

    return {
        "gt_box_area_pixels": gt_box_area,
        "total_attribution_pixels_image": int(total_attribution_pixels),
        "attribution_pixels_in_gt_box": int(attribution_in_box),
        "attribution_ratio": ratio,
    }, max_saliency_hit


def run_analysis_for_image(explainer, image_path, image_name, all_gt_data):
    """Calculates isolated metrics for an image."""
    print(f"\nAnalyzing {image_name}")
    print("-" * 50)

    analysis_results = {method: {"success": False} for method in CAM_METHODS}
    image_basename = os.path.basename(image_path)
    gt_annotations = all_gt_data.get(image_basename)

    if not gt_annotations:
        print("    - WARNING: No ground truth found. Skipping.")
        return None

    image_pil, _ = load_image(image_path, "local")
    all_predictions = explainer.adapter.predict(image_pil)

    matches = match_gt_to_preds(
        gt_annotations, all_predictions.boxes, CONFIDENCE_THRESHOLD, IOU_MATCH_THRESHOLD
    )
    if not matches:
        print(
            "    - NOTE: No predictions matched ground truth. No metrics to calculate."
        )
        for method_name in CAM_METHODS:
            explainer.set_strategy(
                "per_instance_gradcam",
                cam_method=method_name,
                target_layer_names=LAYER_CONFIGS["layer4_backbone"]["layers"],
            )
            save_path = os.path.join(
                RESULTS_DIR, f"{image_name}_layer4_backbone_{method_name}.png"
            )
            explainer.run(
                source=image_path,
                save_path=save_path,
                conf_threshold=CONFIDENCE_THRESHOLD,
            )
        return {
            m: {
                "success": True,
                "metrics": [],
                "max_saliency_hits": 0,
                "total_matches": 0,
            }
            for m in CAM_METHODS
        }

    print(f"    - Found {len(matches)} GT-Prediction match(es).")

    for method_name in CAM_METHODS:
        print(f"\n    Method: {CAM_METHODS[method_name]['name']}")
        all_metrics_for_method, hits_for_method = [], 0
        from types import SimpleNamespace

        for gt_ann, pred_idx in matches:
            single_detection_boxes = SimpleNamespace(
                xyxy=all_predictions.boxes.xyxy[pred_idx].unsqueeze(0),
                conf=all_predictions.boxes.conf[pred_idx].unsqueeze(0),
                cls=all_predictions.boxes.cls[pred_idx].unsqueeze(0),
            )
            single_detection_results = SimpleNamespace(boxes=single_detection_boxes)

            try:
                explainer.set_strategy(
                    "per_instance_gradcam",
                    cam_method=method_name,
                    target_layer_names=LAYER_CONFIGS["layer4_backbone"]["layers"],
                )
                explanation_data, _ = explainer.strategy.explain(
                    image_pil,
                    np.array(image_pil),
                    results=single_detection_results,
                    conf_threshold=0.01,
                )
                if explanation_data is None:
                    continue

                isolated_heatmap = explanation_data
                metric, max_saliency_hit = calculate_detailed_gt_metrics(
                    isolated_heatmap, gt_ann["box"], ATTRIBUTION_THRESHOLD
                )
                all_metrics_for_method.append(
                    {**metric, "gt_box_id": gt_annotations.index(gt_ann) + 1}
                )
                if max_saliency_hit:
                    hits_for_method += 1
            except Exception as e:
                print(f"      Failed to generate heatmap for a detection: {e}")

        print("      - Detailed Isolated Metrics (vs Ground Truth):")
        if not all_metrics_for_method:
            print("        No metrics were calculated for this method.")
        else:
            for metric in all_metrics_for_method:
                print(
                    f"        [GT Box {metric['gt_box_id']}] Area: {metric['gt_box_area_pixels']} px, Attr. Inside: {metric['attribution_pixels_in_gt_box']}, Total Attr. (Isolated): {metric['total_attribution_pixels_image']}, Ratio: {metric['attribution_ratio']:.2%}"
                )

        analysis_results[method_name] = {
            "success": True,
            "metrics": all_metrics_for_method,
            "max_saliency_hits": hits_for_method,
            "total_matches": len(matches),
        }

        explainer.set_strategy(
            "per_instance_gradcam",
            cam_method=method_name,
            target_layer_names=LAYER_CONFIGS["layer4_backbone"]["layers"],
        )
        save_path = os.path.join(
            RESULTS_DIR, f"{image_name}_layer4_backbone_{method_name}.png"
        )
        explainer.run(
            source=image_path, save_path=save_path, conf_threshold=CONFIDENCE_THRESHOLD
        )
        print("      Visualization saved.")
    return analysis_results


def write_csv_report(csv_rows, save_path):
    """Writes the detailed metrics to a CSV file."""
    if not csv_rows:
        return
    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nDetailed CSV report saved to: {save_path}")


def generate_summary_report(stats):
    """Generates the final summary .txt report."""
    report_path = os.path.join(RESULTS_DIR, "test_summary_report.txt")
    with open(report_path, "w") as f:
        f.write("ISOLATED ATTRIBUTION METRICS - FINAL REPORT\n" + "=" * 50 + "\n\n")
        f.write("--- Overall Statistics ---\n")
        for method, s in stats.items():
            f.write(f"\nMethod: {method.upper()}\n")
            f.write(
                f"  - Attribution Ratio (μ ± σ): {s['mean']:.2%} ± {s['std']:.2%}\n"
            )
            f.write(
                f"  - Max Saliency Hit Rate:     {s['hit_rate']:.2%} ({s['hits']}/{s['total_boxes']} boxes)\n"
            )
        f.write("\n" + "=" * 50 + "\nIndividual results in report.csv\n")
    print(f"Final summary report saved to: {report_path}")


def main():
    all_gt_data = load_ground_truth(GROUND_TRUTH_PATH)
    if all_gt_data is None:
        return

    print_test_summary()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    image_paths = sorted(
        glob.glob(os.path.join(IMAGES_DIR, "*.jpg"))
        + glob.glob(os.path.join(IMAGES_DIR, "*.png"))
    )
    if not image_paths:
        print(f"No images found in '{IMAGES_DIR}'")
        return
    print(f"Found {len(image_paths)} images to process.")

    try:
        model_object = get_custom_faster_rcnn_model(NUM_CLASSES, MODEL_PATH, DEVICE)
        explainer = Explainer(
            model_path=MODEL_PATH,
            device=DEVICE,
            model_adapter="faster_rcnn",
            model_definition=model_object,
        )
        print("Explainer initialized successfully.")
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    all_csv_rows = []
    agg_stats = {
        method: {"ratios": [], "hits": 0, "total_boxes": 0} for method in CAM_METHODS
    }

    for i, image_path in enumerate(image_paths, 1):
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        print(
            f"\n{'='*60}\nPROCESSING IMAGE {i}/{len(image_paths)}: {os.path.basename(image_path)}\n{'='*60}"
        )

        results_for_image = run_analysis_for_image(
            explainer, image_path, image_name, all_gt_data
        )

        if results_for_image:
            for method, result in results_for_image.items():
                if result["success"]:
                    agg_stats[method]["hits"] += result.get("max_saliency_hits", 0)
                    agg_stats[method]["total_boxes"] += len(result["metrics"])
                    for metric in result["metrics"]:
                        agg_stats[method]["ratios"].append(metric["attribution_ratio"])
                        row = {"image_name": image_name, "method": method, **metric}
                        all_csv_rows.append(row)

    print(f"\n{'='*60}\nPROCESSING COMPLETE & GENERATING REPORTS\n{'='*60}")

    final_stats = {}
    for method, data in agg_stats.items():
        ratios = np.array(data["ratios"])
        total_boxes = data["total_boxes"]
        final_stats[method] = {
            "mean": np.mean(ratios) if len(ratios) > 0 else 0,
            "std": np.std(ratios) if len(ratios) > 0 else 0,
            "hits": data["hits"],
            "total_boxes": total_boxes,
            "hit_rate": data["hits"] / total_boxes if total_boxes > 0 else 0,
        }

    generate_summary_report(final_stats)
    write_csv_report(all_csv_rows, os.path.join(RESULTS_DIR, "report.csv"))


if __name__ == "__main__":
    main()
