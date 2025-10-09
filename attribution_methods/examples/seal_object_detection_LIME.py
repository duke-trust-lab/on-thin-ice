import os
import glob
import torch
import torchvision
import time
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from camouflage import Explainer
from PIL import Image

MODEL_PATH = "models/object_detection/seal_frcnn_final.pth"
IMAGES_DIR = "test_images/all_seal_test"
RESULTS_DIR = "final_result/seal_lime_all_test_multi"
DEVICE = "cpu"
NUM_CLASSES = 2
CONFIDENCE_THRESHOLD = 0.5

LIME_CONFIGS = {
    "fast": {
        "n_segments": 120,
        "num_samples": 40,
        "batch_size": 16,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 20,
        "sigma": 1.0,
        "instance_weight_mode": "uniform",
        "min_iou_threshold": 0.1,
        "description": "Fast multi-instance LIME with uniform weighting",
    },
    "balanced": {
        "n_segments": 150,
        "num_samples": 60,
        "batch_size": 12,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 20,
        "sigma": 1.0,
        "instance_weight_mode": "uniform",
        "min_iou_threshold": 0.1,
        "description": "Balanced multi-instance LIME with uniform weighting",
    },
    "detailed": {
        "n_segments": 200,
        "num_samples": 80,
        "batch_size": 8,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 25,
        "sigma": 1.2,
        "instance_weight_mode": "uniform",
        "min_iou_threshold": 0.1,
        "description": "High-quality multi-instance LIME with maximum detail",
    },
    "area_weighted": {
        "n_segments": 150,
        "num_samples": 60,
        "batch_size": 12,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 20,
        "sigma": 1.0,
        "instance_weight_mode": "area",
        "min_iou_threshold": 0.15,
        "description": "Multi-instance LIME with area-based instance weighting",
    },
    "uniform": {
        "n_segments": 150,
        "num_samples": 60,
        "batch_size": 12,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 20,
        "sigma": 1.0,
        "instance_weight_mode": "uniform",
        "min_iou_threshold": 0.1,
        "description": "Multi-instance LIME with uniform instance weighting",
    },
    # Optional single-instance mode for comparison
    "single_instance": {
        "n_segments": 150,
        "num_samples": 40,
        "batch_size": 12,
        "black_threshold": 15,
        "min_segment_size": 30,
        "compactness": 20,
        "sigma": 1.0,
        "description": "Traditional single-instance LIME for comparison",
    },
}


def get_custom_faster_rcnn_model(num_classes, model_path, device):
    """Load and return the Faster R-CNN model."""
    print(f"\n{'='*20} Loading Model {'='*20}")
    try:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
            if "best_map" in checkpoint:
                print(f"Best mAP was {checkpoint['best_map']:.4f}")
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        print(f"Model loaded successfully on device '{device}'")
        return model

    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        raise
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise


def print_test_summary():
    """Print a summary of the test configuration."""
    print(f"\n{'='*70}")
    print("MULTI-INSTANCE LIME EXPLANATION TESTING")
    print(f"{'='*70}")

    print(f"Images Directory: {IMAGES_DIR}")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Model Path: {MODEL_PATH}")
    print(f"Device: {DEVICE}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"\nLIME CONFIGURATIONS:")

    for config_name, config in LIME_CONFIGS.items():
        if config_name == "single_instance":
            print(f"  • Single Instance {config_name}: {config['description']}")
        else:
            weight_mode = config.get("instance_weight_mode", "N/A")
            print(f"  • MULTI-INSTANCE {config_name}: {config['description']}")
            print(
                f"    - Weight Mode: {weight_mode}, IoU Threshold: {config.get('min_iou_threshold', 'N/A')}"
            )
        print(
            f"    - Segments: {config['n_segments']}, Samples: {config['num_samples']}, "
            f"Batch: {config['batch_size']}"
        )
    print(f"{'='*70}\n")


def run_lime_test(explainer, image_path, image_name, config_name="fast"):
    """Run a LIME test with the specified configuration."""
    print(f"\nTesting LIME on {image_name}")
    print("-" * 60)

    lime_config = LIME_CONFIGS[config_name]
    is_multi_instance = config_name != "single_instance"

    if is_multi_instance:
        print(f"Using '{config_name}' MULTI-INSTANCE configuration:")
        print(f"    {lime_config['description']}")
        print(
            f"    Instance Weight Mode: {lime_config.get('instance_weight_mode', 'confidence')}"
        )
        print(f"    Min IoU Threshold: {lime_config.get('min_iou_threshold', 0.1)}")
    else:
        print(f"Using '{config_name}' SINGLE-INSTANCE configuration:")
        print(f"    {lime_config['description']}")

    model_config = {k: v for k, v in lime_config.items() if k not in ["description"]}
    lime_start_time = time.time()

    try:
        explainer.set_strategy("lime", **model_config)

        mode_suffix = "multi" if is_multi_instance else "single"
        if is_multi_instance:
            weight_mode = lime_config.get("instance_weight_mode", "conf")
            save_path = os.path.join(
                RESULTS_DIR,
                f"{image_name}_lime_{config_name}_{weight_mode}_{mode_suffix}.png",
            )
        else:
            save_path = os.path.join(
                RESULTS_DIR, f"{image_name}_lime_{config_name}_{mode_suffix}.png"
            )

        run_params = {
            "source": image_path,
            "source_type": "local",
            "save_path": save_path,
            "conf_threshold": CONFIDENCE_THRESHOLD,
            "enhanced_viz": True,
            "target_class_id": None,
        }
        explainer.run(**run_params)

        lime_time = time.time() - lime_start_time
        print(f"LIME completed in {lime_time:.1f}s")
        print(f"Saved to: {os.path.basename(save_path)}")

        return {
            "success": True,
            "time": lime_time,
            "config": config_name,
            "mode": mode_suffix,
            "is_multi_instance": is_multi_instance,
            "weight_mode": (
                lime_config.get("instance_weight_mode", "N/A")
                if is_multi_instance
                else "N/A"
            ),
            "iou_threshold": (
                lime_config.get("min_iou_threshold", "N/A")
                if is_multi_instance
                else "N/A"
            ),
            "file": os.path.basename(save_path),
        }

    except Exception as e:
        error_time = time.time() - lime_start_time
        print(f"LIME failed after {error_time:.1f}s: {str(e)}")
        import traceback

        traceback.print_exc()
        return {
            "success": False,
            "time": error_time,
            "config": config_name,
            "mode": mode_suffix if is_multi_instance else "single",
            "is_multi_instance": is_multi_instance,
            "error": str(e),
        }


def select_optimal_lime_config(image_path):
    """Automatically select an optimal LIME config based on image properties."""
    try:
        img = Image.open(image_path)
        width, height = img.size
        pixel_count = width * height

        if pixel_count > 1_500_000:
            return "fast"
        elif pixel_count > 500_000:
            return "balanced"
        else:
            return "detailed"
    except Exception as e:
        print(
            f"Warning: Could not determine image size for '{os.path.basename(image_path)}': {e}. "
            f"Defaulting to 'fast'."
        )
        return "fast"


def run_adaptive_lime_test(explainer, image_path, image_name):
    """Run LIME test with automatic configuration selection."""
    optimal_config = select_optimal_lime_config(image_path)

    try:
        img = Image.open(image_path)
        width, height = img.size
        print(
            f"Auto-selected LIME config: '{optimal_config}' "
            f"(Image size: {width}x{height} = {width*height:,} pixels)"
        )
    except:
        print(f"Auto-selected LIME config: '{optimal_config}'")

    return run_lime_test(explainer, image_path, image_name, optimal_config)


def run_comprehensive_comparison_test(explainer, image_path, image_name):
    """Run a comparison of different LIME configurations."""
    print(f"\nRunning COMPREHENSIVE COMPARISON TEST on {image_name}")
    print("-" * 60)

    results = {}
    test_configs = ["single_instance", "fast", "balanced", "area_weighted", "uniform"]

    for i, config in enumerate(test_configs, 1):
        print(f"\nRunning {config} LIME...")
        result = run_lime_test(explainer, image_path, image_name, config)
        results[config] = result

        if result["success"]:
            print(f"  {config}: {result['time']:.1f}s")
        else:
            print(f"  {config}: FAILED")

    print(f"\nCOMPREHENSIVE COMPARISON SUMMARY for {image_name}:")
    successful_configs = []
    for config, result in results.items():
        if result["success"]:
            mode_info = (
                f"({result['weight_mode']})"
                if result.get("weight_mode", "N/A") != "N/A"
                else ""
            )
            print(f"  {config}{mode_info}: {result['time']:.1f}s - {result['file']}")
            successful_configs.append(config)
        else:
            print(f"  {config}: FAILED - {result.get('error', 'Unknown error')}")

    print(
        f"  Success rate: {len(successful_configs)}/{len(test_configs)} configurations"
    )
    return results


def generate_summary_report(all_results):
    """Generate a summary report for LIME tests."""
    report_path = os.path.join(RESULTS_DIR, "lime_report.txt")

    with open(report_path, "w") as f:
        f.write("MULTI-INSTANCE LIME EXPLANATION TESTING REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"- Model: {MODEL_PATH}\n")
        f.write(f"- Images: {IMAGES_DIR}\n")
        f.write(f"- Results: {RESULTS_DIR}\n")
        f.write(f"- Device: {DEVICE}\n")
        f.write(f"- Confidence Threshold: {CONFIDENCE_THRESHOLD}\n\n")

        total_images = len(all_results)
        successful_images = sum(1 for r in all_results.values() if r["success"])

        f.write(f"Overall Summary:\n")
        f.write(f"- Total images processed: {total_images}\n")
        f.write(f"- Successfully processed: {successful_images}\n")
        if total_images > 0:
            f.write(f"- Success rate: {successful_images/total_images*100:.1f}%\n\n")

        config_stats, weight_mode_stats = {}, {}
        instance_type_stats = {"multi": [], "single": []}

        for image_name, results in all_results.items():
            lime_results = results.get("lime_results", {})
            if lime_results.get("success", False):
                config = lime_results.get("config", "unknown")
                if config not in config_stats:
                    config_stats[config] = []
                config_stats[config].append(lime_results.get("time", 0))

                if lime_results.get("is_multi_instance", False):
                    weight_mode = lime_results.get("weight_mode", "unknown")
                    if weight_mode not in weight_mode_stats:
                        weight_mode_stats[weight_mode] = []
                    weight_mode_stats[weight_mode].append(lime_results.get("time", 0))
                    instance_type_stats["multi"].append(lime_results.get("time", 0))
                else:
                    instance_type_stats["single"].append(lime_results.get("time", 0))

        f.write("Performance by Instance Type:\n")
        for instance_type, times in instance_type_stats.items():
            if times:
                avg_time = sum(times) / len(times)
                min_time, max_time = min(times), max(times)
                f.write(
                    f"- {instance_type.upper()}-INSTANCE: {len(times)} runs, "
                    f"avg: {avg_time:.1f}s, range: {min_time:.1f}s - {max_time:.1f}s\n"
                )
        f.write("\n")

        if config_stats:
            f.write("Performance by Configuration:\n")
            for config, times in config_stats.items():
                avg_time = sum(times) / len(times)
                min_time, max_time = min(times), max(times)
                f.write(
                    f"- {config}: {len(times)} runs, "
                    f"avg: {avg_time:.1f}s, range: {min_time:.1f}s - {max_time:.1f}s\n"
                )
            f.write("\n")

        if weight_mode_stats:
            f.write("Performance by Weight Mode (Multi-Instance Only):\n")
            for mode, times in weight_mode_stats.items():
                avg_time = sum(times) / len(times)
                min_time, max_time = min(times), max(times)
                f.write(
                    f"- {mode}: {len(times)} runs, "
                    f"avg: {avg_time:.1f}s, range: {min_time:.1f}s - {max_time:.1f}s\n"
                )
            f.write("\n")

        f.write("Detailed Results per Image:\n")
        f.write("-" * 70 + "\n")
        for image_name, results in all_results.items():
            f.write(f"Image: {image_name}\n")
            lime_results = results.get("lime_results", {})
            if lime_results.get("success", False):
                f.write(f"  Status: SUCCESS\n")
                f.write(f"  Total Time: {results.get('total_time', 0):.1f}s\n")
                f.write(
                    f"  Instance Type: {'MULTI' if lime_results.get('is_multi_instance', False) else 'SINGLE'}\n"
                )
                f.write(f"  Configuration: {lime_results.get('config', 'N/A')}\n")
                if lime_results.get("is_multi_instance", False):
                    f.write(
                        f"  Weight Mode: {lime_results.get('weight_mode', 'N/A')}\n"
                    )
                    f.write(
                        f"  IoU Threshold: {lime_results.get('iou_threshold', 'N/A')}\n"
                    )
                f.write(f"  Output File: {lime_results.get('file', 'N/A')}\n\n")
            else:
                f.write(f"  Status: FAILED\n")
                f.write(f"  Error: {results.get('error', 'Unknown error')}\n\n")

    print(f"LIME summary report saved to: {report_path}")


def main():
    """Main function for multi-instance LIME explanation testing."""
    print("MULTI-INSTANCE LIME EXPLANATION TESTING SYSTEM")
    print_test_summary()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
        image_paths.extend(glob.glob(os.path.join(IMAGES_DIR, ext.upper())))

    if not image_paths:
        print(
            f"No images found in '{IMAGES_DIR}'. Supported formats: {image_extensions}"
        )
        return

    print(f"Found {len(image_paths)} images to process")

    try:
        model_object = get_custom_faster_rcnn_model(NUM_CLASSES, MODEL_PATH, DEVICE)
    except Exception as e:
        print(f"CRITICAL: Failed to load model. Aborting. Error: {str(e)}")
        return

    try:
        explainer = Explainer(
            model_path=MODEL_PATH,
            device=DEVICE,
            model_adapter="faster_rcnn",
            model_definition=model_object,
        )
        print("Multi-Instance LIME Explainer initialized successfully")
    except Exception as e:
        print(f"CRITICAL: Failed to initialize explainer. Aborting. Error: {str(e)}")
        return

    all_results = {}
    total_start_time = time.time()

    for i, image_path in enumerate(image_paths, 1):
        image_name = os.path.splitext(os.path.basename(image_path))[0]

        print(f"\n{'='*70}")
        print(
            f"PROCESSING IMAGE {i}/{len(image_paths)}: {os.path.basename(image_path)}"
        )
        print(f"{'='*70}")

        image_start_time = time.time()
        image_results = {"success": True}

        try:
            lime_results = run_adaptive_lime_test(explainer, image_path, image_name)
            image_results["lime_results"] = lime_results
            if not lime_results["success"]:
                image_results["success"] = False
                image_results["error"] = lime_results.get(
                    "error", "LIME processing failed"
                )

        except Exception as e:
            print(f"Critical error processing {os.path.basename(image_path)}: {str(e)}")
            image_results["success"] = False
            image_results["error"] = str(e)

        image_time = time.time() - image_start_time
        image_results["total_time"] = image_time
        all_results[image_name] = image_results

        print(f"Image {i} processing completed in {image_time:.1f}s")

        if i < len(image_paths):
            avg_time_per_image = (time.time() - total_start_time) / i
            estimated_remaining = avg_time_per_image * (len(image_paths) - i)
            print(f"Estimated remaining time: {estimated_remaining:.0f}s")

    total_time = time.time() - total_start_time

    print(f"\n{'='*70}")
    print("MULTI-INSTANCE LIME TESTING COMPLETE")
    print(f"{'='*70}")
    print(f"Total processing time: {total_time:.1f}s for {len(image_paths)} images.")
    print(f"Results saved in: '{RESULTS_DIR}'")

    generate_summary_report(all_results)

    successful_tests = sum(1 for r in all_results.values() if r["success"])
    total_tests = len(all_results)

    if total_tests > 0:
        success_rate = (successful_tests / total_tests) * 100
        avg_time = total_time / total_tests
        print(f"Success rate: {successful_tests}/{total_tests} ({success_rate:.1f}%)")
        print(f"Average time per image: {avg_time:.1f}s")

    multi_instance_count = sum(
        1
        for r in all_results.values()
        if r.get("lime_results", {}).get("is_multi_instance", False) and r["success"]
    )
    print(f"Multi-instance analyses: {multi_instance_count}/{successful_tests}")

    weight_modes = {}
    for r in all_results.values():
        if r.get("lime_results", {}).get("is_multi_instance", False) and r["success"]:
            mode = r["lime_results"].get("weight_mode", "unknown")
            weight_modes[mode] = weight_modes.get(mode, 0) + 1

    if weight_modes:
        print(f"Weight mode distribution: {dict(weight_modes)}")

    print(
        f"\nTIP: Check '{os.path.join(RESULTS_DIR, 'lime_report.txt')}' for detailed results!"
    )


if __name__ == "__main__":
    main()
