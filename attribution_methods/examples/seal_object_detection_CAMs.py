import os
import glob
import torch
import torchvision
import time
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from camouflage import Explainer

MODEL_PATH = "models/object_detection/seal_frcnn_final.pth"
IMAGES_DIR = "test_images/all_seal_test"
RESULTS_DIR = "final_result/seal_v1"
DEVICE = "cpu"
NUM_CLASSES = 2
CONFIDENCE_THRESHOLD = 0.5

LAYER_CONFIGS = {
    "layer4_backbone": {
        "layers": "backbone.body.layer4",
        "description": "Final ResNet layer (high-level semantic features)",
        "expected_quality": "High semantic understanding",
    },
}

CAM_METHODS = {
    "layercam": {
        "name": "LayerCAM",
        "description": "Layer-wise attention with spatial preservation",
        "speed": "Medium",
        "quality": "High",
    },
    "hirescam": {
        "name": "HiResCAM",
        "description": "High-resolution attention maps",
        "speed": "Slow",
        "quality": "Very High",
    },
}

LIME_CONFIGS = {
    "ultra_fast": {
        "n_segments": 40,
        "num_samples": 40,
        "batch_size": 32,
        "cache_predictions": True,
        "description": "Ultra-fast LIME for quick prototyping",
        "expected_time": "5-15 seconds",
    },
    "fast": {
        "n_segments": 60,
        "num_samples": 60,
        "batch_size": 24,
        "cache_predictions": True,
        "description": "Fast LIME with good quality",
        "expected_time": "15-30 seconds",
    },
    "balanced": {
        "n_segments": 80,
        "num_samples": 80,
        "batch_size": 16,
        "cache_predictions": True,
        "description": "Balanced speed and quality",
        "expected_time": "30-60 seconds",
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
        print(f"Model has {num_classes} classes")
        print(f"Model architecture: fasterrcnn_resnet50_fpn_v2")

        return model

    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        raise
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise


def print_test_summary():
    """Print a summary of what will be tested."""
    print(f"\n{'='*60}")
    print("TESTING CONFIGURATION")
    print(f"{'='*60}")

    print(f"Images Directory: {IMAGES_DIR}")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Model Path: {MODEL_PATH}")
    print(f"Device: {DEVICE}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")

    print(
        f"\nGRADCAM CONFIGURATIONS ({len(LAYER_CONFIGS)} layers × {len(CAM_METHODS)} methods):"
    )
    for config_name, config in LAYER_CONFIGS.items():
        print(f"  • {config_name}: {config['description']}")

    print(f"\nCAM METHODS:")
    for method_name, method_info in CAM_METHODS.items():
        print(
            f"  • {method_info['name']}: {method_info['description']} "
            f"(Speed: {method_info['speed']}, Quality: {method_info['quality']})"
        )

    print(f"\nLIME CONFIGURATIONS:")
    for config_name, config in LIME_CONFIGS.items():
        print(
            f"  • {config_name}: {config['description']} "
            f"(Expected time: {config['expected_time']})"
        )

    print(f"{'='*60}\n")


def run_gradcam_tests(explainer, image_path, image_name):
    """Run GradCAM tests with timing and error handling."""
    print(f"\nTesting GradCAM Methods on {image_name}")
    print("-" * 50)

    gradcam_results = {}

    for config_name, config in LAYER_CONFIGS.items():
        print(f"\nLayer Config: {config['description']}")

        for cam_method, method_info in CAM_METHODS.items():
            method_start_time = time.time()

            try:
                explainer.set_strategy(
                    "per_instance_gradcam",
                    cam_method=cam_method,
                    combination_method="additive",
                    target_layer_names=config["layers"],
                )

                save_path = os.path.join(
                    RESULTS_DIR, f"{image_name}_{config_name}_{cam_method}.png"
                )

                explainer.run(
                    source=image_path,
                    source_type="local",
                    save_path=save_path,
                    conf_threshold=CONFIDENCE_THRESHOLD,
                    enhanced_viz=True,
                )

                method_time = time.time() - method_start_time
                result_info = f"{method_info['name']} completed in {method_time:.1f}s"
                print(f"    {result_info}")

                gradcam_results[f"{config_name}_{cam_method}"] = {
                    "success": True,
                    "time": method_time,
                    "file": os.path.basename(save_path),
                }

            except Exception as e:
                error_time = time.time() - method_start_time
                error_msg = (
                    f"{method_info['name']} failed after {error_time:.1f}s: {str(e)}"
                )
                print(f"    {error_msg}")

                gradcam_results[f"{config_name}_{cam_method}"] = {
                    "success": False,
                    "time": error_time,
                    "error": str(e),
                }

    return gradcam_results


def run_lime_tests_optimized(explainer, image_path, image_name, config_name="fast"):
    """Run an optimized LIME test with performance monitoring."""
    print(f"\nTesting Optimized LIME on {image_name}")
    print("-" * 50)

    lime_config = LIME_CONFIGS[config_name]
    print(f"Using {config_name} configuration: {lime_config['description']}")
    print(f"Expected time: {lime_config['expected_time']}")

    model_config = {
        k: v
        for k, v in lime_config.items()
        if k not in ["description", "expected_time"]
    }

    lime_start_time = time.time()

    try:
        explainer.set_strategy("lime", **model_config)
        save_path = os.path.join(
            RESULTS_DIR, f"{image_name}_lime_{config_name}_optimized.png"
        )

        explainer.run(
            source=image_path,
            source_type="local",
            save_path=save_path,
            conf_threshold=CONFIDENCE_THRESHOLD,
            enhanced_viz=True,
        )

        lime_time = time.time() - lime_start_time
        print(f"Optimized LIME completed in {lime_time:.1f}s")
        print(f"Saved to: {os.path.basename(save_path)}")

        return {
            "success": True,
            "time": lime_time,
            "config": config_name,
            "file": os.path.basename(save_path),
        }

    except Exception as e:
        error_time = time.time() - lime_start_time
        print(f"LIME failed after {error_time:.1f}s: {str(e)}")

        return {
            "success": False,
            "time": error_time,
            "config": config_name,
            "error": str(e),
        }


def select_optimal_lime_config(image_path):
    """Automatically select an optimal LIME config based on image properties."""
    try:
        from PIL import Image

        img = Image.open(image_path)
        width, height = img.size
        image_size = max(width, height)
        pixel_count = width * height

        if image_size > 1500 or pixel_count > 2000000:
            return "ultra_fast"
        elif image_size > 1000 or pixel_count > 1000000:
            return "fast"
        else:
            return "balanced"
    except:
        return "fast"


def run_adaptive_lime_test(explainer, image_path, image_name):
    """Run LIME test with automatic configuration selection."""
    optimal_config = select_optimal_lime_config(image_path)
    print(f"Auto-selected config: {optimal_config} based on image properties")
    return run_lime_tests_optimized(explainer, image_path, image_name, optimal_config)


def generate_summary_report(all_results):
    """Generate a comprehensive summary report."""
    report_path = os.path.join(RESULTS_DIR, "test_summary_report.txt")

    with open(report_path, "w") as f:
        f.write("EXPLANATION TESTING REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"- Model: {MODEL_PATH}\n")
        f.write(f"- Images: {IMAGES_DIR}\n")
        f.write(f"- Device: {DEVICE}\n")
        f.write(f"- Confidence Threshold: {CONFIDENCE_THRESHOLD}\n\n")

        total_images = len(all_results)
        successful_images = sum(1 for r in all_results.values() if r["success"])

        f.write(f"Overall Summary:\n")
        f.write(f"- Total images processed: {total_images}\n")
        f.write(f"- Successfully processed: {successful_images}\n")
        f.write(f"- Success rate: {successful_images/total_images*100:.1f}%\n\n")

        for image_name, results in all_results.items():
            f.write(f"Image: {image_name}\n")
            f.write(f"- Total time: {results.get('total_time', 0):.1f}s\n")

            if "gradcam_results" in results:
                successful_gradcam = sum(
                    1 for r in results["gradcam_results"].values() if r["success"]
                )
                total_gradcam = len(results["gradcam_results"])
                f.write(f"- GradCAM success: {successful_gradcam}/{total_gradcam}\n")

            if "lime_results" in results:
                lime_success = results["lime_results"]["success"]
                f.write(f"- LIME success: {'Yes' if lime_success else 'No'}\n")
            f.write("\n")

    print(f"Summary report saved to: {os.path.basename(report_path)}")


def main():
    """Main function for running comprehensive explanation tests."""
    print("EXPLANATION TESTING SYSTEM")
    print_test_summary()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
        image_paths.extend(glob.glob(os.path.join(IMAGES_DIR, ext.upper())))

    if not image_paths:
        print(f"No images found in '{IMAGES_DIR}'")
        print(f"   Supported formats: {image_extensions}")
        return

    print(f"Found {len(image_paths)} images to process")

    try:
        model_object = get_custom_faster_rcnn_model(NUM_CLASSES, MODEL_PATH, DEVICE)
    except Exception as e:
        print(f"Failed to load model: {str(e)}")
        return

    try:
        explainer = Explainer(
            model_path=MODEL_PATH,
            device=DEVICE,
            model_adapter="faster_rcnn",
            model_definition=model_object,
        )
        print("Explainer initialized successfully")
    except Exception as e:
        print(f"Failed to initialize explainer: {str(e)}")
        return

    test_images = image_paths[:]
    all_results = {}
    total_start_time = time.time()

    for i, image_path in enumerate(test_images, 1):
        image_name = os.path.basename(image_path).split(".")[0]

        print(f"\n{'='*60}")
        print(
            f"PROCESSING IMAGE {i}/{len(test_images)}: {os.path.basename(image_path)}"
        )
        print(f"{'='*60}")

        image_start_time = time.time()
        image_results = {"success": True}

        try:
            gradcam_results = run_gradcam_tests(explainer, image_path, image_name)
            image_results["gradcam_results"] = gradcam_results

            lime_results = run_adaptive_lime_test(explainer, image_path, image_name)
            image_results["lime_results"] = lime_results

        except Exception as e:
            print(f"Critical error processing {os.path.basename(image_path)}: {str(e)}")
            image_results["success"] = False
            image_results["error"] = str(e)

        image_time = time.time() - image_start_time
        image_results["total_time"] = image_time
        all_results[image_name] = image_results

        print(f"\nImage {i} completed in {image_time:.1f}s")

    total_time = time.time() - total_start_time

    print(f"\n{'='*60}")
    print("TESTING COMPLETE")
    print(f"{'='*60}")
    print(f"Total processing time: {total_time:.1f}s")
    print(f"Results saved in: {RESULTS_DIR}")

    generate_summary_report(all_results)

    total_tests = sum(
        len(r.get("gradcam_results", {})) + (1 if "lime_results" in r else 0)
        for r in all_results.values()
    )

    successful_tests = sum(
        sum(1 for gr in r.get("gradcam_results", {}).values() if gr["success"])
        + (1 if r.get("lime_results", {}).get("success", False) else 0)
        for r in all_results.values()
    )

    print(
        f"Overall success rate: {successful_tests}/{total_tests} ({successful_tests/total_tests*100:.1f}%)"
    )
    print(f"\nTIP: Check the summary report for detailed results!")


if __name__ == "__main__":
    main()
