# on-thin-ice

This is the code accompanying the paper "On Thin Ice: Towards Explainable Conservation Monitoring via Attribution and Perturbations".

While artificial intelligence (AI) is a powerful tool for analyzing ecological imagery, its "black-box" nature can make it difficult to trust or interpret. This project provides practical tools for applying Explainable AI (XAI) to common computer vision tasks in ecology, helping to bridge the gap between model predictions and true ecological understanding.

## Repository Structure

This repository is organized into two distinct modules based on the XAI technique being used:

  * **`attribution_methods/`**: Contains scripts for generating visual attribution maps using methods like LayerCAM, HiResCAM, and LIME. These are ideal for understanding *which* pixels a model focused on.
  * **`image_perturbations/`**: Contains scripts for running perturbation analyses and traditional counterfactuals. This method helps determine *which features are necessary* for a model to make a detection.

## Getting Started

To get started, clone the repository and install the required dependencies. We recommend using a virtual environment.

```bash
# Clone the repository
git clone https://github.com/duke-trust-lab/on-thin-ice.git
cd on-thin-ice

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# These commands MUST be run from the repository's root directory

# 1. Install the camouflage library in editable mode
pip install -e attribution_methods/

# 2.1 Install dependencies for image_perturbations
pip install -r image_perturbations/requirements.txt

# 2.2 Install the image perturbations library in editable mode
pip install -e image_perturbations/
```

## Attribution Methods (CAM & LIME)

This directory contains the code for generating visual attribution maps using methods like **LayerCAM**, **HiResCAM**, and **LIME**. These explanations highlight the image regions that were most influential for a model's prediction.

### Directory Contents

  * **`src/camouflage/`**: This is the core explanation library that provides all the underlying functionality.

      * `core/`: Contains the main engine, including the `Explainer` class, model adapters, and the different XAI `Strategies` (like PerInstanceGradCAMStrategy and
    LIMEStrategy).
      * `utils/`: Includes helper modules for tasks like loading images and creating the final visualizations.

  * **`examples/`**: Contains the scripts you run to generate the explanations. The files are named according to the pattern: **`{subject}_{task}_{method}.py`**.

### How to Generate Explanations

Follow these steps to generate explanations for a specific task.

#### **Step 1: Choose and Configure Your Script**

Select the script from the `examples/` folder that matches your goal. For instance, to generate CAM heatmaps for the seal detection model, you would open: **`seal_object_detection_CAMs.py`**.

Modify the configuration variables at the top of that file to point to your model, images, and desired output directory.

```python
# === CONFIGURATION in seal_object_detection_CAMs.py ========================

# 1. Set the path to your trained model file.
MODEL_PATH = "models/object_detection/seal_frcnn_final.pth"

# 2. Set the path to the folder containing your test images.
IMAGES_DIR = "test_images/all_seal_test"

# 3. Set the directory where results will be saved.
RESULTS_DIR = "final_result/seal_CAMs"

# 4. Set the device ('cuda' or 'cpu').
DEVICE = "cpu"

# ===========================================================================
```

#### **Step 2: Run the Script from the Terminal**

Execute the specific script you just configured.

```bash
# Example for running CAM on the seal detection model
python attribution_methods/examples/seal_object_detection_CAMs.py
```

To run a different explanation, simply execute its corresponding script:

```bash
# Example for running LIME on the seal detection model
python attribution_methods/examples/seal_object_detection_LIME.py
```

#### **Step 3: Check Your Results**

Navigate to the **`RESULTS_DIR`** you specified in the script. You will find the generated PNG images and any summary reports created by the script.

## Image Perturbations (Traditional Counterfactuals)

This directory contains tools for generating counterfactual explanations for object detection models using superpixel-based perturbations. This method helps determine which features are necessary for a model to make a detection by applying minimal perturbations.

### Features

- **Multiple Model Support**: Works with YOLO and Faster R-CNN models
- **Three Perturbation Types**: Mask (white-out), blur, and noise perturbations
- **Superpixel-based**: Uses SLIC superpixels for precise, minimal perturbations
- **Batch Processing**: Process multiple images efficiently
- **Comprehensive Results**: Detailed CSV reports and visualization images

### Directory Contents

  * **`traditional_counterfactuals/`**: The main package for generating counterfactual explanations.

      * `core/`: Contains the main classes including `CounterfactualGenerator`, model wrappers, and perturbation engines.
      * `utils/`: Includes batch processing utilities and helper functions.
      * `cli.py`: Command-line interface for easy usage.

### How to Generate Counterfactuals

#### **Method 1: Using the Python API**

```python
from traditional_counterfactuals import run_single

# Process a single image
result = run_single(
    image_path="path/to/image.jpg",
    model_type="fasterrcnn",  # or "yolo"
    model_path="path/to/model.pth",
    perturbation="blur",  # "mask", "blur", or "noise"
    target_detection_idx=0,  # Index of detection to perturb
)

print(f"Success: {result['success']}")
print(f"Flip successful: {result['flip_successful']}")
print(f"Superpixels used: {result['superpixels_used']}")
```

#### **Method 2: Batch Processing**

```python
from traditional_counterfactuals import run_batch

# Process multiple images
results = run_batch(
    input_dir="path/to/images/",
    model_type="fasterrcnn",
    model_path="path/to/model.pth",
    perturbation="blur",
    confidence_threshold=0.45,
)

print(f"Processed {len(results)} images")
```

#### **Method 3: Using the Command Line Interface**

```bash
# Single image processing
python -m traditional_counterfactuals.cli \
    --image_path "path/to/image.jpg" \
    --model_type "fasterrcnn" \
    --model_path "path/to/model.pth" \
    --perturbation "blur" \
    --output_dir "results/"

# Batch processing
python -m traditional_counterfactuals.cli \
    --input_dir "path/to/images/" \
    --model_type "fasterrcnn" \
    --model_path "path/to/model.pth" \
    --perturbation "mask" \
    --output_dir "results/"
```

### Supported Models

- **YOLO Models**: YOLOv5, YOLOv8, YOLOv9, and custom YOLO models
- **Faster R-CNN Models**: Custom trained Faster R-CNN models with custom class numbers

### Perturbation Types

1. **Mask**: White-out selected superpixels
2. **Blur**: Apply Gaussian blur to selected superpixels  
3. **Noise**: Add Gaussian noise to selected superpixels

### Output Files

The package generates several output files:

- **Visualization**: Side-by-side comparison images
- **CSV Reports**: Detailed statistics for each image
- **Overlay Images**: Optional superpixel overlay visualizations

## Examples

### Example 1: Seal Detection with Attribution Methods

```bash
# Generate CAM heatmaps for seal detection
python attribution_methods/examples/seal_object_detection_CAMs.py

# Generate LIME explanations for seal detection
python attribution_methods/examples/seal_object_detection_LIME.py
```

### Example 2: Seal Detection with Counterfactuals

```python
from traditional_counterfactuals import run_single

result = run_single(
    image_path="seal_image.jpg",
    model_type="fasterrcnn",
    model_path="models/seal_frcnn_final.pth",
    perturbation="blur",
    label_map={1: "seal"},
)
```

## Troubleshooting

### NumPy Compatibility Issues

If you encounter NumPy compatibility warnings:

```bash
pip install "numpy<2.0"
```

### CUDA Issues

The packages work on both CPU and GPU. For GPU usage, ensure PyTorch is installed with CUDA support.

### Model Loading Issues

- Ensure model files are compatible with the specified model type
- Check that model paths are correct and accessible
- For Faster R-CNN, ensure the model has the expected structure

## Citation

If you use this code in your research, please cite:

```bibtex
@article{on_thin_ice_2024,
  title={On Thin Ice: Towards Explainable Conservation Monitoring via Attribution and Perturbations},
  author={[Authors]},
  journal={[Journal]},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the LICENSE files for details.

## Acknowledgments

- PyTorch team for the deep learning framework
- scikit-image team for image processing tools
- OpenCV team for computer vision utilities
- The ecological research community for inspiring this work