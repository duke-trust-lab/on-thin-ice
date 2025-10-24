# on-thin-ice

This is the code accompanying the paper "On Thin Ice: Towards Explainable Conservation Monitoring via Attribution and Perturbations". Code for explainability methods is available through \href{https://osf.io/tvebp/overview?view_only=5a05aab12bc641ec9a51382b7b60e72b}{Open Science Framework}.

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

This directory contains the code for generating counterfactual explanations using superpixel-based perturbations. These explanations help determine which features are necessary for a model to make a detection by applying minimal perturbations.

### Directory Contents

  * **`traditional_counterfactuals/`**: This is the core explanation library that provides all the underlying functionality.

      * `core/`: Contains the main engine, including the `CounterfactualGenerator` class, model wrappers, and the different perturbation engines (like `PerturbationEngine` and `SuperpixelGenerator`).
      * `utils/`: Includes helper modules for tasks like batch processing and result visualization.

  * **`cli.py`**: Contains the command-line interface you can use to run the counterfactual generation. The interface supports both single image and batch processing modes.

### How to Generate Counterfactuals

Follow these steps to generate counterfactuals for a specific task.

#### **Step 1: Choose and Configure Your Method**

You can use either the Python API or the command-line interface. For instance, to generate counterfactuals for the seal detection model, you would use the Python API or CLI.

Modify the configuration variables to point to your model, images, and desired output directory.

```python
# === CONFIGURATION for Python API ==========================================

# 1. Set the path to your trained model file.
MODEL_PATH = "models/object_detection/seal_frcnn_final.pth"

# 2. Set the path to the folder containing your test images.
IMAGES_DIR = "test_images/all_seal_test"

# 3. Set the directory where results will be saved.
RESULTS_DIR = "final_result/seal_counterfactuals"

# 4. Set the perturbation type ('mask', 'blur', or 'noise').
PERTURBATION = "blur"

# 5. Set the model type ('fasterrcnn' or 'yolo').
MODEL_TYPE = "fasterrcnn"

# ===========================================================================
```

#### **Step 2: Run the Counterfactual Generation**

Execute the counterfactual generation using either the Python API or command line.

```bash
# Example for running counterfactuals on the seal detection model using CLI
python -m traditional_counterfactuals.cli \
    --input_dir "test_images/all_seal_test" \
    --model_type "fasterrcnn" \
    --model_path "models/object_detection/seal_frcnn_final.pth" \
    --perturbation "blur" \
    --output_dir "final_result/seal_counterfactuals"
```

To run a different perturbation type, simply change the perturbation parameter:

```bash
# Example for running mask perturbations on the seal detection model
python -m traditional_counterfactuals.cli \
    --input_dir "test_images/all_seal_test" \
    --model_type "fasterrcnn" \
    --model_path "models/object_detection/seal_frcnn_final.pth" \
    --perturbation "mask" \
    --output_dir "final_result/seal_counterfactuals"
```

#### **Step 3: Check Your Results**

Navigate to the **`RESULTS_DIR`** you specified. You will find the generated comparison images, CSV reports, and any overlay visualizations created by the script.
