# on-thin-ice

This is the code accompanying the paper "On Thin Ice: Towards Explainable Conservation Monitoring via Attribution and Perturbations".

While artificial intelligence (AI) is a powerful tool for analyzing ecological imagery, its "black-box" nature can make it difficult to trust or interpret. This project provides practical tools for applying Explainable AI (XAI) to common computer vision tasks in ecology, helping to bridge the gap between model predictions and true ecological understanding.

## Repository Structure

This repository is organized into two distinct modules based on the XAI technique being used:

  * **`attribution_methods/`**: Contains scripts for generating visual attribution maps using methods like LayerCAM, HiResCAM, and LIME. These are ideal for understanding *which* pixels a model focused on.
  * **`image_perturbations/`**: Contains scripts for running perturbation analyses. This method helps determine *which features are necessary* for a model to make a detection.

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

# 1 Install the camouflage library in editable mode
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