# Traditional Counterfactuals

A Python package for generating counterfactual explanations for object detection models using superpixel-based perturbations.

## Overview

This package provides tools to understand what causes object detection models to change their predictions by applying minimal perturbations to images. It supports both YOLO and Faster R-CNN models and offers three types of perturbations: masking, blurring, and noise addition.

## Features

- **Multiple Model Support**: Works with YOLO and Faster R-CNN models
- **Three Perturbation Types**: Mask (white-out), blur, and noise perturbations
- **Superpixel-based**: Uses SLIC superpixels for precise, minimal perturbations
- **Batch Processing**: Process multiple images efficiently
- **Comprehensive Results**: Detailed CSV reports and visualization images
- **Easy to Use**: Simple API for both single images and batch processing

## Installation

### Prerequisites

- Python 3.8 or higher
- PyTorch and torchvision
- OpenCV, scikit-image, matplotlib, numpy

### Install from Source

```bash
git clone https://github.com/yourusername/traditional-counterfactuals.git
cd traditional-counterfactuals
pip install -e .
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

**Important**: This package requires NumPy < 2.0 for compatibility with PyTorch. If you encounter NumPy compatibility issues, downgrade NumPy:

```bash
pip install "numpy<2.0"
```

## Quick Start

### Single Image Processing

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

### Batch Processing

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

### Advanced Usage

```python
from traditional_counterfactuals import CounterfactualGenerator

# Create generator
gen = CounterfactualGenerator(
    model_type="fasterrcnn",
    model_path="path/to/model.pth",
    confidence_threshold=0.5,
    label_map={1: "seal"},  # Optional class name mapping
)

# Generate counterfactual
result = gen.generate_counterfactual(
    image_path="path/to/image.jpg",
    perturbation_type="mask",
    target_detection_idx=0,
    save_path="output/result.png",
    save_overlays=True,
)
```

## Supported Models

### YOLO Models
- YOLOv5 (via torch.hub)
- YOLOv8/YOLOv9 (via ultralytics)
- Custom YOLO models

### Faster R-CNN Models
- Custom trained Faster R-CNN models
- Models with custom class numbers

## Perturbation Types

1. **Mask**: White-out selected superpixels
2. **Blur**: Apply Gaussian blur to selected superpixels  
3. **Noise**: Add Gaussian noise to selected superpixels

## Output Files

The package generates several output files:

- **Visualization**: Side-by-side comparison images
- **CSV Reports**: Detailed statistics for each image
- **Overlay Images**: Optional superpixel overlay visualizations

## Examples

### Example 1: Seal Detection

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

### Example 2: Batch Processing

```python
from traditional_counterfactuals import run_batch

results = run_batch(
    input_dir="images/seals/",
    model_type="yolo",
    model_path="models/seal.pt",
    perturbation="noise",
)
```

## API Reference

### CounterfactualGenerator

Main class for generating counterfactual explanations.

#### Methods

- `generate_counterfactual()`: Generate counterfactual for a single image
- `load_image()`: Load and preprocess an image
- `find_minimal_perturbation()`: Find minimal perturbation to change detection

### Utility Functions

- `run_single()`: Process a single image
- `run_batch()`: Process multiple images in batch

## Troubleshooting

### NumPy Compatibility Issues

If you encounter NumPy compatibility warnings:

```bash
pip install "numpy<2.0"
```

### CUDA Issues

The package works on both CPU and GPU. For GPU usage, ensure PyTorch is installed with CUDA support.

### Model Loading Issues

- Ensure model files are compatible with the specified model type
- Check that model paths are correct and accessible
- For Faster R-CNN, ensure the model has the expected structure

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{traditional_counterfactuals,
  title={Traditional Counterfactuals: A Python package for generating counterfactual explanations for object detection models},
  author={Günel Aghakishiyeva},
  year={2024},
  url={repo_link}
}
```

## Acknowledgments

- PyTorch team for the deep learning framework
- scikit-image team for image processing tools
- OpenCV team for computer vision utilities
