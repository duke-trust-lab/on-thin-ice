"""
Faster R-CNN model builder for traditional counterfactuals.

This module provides the model builder function for Faster R-CNN models
used in the counterfactual generation system.
"""

import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def get_fasterrcnn_model(num_classes: int):
    """
    Create a Faster R-CNN model with the specified number of classes.
    
    Args:
        num_classes: Number of output classes
        
    Returns:
        Configured Faster R-CNN model
    """
    # Load a pre-trained model
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    
    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head with a new one
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model
