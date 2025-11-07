"""
Skyterra Crop Classifier MCP Server

Multi-temporal crop classification using TerraTorch and Prithvi foundation models.
"""

__version__ = "0.1.0"

from .inference import CropClassifier, get_crop_classes, CROP_CLASSES

__all__ = ["CropClassifier", "get_crop_classes", "CROP_CLASSES"]
