"""
Inference module for multi-temporal crop classification using TerraTorch.
Extracted and refactored from the original training pipeline.
"""

import os
import glob
from typing import List, Dict, Optional, Tuple
import time

import numpy as np
import torch
import rasterio
import rioxarray
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

from terratorch.tasks import SemanticSegmentationTask
from terratorch.tasks.tiled_inference import tiled_inference


# Crop class definitions
CROP_CLASSES = [
    {"id": 0, "name": "Natural Vegetation", "description": "Natural vegetation areas"},
    {"id": 1, "name": "Forest", "description": "Forest land"},
    {"id": 2, "name": "Corn", "description": "Corn cropland"},
    {"id": 3, "name": "Soybeans", "description": "Soybean cropland"},
    {"id": 4, "name": "Wetlands", "description": "Wetland areas"},
    {"id": 5, "name": "Developed/Barren", "description": "Developed or barren land"},
    {"id": 6, "name": "Open Water", "description": "Open water bodies"},
    {"id": 7, "name": "Winter Wheat", "description": "Winter wheat cropland"},
    {"id": 8, "name": "Alfalfa", "description": "Alfalfa cropland"},
    {"id": 9, "name": "Fallow/Idle Cropland", "description": "Fallow or idle cropland"},
    {"id": 10, "name": "Cotton", "description": "Cotton cropland"},
    {"id": 11, "name": "Sorghum", "description": "Sorghum cropland"},
    {"id": 12, "name": "Other", "description": "Other crop types"},
]

# Default class weights from training
DEFAULT_CLASS_WEIGHTS = [
    0.386375, 0.661126, 0.548184, 0.640482, 0.876862, 0.925186,
    3.249462, 1.542289, 2.175141, 2.272419, 3.062762, 3.626097, 1.198702
]

# Default model configuration
DEFAULT_BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
DEFAULT_NUM_FRAMES = 3
DEFAULT_BACKBONE = "prithvi_eo_v2_300_tl"
DEFAULT_DECODER = "UperNetDecoder"
DEFAULT_NECK_INDICES = [5, 11, 17, 23]  # For prithvi_eo_v2_300


class CropClassifier:
    """
    Multi-temporal crop classification using TerraTorch and Prithvi foundation models.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize the crop classifier.

        Args:
            checkpoint_path: Path to model checkpoint (.ckpt file)
            config_path: Optional path to YAML config file
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path

        # Auto-detect device with CPU fallback
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # Load configuration
        if config_path and os.path.exists(config_path):
            self.config = self._load_config(config_path)
        else:
            self.config = self._default_config()

        # Load model
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

        print("Model loaded successfully!")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config

    def _default_config(self) -> Dict:
        """Return default model configuration."""
        return {
            "bands": DEFAULT_BANDS,
            "num_frames": DEFAULT_NUM_FRAMES,
            "backbone": DEFAULT_BACKBONE,
            "decoder": DEFAULT_DECODER,
            "neck_indices": DEFAULT_NECK_INDICES,
            "num_classes": len(CROP_CLASSES),
            "class_weights": DEFAULT_CLASS_WEIGHTS,
        }

    def _load_model(self) -> SemanticSegmentationTask:
        """Load the model from checkpoint."""
        # Extract model parameters from config
        bands = self.config.get("bands", DEFAULT_BANDS)
        num_frames = self.config.get("num_frames", DEFAULT_NUM_FRAMES)
        backbone = self.config.get("backbone", DEFAULT_BACKBONE)
        decoder = self.config.get("decoder", DEFAULT_DECODER)
        neck_indices = self.config.get("neck_indices", DEFAULT_NECK_INDICES)
        num_classes = self.config.get("num_classes", len(CROP_CLASSES))
        class_weights = self.config.get("class_weights", DEFAULT_CLASS_WEIGHTS)

        # Backbone arguments
        backbone_args = dict(
            backbone_pretrained=True,
            backbone=backbone,
            backbone_coords_encoding=["time", "location"],
            backbone_bands=bands,
            backbone_num_frames=num_frames,
        )

        # Decoder arguments
        decoder_args = dict(
            decoder=decoder,
            decoder_channels=256,
            decoder_scale_modules=True,
        )

        # Neck configuration
        necks = [
            dict(
                name="SelectIndices",
                indices=neck_indices,
            ),
            dict(
                name="ReshapeTokensToImage",
                effective_time_dim=num_frames,
            )
        ]

        # Model arguments
        model_args = dict(
            **backbone_args,
            **decoder_args,
            num_classes=num_classes,
            head_dropout=0.1,
            necks=necks,
            rescale=True,
        )

        # Create model
        model = SemanticSegmentationTask(
            model_args=model_args,
            plot_on_val=False,
            class_weights=class_weights,
            loss="ce",
            ignore_index=-1,
            freeze_backbone=False,
            freeze_decoder=False,
            model_factory="EncoderDecoderFactory",
        )

        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['state_dict'])

        return model

    def classify_image(
        self,
        image_path: str,
        output_dir: str,
        visualize: bool = True
    ) -> Dict:
        """
        Classify a single multi-temporal satellite image.

        Args:
            image_path: Path to input GeoTIFF file
            output_dir: Directory to save outputs
            visualize: Whether to create visualization

        Returns:
            Dictionary with output paths and statistics
        """
        start_time = time.time()

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        base_name = os.path.splitext(os.path.basename(image_path))[0]

        try:
            print(f"Processing: {base_name}")

            # Load and preprocess input
            input_data = rioxarray.open_rasterio(image_path)
            input_array = input_data.to_numpy()

            # Normalize
            input_array = (input_array - input_array.mean()) / input_array.std()

            # Reshape to (1, 6, 3, height, width)
            input_array = input_array.reshape(6, 3, input_array.shape[-2], input_array.shape[-1])
            input_tensor = torch.tensor(input_array, dtype=torch.float, device=self.device).unsqueeze(0)

            print(f"Input shape: {input_tensor.shape}")

            # Run inference
            print("Running inference...")
            prediction = self._tiled_inference(input_tensor)

            # Get argmax prediction (class with highest probability)
            prediction_argmax = prediction[0].argmax(dim=0)

            # Save prediction as GeoTIFF
            pred_path = os.path.join(output_dir, f"{base_name}_pred.tif")
            self._save_prediction(prediction_argmax, image_path, pred_path)
            print(f"Saved prediction: {pred_path}")

            # Create visualization
            viz_path = None
            if visualize:
                viz_path = os.path.join(output_dir, f"{base_name}_visualization.png")
                self._create_visualization(image_path, prediction_argmax, viz_path, base_name)
                print(f"Saved visualization: {viz_path}")

            # Calculate statistics
            stats = self._calculate_statistics(prediction_argmax)

            processing_time = time.time() - start_time

            return {
                "status": "success",
                "prediction_path": pred_path,
                "visualization_path": viz_path,
                "statistics": stats,
                "processing_time_seconds": processing_time,
            }

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
            return {
                "status": "error",
                "error": str(e),
                "processing_time_seconds": time.time() - start_time,
            }

    def classify_directory(
        self,
        input_dir: str,
        output_dir: str,
        visualize: bool = False
    ) -> Dict:
        """
        Classify all TIFF files in a directory.

        Args:
            input_dir: Directory containing input TIFF files
            output_dir: Directory to save outputs
            visualize: Whether to create visualizations

        Returns:
            Dictionary with processing summary
        """
        start_time = time.time()

        # Find all TIFF files
        tiff_extensions = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
        input_files = []
        for ext in tiff_extensions:
            input_files.extend(glob.glob(os.path.join(input_dir, ext)))

        if not input_files:
            return {
                "status": "error",
                "error": f"No TIFF files found in {input_dir}",
                "processed_files": [],
                "failed_files": [],
            }

        print(f"Found {len(input_files)} files to process")

        processed_files = []
        failed_files = []

        for input_file in input_files:
            result = self.classify_image(input_file, output_dir, visualize)

            if result["status"] == "success":
                processed_files.append({
                    "input": input_file,
                    "output": result["prediction_path"],
                    "visualization": result.get("visualization_path"),
                })
            else:
                failed_files.append({
                    "input": input_file,
                    "error": result.get("error"),
                })

        total_time = time.time() - start_time

        return {
            "status": "success",
            "processed_files": processed_files,
            "failed_files": failed_files,
            "output_dir": output_dir,
            "total_processing_time_seconds": total_time,
        }

    def _tiled_inference(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Run tiled inference on input tensor."""
        def model_forward(x, **kwargs):
            return self.model(x, **kwargs).output

        prediction = tiled_inference(
            model_forward,
            input_tensor,
            out_channels=len(CROP_CLASSES),
            h_crop=224,
            w_crop=224,
            h_stride=112,
            w_stride=112,
            average_patches=True,
            verbose=False
        )

        return prediction

    def _save_prediction(
        self,
        prediction: torch.Tensor,
        input_file: str,
        output_file: str
    ):
        """Save prediction as GeoTIFF with spatial reference."""
        # Get spatial information from input
        with rasterio.open(input_file) as src:
            transform = src.transform
            crs = src.crs

        # Convert to numpy
        pred_np = prediction.cpu().numpy() if prediction.is_cuda else prediction.numpy()

        if pred_np.ndim != 2:
            raise ValueError(f"Expected 2D array, got {pred_np.ndim}D with shape {pred_np.shape}")

        height, width = pred_np.shape

        # Save as uint8 (class IDs are 0-12)
        with rasterio.open(
            output_file,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype='uint8',
            crs=crs,
            transform=transform,
            compress='lzw'
        ) as dst:
            dst.write(pred_np.astype('uint8'), 1)

    def _create_visualization(
        self,
        input_file: str,
        prediction: torch.Tensor,
        output_file: str,
        base_name: str
    ):
        """Create RGB visualization with classification overlay."""
        # Load input
        fp = rioxarray.open_rasterio(input_file)

        # Convert prediction to numpy
        pred_np = prediction.cpu().numpy() if prediction.is_cuda else prediction.numpy()

        # Create figure
        f, ax = plt.subplots(1, 2, figsize=(12, 6))

        # RGB visualization (bands 2, 1, 0 = RED, GREEN, BLUE)
        if fp.shape[0] >= 3:
            rgb_bands = [2, 1, 0]
            rgb_data = fp[rgb_bands] + 0.10  # Brightness adjustment
            rgb_data.plot.imshow(rgb="band", ax=ax[0])
            ax[0].set_title(f"Input RGB - {base_name}")
            ax[0].axis('off')

            # Prediction visualization
            im = ax[1].imshow(pred_np, cmap='tab20', vmin=0, vmax=12)
            ax[1].set_title(f"Crop Classification - {base_name}")
            ax[1].axis('off')
            plt.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()

    def _calculate_statistics(self, prediction: torch.Tensor) -> Dict:
        """Calculate classification statistics."""
        pred_np = prediction.cpu().numpy() if prediction.is_cuda else prediction.numpy()

        total_pixels = pred_np.size
        unique, counts = np.unique(pred_np, return_counts=True)

        class_distribution = {}
        for class_id, count in zip(unique, counts):
            if 0 <= class_id < len(CROP_CLASSES):
                class_name = CROP_CLASSES[class_id]["name"]
                class_distribution[class_name] = {
                    "pixels": int(count),
                    "percentage": float(count / total_pixels * 100)
                }

        # Find dominant class
        dominant_idx = counts.argmax()
        dominant_class_id = unique[dominant_idx]
        dominant_class = CROP_CLASSES[dominant_class_id]["name"] if 0 <= dominant_class_id < len(CROP_CLASSES) else "Unknown"

        return {
            "total_pixels": int(total_pixels),
            "class_distribution": class_distribution,
            "dominant_class": dominant_class,
        }


def get_crop_classes() -> List[Dict]:
    """Return information about crop classes."""
    return CROP_CLASSES
