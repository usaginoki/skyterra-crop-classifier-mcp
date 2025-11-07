"""
MCP Server for Skyterra Crop Classifier

Provides tools for multi-temporal crop classification using TerraTorch and Prithvi models.
"""

import os
from typing import Optional
from pathlib import Path

from fastmcp import FastMCP

from .inference import CropClassifier, get_crop_classes


# Global state for lazy loading
_classifier: Optional[CropClassifier] = None
_checkpoint_path: Optional[str] = None
_config_path: Optional[str] = None


def _ensure_classifier() -> CropClassifier:
    """Lazy load the classifier on first use."""
    global _classifier
    if _classifier is None:
        if _checkpoint_path is None:
            raise RuntimeError("Checkpoint path not set. Server not initialized properly.")

        print(f"Loading model from checkpoint: {_checkpoint_path}")
        _classifier = CropClassifier(
            checkpoint_path=_checkpoint_path,
            config_path=_config_path,
        )
    return _classifier


# Initialize FastMCP server
mcp = FastMCP("skyterra-crop-classifier")


@mcp.tool()
def classify_crop_image(
    image_path: str,
    output_dir: str = "./output",
    visualize: bool = True
) -> str:
    """
    Classify a single multi-temporal satellite image for crop types.

    Input should be a GeoTIFF with 18 bands (6 spectral bands × 3 temporal frames).
    Returns classification results with 13 crop classes and optional visualization.

    Args:
        image_path: Path to input GeoTIFF file (18 bands: 6 spectral × 3 temporal)
        output_dir: Directory to save outputs (default: ./output)
        visualize: Create RGB visualization with classification overlay (default: true)

    Returns:
        Formatted classification results with statistics and output paths
    """
    classifier = _ensure_classifier()

    if not os.path.exists(image_path):
        return f"Error: Image file not found: {image_path}"

    # Run classification
    result = classifier.classify_image(
        image_path=image_path,
        output_dir=output_dir,
        visualize=visualize,
    )

    # Format response
    if result["status"] == "success":
        response = f"""✓ Classification completed successfully

**Input:** {image_path}
**Output:** {result['prediction_path']}
**Processing time:** {result['processing_time_seconds']:.2f} seconds

**Classification Statistics:**
- Total pixels: {result['statistics']['total_pixels']:,}
- Dominant class: {result['statistics']['dominant_class']}

**Class Distribution:**
"""
        for class_name, stats in result['statistics']['class_distribution'].items():
            response += f"- {class_name}: {stats['percentage']:.2f}% ({stats['pixels']:,} pixels)\n"

        if result.get('visualization_path'):
            response += f"\n**Visualization:** {result['visualization_path']}"

        return response
    else:
        return f"✗ Classification failed: {result.get('error', 'Unknown error')}"


@mcp.tool()
def classify_crop_directory(
    input_dir: str,
    output_dir: str = "./output",
    visualize: bool = False
) -> str:
    """
    Batch classify all TIFF files in a directory.

    Processes multiple multi-temporal satellite images and generates predictions.
    Useful for processing large datasets efficiently.

    Args:
        input_dir: Directory containing input GeoTIFF files
        output_dir: Directory to save outputs (default: ./output)
        visualize: Create visualizations for all images (default: false for batch processing)

    Returns:
        Processing summary with list of processed and failed files
    """
    classifier = _ensure_classifier()

    if not os.path.exists(input_dir):
        return f"Error: Input directory not found: {input_dir}"

    # Run batch classification
    result = classifier.classify_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        visualize=visualize,
    )

    # Format response
    if result["status"] == "success":
        response = f"""✓ Batch classification completed

**Input directory:** {input_dir}
**Output directory:** {result['output_dir']}
**Total processing time:** {result['total_processing_time_seconds']:.2f} seconds

**Summary:**
- Processed successfully: {len(result['processed_files'])}
- Failed: {len(result['failed_files'])}

"""
        if result['processed_files']:
            response += "**Processed files:**\n"
            for file_info in result['processed_files']:
                response += f"- {os.path.basename(file_info['input'])} → {os.path.basename(file_info['output'])}\n"

        if result['failed_files']:
            response += "\n**Failed files:**\n"
            for file_info in result['failed_files']:
                response += f"- {os.path.basename(file_info['input'])}: {file_info['error']}\n"

        return response
    else:
        return f"✗ Batch classification failed: {result.get('error', 'Unknown error')}"


@mcp.tool()
def get_crop_classes() -> str:
    """
    Get information about the 13 crop classes used in classification.

    Returns class IDs, names, and descriptions for all crop types, plus model information.

    Returns:
        Formatted information about crop classes and model details
    """
    classes = get_crop_classes()

    response = "**Crop Classification Classes (13 classes):**\n\n"
    for cls in classes:
        response += f"{cls['id']}. **{cls['name']}**: {cls['description']}\n"

    response += "\n**Model Information:**\n"
    response += "- Backbone: Prithvi-EO-v2-300 (NASA-IBM geospatial foundation model)\n"
    response += "- Decoder: UperNet\n"
    response += "- Input bands: BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2\n"
    response += "- Temporal frames: 3 (early, mid, late season)\n"
    response += "- Spatial resolution: 30m (HLS data)\n"
    response += "- Input format: GeoTIFF with 18 bands (6 spectral × 3 temporal)\n"

    return response


def main():
    """Main entry point for the MCP server."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Skyterra Crop Classifier MCP Server"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.ckpt file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML config file",
    )

    args = parser.parse_args()

    # Validate paths
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return 1

    if args.config and not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        return 1

    # Set global paths for lazy loading
    global _checkpoint_path, _config_path
    _checkpoint_path = args.checkpoint
    _config_path = args.config

    print(f"Starting Skyterra Crop Classifier MCP Server")
    print(f"Checkpoint: {_checkpoint_path}")
    if _config_path:
        print(f"Config: {_config_path}")
    print("Server ready!")

    # Run the server
    mcp.run()

    return 0


if __name__ == "__main__":
    exit(main())
