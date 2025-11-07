# Skyterra Crop Classifier MCP Server

A Model Context Protocol (MCP) server for multi-temporal crop classification using TerraTorch and NASA-IBM's Prithvi foundation models.

## Overview

This MCP server provides AI agents with the ability to classify satellite imagery into 13 different crop types using deep learning models trained on multi-temporal data. The system uses the Prithvi-EO-v2-300 geospatial foundation model with UperNet decoder for semantic segmentation.

### Crop Classes

The model classifies pixels into 13 crop types:

0. Natural Vegetation
1. Forest
2. Corn
3. Soybeans
4. Wetlands
5. Developed/Barren
6. Open Water
7. Winter Wheat
8. Alfalfa
9. Fallow/Idle Cropland
10. Cotton
11. Sorghum
12. Other

### Input Requirements

- **Format**: GeoTIFF with spatial reference
- **Bands**: 18 bands total (6 spectral bands × 3 temporal observations)
  - Spectral: BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2
  - Temporal: Early season, mid-season, late season
- **Resolution**: 30m (HLS/Landsat-compatible)
- **Tile size**: Supports any size (tiled inference with 224×224 tiles)

### Output Formats

- **Classification raster** (`*_pred.tif`): Single-band GeoTIFF with class IDs (0-12)
- **Visualization** (`*_visualization.png`): RGB image with classification overlay

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended) or CPU fallback
- `uv` package manager ([install here](https://github.com/astral-sh/uv))

### Install with uv

1. Clone or download this repository:

```bash
cd skyterra-crop-classifier-mcp
```

2. Create virtual environment and install dependencies:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

### Install TerraTorch

TerraTorch is not available on PyPI and must be installed from GitHub:

```bash
uv pip install git+https://github.com/IBM/terratorch.git
```

### GPU Support

For CUDA support, ensure PyTorch is installed with CUDA:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Configuration

### MCP Server Configuration

The server requires two main parameters:

1. **Checkpoint path**: Path to the trained model checkpoint (`.ckpt` file)
2. **Config path** (optional): Path to YAML configuration file

### For Claude Desktop

Add to your Claude Desktop configuration file:

**macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

**Windows**: `%APPDATA%/Claude/claude_desktop_config.json`

**Linux**: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "skyterra-crop-classifier": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/skyterra-crop-classifier-mcp",
        "run",
        "skyterra-crop-mcp",
        "--checkpoint",
        "/absolute/path/to/checkpoint.ckpt"
      ]
    }
  }
}
```

### With Optional Config File

```json
{
  "mcpServers": {
    "skyterra-crop-classifier": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/skyterra-crop-classifier-mcp",
        "run",
        "skyterra-crop-mcp",
        "--checkpoint",
        "/absolute/path/to/checkpoint.ckpt",
        "--config",
        "/absolute/path/to/config.yaml"
      ]
    }
  }
}
```

## Usage

### Available Tools

The MCP server exposes three tools:

#### 1. `classify_crop_image`

Classify a single multi-temporal satellite image.

**Parameters:**
- `image_path` (required): Path to input GeoTIFF file
- `output_dir` (optional): Output directory (default: `./output`)
- `visualize` (optional): Create visualization (default: `true`)

**Example request to Claude:**
```
Please classify the crop image at /path/to/image.tif and save the results to /path/to/output
```

**Returns:**
- Classification GeoTIFF with crop class IDs
- Statistics (dominant class, class distribution, pixel counts)
- Optional visualization PNG

#### 2. `classify_crop_directory`

Batch classify all TIFF files in a directory.

**Parameters:**
- `input_dir` (required): Directory with input TIFF files
- `output_dir` (optional): Output directory (default: `./output`)
- `visualize` (optional): Create visualizations (default: `false`)

**Example request to Claude:**
```
Please classify all crop images in /path/to/images and save to /path/to/output
```

**Returns:**
- List of processed files
- List of failed files (if any)
- Processing summary

#### 3. `get_crop_classes`

Get information about the 13 crop classes and model details.

**Parameters:** None

**Example request to Claude:**
```
What crop classes can you classify?
```

**Returns:**
- List of 13 crop classes with descriptions
- Model information (backbone, decoder, bands, resolution)

## Example Workflow

### Single Image Classification

```
User: I have a satellite image at /data/field_2024.tif. Can you classify the crops?

Claude: [Uses classify_crop_image tool]

User: What's the dominant crop type?

Claude: According to the classification, the dominant crop is Corn, covering 45.3%
        of the area (12,456 pixels). Soybeans are the second most common at 32.1%.
```

### Batch Processing

```
User: Please classify all images in /data/fields_2024/ and save to /data/results/

Claude: [Uses classify_crop_directory tool]

        I've processed 15 images successfully:
        - field_001.tif → field_001_pred.tif
        - field_002.tif → field_002_pred.tif
        ...

        All results saved to /data/results/
```

### Class Information

```
User: What crop types can you detect?

Claude: [Uses get_crop_classes tool]

        I can classify 13 different crop types:
        0. Natural Vegetation
        1. Forest
        2. Corn
        3. Soybeans
        ...
```

## Model Information

### Architecture

- **Backbone**: Prithvi-EO-v2-300 with temporal location encoding
- **Decoder**: UperNet with 256 channels
- **Input**: 6 spectral bands × 3 temporal frames = 18 channels
- **Output**: 13 crop classes (semantic segmentation)
- **Inference**: Tiled processing with 224×224 tiles, 50% overlap

### Performance

- **GPU**: ~2-5 seconds per 224×224 tile (depends on GPU)
- **CPU**: ~10-30 seconds per 224×224 tile (fallback mode)
- **Memory**: ~4-6GB GPU VRAM or ~8GB RAM (CPU mode)

### Device Support

The server automatically detects and uses:
- CUDA GPU if available (recommended)
- CPU fallback if no GPU detected

You can check which device is being used in the server logs when the model loads.

## Troubleshooting

### Model Loading Errors

**Error**: `Checkpoint file not found`
- Verify the checkpoint path is absolute and correct
- Check file permissions

**Error**: `CUDA out of memory`
- Try smaller images
- Use CPU mode by removing CUDA
- Reduce batch processing

### Input File Errors

**Error**: `Expected 18 bands, got X`
- Verify input has correct band structure (6 spectral × 3 temporal)
- Check band ordering

**Error**: `No TIFF files found`
- Check directory path is correct
- Verify files have `.tif` or `.tiff` extension

### Installation Issues

**Error**: `ModuleNotFoundError: No module named 'terratorch'`
```bash
uv pip install git+https://github.com/IBM/terratorch.git
```

**Error**: `torch not compiled with CUDA`
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Development

### Project Structure

```
skyterra-crop-classifier-mcp/
├── pyproject.toml              # Project configuration
├── README.md                   # This file
├── src/
│   └── skyterra_crop_mcp/
│       ├── __init__.py         # Package exports
│       ├── inference.py        # Inference logic
│       └── server.py           # MCP server implementation
└── examples/
    └── config.json             # Example MCP configuration
```

### Testing Locally

Run the server directly for testing:

```bash
python -m skyterra_crop_mcp.server \
  --checkpoint /path/to/checkpoint.ckpt \
  --config /path/to/config.yaml
```

### Adding Custom Configuration

Create a YAML config file with model parameters:

```yaml
bands: ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
num_frames: 3
backbone: "prithvi_eo_v2_300_tl"
decoder: "UperNetDecoder"
neck_indices: [5, 11, 17, 23]
num_classes: 13
class_weights: [0.386, 0.661, 0.548, ...]  # 13 values
```

## License

This project builds on TerraTorch and Prithvi models. Please refer to their respective licenses:
- [TerraTorch](https://github.com/IBM/terratorch)
- [Prithvi](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M)

## Citation

If you use this tool in research, please cite the Prithvi and TerraTorch projects:

```bibtex
@article{prithvi2024,
  title={Prithvi-EO 2.0: A Foundation Model for Earth Observation},
  author={IBM and NASA},
  year={2024}
}
```

## Support

For issues and questions:
- TerraTorch: https://github.com/IBM/terratorch/issues
- MCP Protocol: https://modelcontextprotocol.io

## Changelog

### v0.1.0 (2024)
- Initial release
- Three MCP tools: classify_crop_image, classify_crop_directory, get_crop_classes
- CPU fallback support
- Automatic device detection
- 13 crop class classification
# skyterra-crop-classifier-mcp
