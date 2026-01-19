# Car Detection and Brand Identification

This project uses YOLO object detection and LLaVA vision-language model to detect vehicles in Google Street View images and identify their brands. It processes GeoJSON files containing house locations, downloads Street View images, detects cars, and identifies their brands.

## Features

- 🚗 Detects vehicles (cars, motorcycles, buses, trucks) using YOLOv8
- 🏷️ Identifies car brands using LLaVA vision-language model
- 🗺️ Processes GeoJSON files with house locations
- 📸 Downloads Google Street View images
- 🎨 Draws bounding boxes and labels on detected vehicles
- 📊 Generates statistics and JSON results

## Prerequisites

- Python 3.8 or higher
- Google Street View API key
- CUDA-capable GPU (recommended for faster processing)

## Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd car_detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download YOLO Model

Download the YOLOv8 nano model (recommended for speed):

```bash
# The model will be automatically downloaded on first use, or you can download manually:
# Visit: https://github.com/ultralytics/assets/releases
# Download yolov8n.pt and place it in the project root directory
```

Alternatively, the model will be automatically downloaded when you first run the script, but you can also download it manually from the [Ultralytics releases page](https://github.com/ultralytics/assets/releases).

### 5. Get Your GeoJSON File

You need to download a GeoJSON file containing street/house locations from **Overpass Turbo**:

1. Go to [Overpass Turbo](https://overpass-turbo.eu/)
2. Use the following query template to find houses/buildings in your area:

```overpass
[out:json][timeout:25];
(
  way["building"]["addr:street"]({{bbox}});
  relation["building"]["addr:street"]({{bbox}});
);
out center;
```

3. Adjust the bounding box on the map to your desired area
4. Click "Run" to execute the query
5. Click "Export" → "GeoJSON" to download your file
6. Save the file in the project root directory (e.g., `eucalyptus.geojson`, `amberwood.geojson`)

**Note:** Make sure your GeoJSON file has the following structure:
- Features with `geometry.coordinates` in `[lng, lat]` format
- Properties with `addr:housenumber` and `addr:street`

### 6. Configure Google Street View API Key

1. Get a Google Street View API key from the [Google Cloud Console](https://console.cloud.google.com/)
2. Enable the Street View Static API
3. Open `main.py` and replace the `API_KEY` variable with your own key:

```python
API_KEY = "YOUR_API_KEY_HERE"
```

## Usage

1. Update the GeoJSON filename in `main.py` (line ~284):

```python
geojson_file = "your_geojson_file.geojson"
```

2. Run the script:

```bash
python main.py
```

The script will:
- Load the GeoJSON file
- For each house location:
  - Download a Street View image
  - Detect vehicles using YOLO
  - Identify car brands using LLaVA
  - Draw bounding boxes and labels on the image
  - Save annotated images with `_detections.jpg` suffix
- Generate statistics and save results to `car_detection_results.json`

## Output Files

- **Original Street View images**: `streetview_{index}_{housenumber}.jpg`
- **Annotated images with detections**: `streetview_{index}_{housenumber}_detections.jpg`
- **Cropped car images**: `streetview_{index}_{housenumber}_car_{n}.jpg`
- **Results JSON**: `car_detection_results.json`

## Model Information

- **YOLO Model**: YOLOv8n (nano) - Fast and lightweight for vehicle detection
- **LLaVA Model**: `llava-hf/llava-1.5-7b-hf` - For car brand identification
- **Vehicle Classes Detected**: Car (class 2), Motorcycle (class 3), Bus (class 5), Truck (class 7)

## Requirements

- `transformers` - For LLaVA model
- `Pillow` - For image processing
- `torch` - PyTorch for deep learning
- `ultralytics` - For YOLO models
- `requests` - For API calls (usually included with Python)
- `numpy` - For array operations (usually included with Python)

## Notes

- The first run will download the LLaVA model (~13GB), which may take some time
- Processing time depends on the number of houses and available GPU
- Google Street View API has usage limits - check your quota
- The script saves all intermediate images for debugging and verification

## Troubleshooting

- **Model download issues**: Ensure you have sufficient disk space (~15GB for models)
- **API errors**: Verify your Google Street View API key is valid and has quota remaining
- **Memory errors**: Use a smaller YOLO model or process fewer houses at a time
- **No Street View available**: Some locations may not have Street View coverage

## License

[Add your license here]
