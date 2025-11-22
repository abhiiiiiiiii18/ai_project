# Vehicle Detection and Classification from Dashcam Videos

A real-time vehicle detection and classification system using YOLOv8 deep learning model. This system processes dashcam videos to detect and classify vehicles (cars, trucks, buses, motorcycles, bicycles) with annotated output videos showing bounding boxes and statistics.

## Features

- 🚗 **Multi-class Vehicle Detection**: Detects cars, trucks, buses, motorcycles, and bicycles
- 🎯 **High Accuracy**: Uses state-of-the-art YOLOv8 object detection model
- 📊 **Real-time Statistics**: Displays vehicle counts and FPS during processing
- 🎨 **Visual Annotations**: Color-coded bounding boxes with confidence scores
- 📈 **Reports & Charts**: Generates detailed reports and visualization charts
- ⚡ **GPU Acceleration**: Supports CUDA for faster processing
- 🎬 **Flexible Processing**: Batch processing with frame skipping options

## Installation

### Prerequisites

- Python 3.8 or higher
- (Optional) CUDA-capable GPU for faster processing

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

The first time you run the system, YOLOv8 will automatically download the pre-trained model weights (~6MB for nano model).

## Usage

### Basic Usage

Process a dashcam video:
```bash
python main.py input_video.mp4
```

This will create an annotated output video in the `output/videos/` directory.

### Advanced Options

**Specify output path:**
```bash
python main.py input_video.mp4 -o my_output.mp4
```

**Display video while processing:**
```bash
python main.py input_video.mp4 --display
```

**Use a larger, more accurate model:**
```bash
python main.py input_video.mp4 -m yolov8m.pt
```

**Adjust confidence threshold:**
```bash
python main.py input_video.mp4 --confidence 0.6
```

**Process every 2nd frame for faster processing:**
```bash
python main.py input_video.mp4 --frame-skip 2
```

**Generate reports and charts:**
```bash
python main.py input_video.mp4 --report --charts
```

**Disable GPU (use CPU only):**
```bash
python main.py input_video.mp4 --no-gpu
```

### Command-Line Options

```
positional arguments:
  input                 Path to input video file

optional arguments:
  -h, --help            Show help message
  -o, --output PATH     Path to output video file
  -m, --model MODEL     YOLOv8 model (yolov8n/s/m/l/x.pt)
  -c, --confidence NUM  Confidence threshold (default: 0.4)
  --frame-skip N        Process every Nth frame (default: 1)
  --display             Display video while processing
  --report              Generate detection report
  --charts              Generate visualization charts
  --no-gpu              Disable GPU acceleration
```

## Configuration

Edit `config.py` to customize:

- **Model selection**: Choose between YOLOv8n (fastest) to YOLOv8x (most accurate)
- **Detection thresholds**: Adjust confidence and IOU thresholds
- **Vehicle classes**: Modify which vehicle types to detect
- **Colors**: Customize bounding box colors for each vehicle type
- **Output settings**: Change video codec, resolution, frame rate

## Output

The system generates:

1. **Annotated Video** (`output/videos/`): Video with bounding boxes, labels, and real-time statistics
2. **Detection Report** (`output/reports/`): Text file with detailed statistics
3. **Charts** (`output/charts/`): Bar charts and pie charts showing detection distributions

## Performance

Processing speed depends on:
- Hardware (GPU vs CPU)
- Model size (nano is fastest, x is most accurate)
- Video resolution
- Frame skip setting

**Typical performance:**
- **With GPU**: 30-60 FPS (real-time or faster)
- **With CPU**: 5-15 FPS

## Vehicle Classes

The system detects and classifies:

| Class | Description | Color |
|-------|-------------|-------|
| Car | Passenger vehicles | Green |
| Truck | Heavy trucks | Red |
| Bus | Buses | Orange |
| Motorcycle | Motorcycles, scooters | Blue |
| Bicycle | Bicycles | Cyan |

## Examples

### Example Output

After processing, you'll see:
- Bounding boxes around detected vehicles
- Vehicle type labels with confidence scores
- Real-time statistics overlay showing counts by type
- Processing FPS

### Sample Commands

**Quick test with display:**
```bash
python main.py dashcam.mp4 --display --frame-skip 2
```

**High-quality processing with full reports:**
```bash
python main.py dashcam.mp4 -m yolov8l.pt --report --charts
```

**Fast processing for long videos:**
```bash
python main.py long_video.mp4 --frame-skip 3 -m yolov8n.pt
```

## Troubleshooting

**Issue**: "CUDA out of memory" error
- **Solution**: Use `--no-gpu` flag or use a smaller model (yolov8n.pt)

**Issue**: Slow processing speed
- **Solution**: Increase `--frame-skip` value or use GPU acceleration

**Issue**: Too many false detections
- **Solution**: Increase confidence threshold with `--confidence 0.6`

**Issue**: Missing detections
- **Solution**: Decrease confidence threshold or use a larger model

## System Requirements

**Minimum:**
- CPU: Intel Core i5 or equivalent
- RAM: 8GB
- Storage: 2GB free space

**Recommended:**
- CPU: Intel Core i7 or equivalent
- RAM: 16GB
- GPU: NVIDIA GPU with 4GB+ VRAM (CUDA support)
- Storage: 5GB free space

## License

This project uses:
- **Ultralytics YOLOv8**: AGPL-3.0 license
- **OpenCV**: Apache 2.0 license
- **PyTorch**: BSD-style license

## Acknowledgments

- YOLOv8 by [Ultralytics](https://github.com/ultralytics/ultralytics)
- Pre-trained on COCO dataset

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review the configuration options in `config.py`
3. Ensure all dependencies are correctly installed

---

**Note**: This system is designed for dashcam footage analysis. Performance may vary with different video types, lighting conditions, and camera angles.
