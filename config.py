MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45
INPUT_SIZE = 640

VEHICLE_CLASSES = {
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
    1: 'bicycle'
}

VEHICLE_CATEGORIES = {
    'light_vehicles': ['car', 'bicycle'],
    'two_wheelers': ['motorcycle', 'bicycle'],
    'heavy_vehicles': ['bus', 'truck']
}

VEHICLE_COLORS = {
    'car': (0, 255, 0),
    'motorcycle': (255, 0, 0),
    'bus': (0, 165, 255),
    'truck': (0, 0, 255),
    'bicycle': (255, 255, 0)
}

FRAME_SKIP = 1
OUTPUT_CODEC = 'mp4v'
OUTPUT_FPS = 30
DISPLAY_CONFIDENCE = True

OUTPUT_DIR = "output"
ANNOTATED_VIDEO_DIR = "output/videos"
REPORTS_DIR = "output/reports"
CHARTS_DIR = "output/charts"

USE_GPU = True
MAX_DET = 300
