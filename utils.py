import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


def validate_video_file(video_path: str) -> bool:
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file: {video_path}")
        return False
    
    cap.release()
    return True


def get_video_properties(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    
    properties = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return properties


def create_output_dirs(base_dir: str = "output") -> None:
    dirs = [
        base_dir,
        os.path.join(base_dir, "videos"),
        os.path.join(base_dir, "reports"),
        os.path.join(base_dir, "charts")
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)


def resize_frame(frame: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
    height, width = frame.shape[:2]
    
    scale = min(max_width / width, max_height / height, 1.0)
    
    if scale < 1.0:
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    return frame


def calculate_fps(start_time: float, end_time: float, frame_count: int) -> float:
    elapsed_time = end_time - start_time
    if elapsed_time > 0:
        return frame_count / elapsed_time
    return 0.0


def format_time(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def get_output_path(input_path: str, output_dir: str, suffix: str = "_annotated") -> str:
    input_file = Path(input_path)
    output_filename = f"{input_file.stem}{suffix}{input_file.suffix}"
    return os.path.join(output_dir, output_filename)
