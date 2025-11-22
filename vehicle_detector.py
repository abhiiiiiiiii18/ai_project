import torch
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict
import config


class VehicleDetector:
    
    def __init__(self, model_name: str = None, confidence_threshold: float = None):
        self.model_name = model_name or config.MODEL_NAME
        self.confidence_threshold = confidence_threshold or config.CONFIDENCE_THRESHOLD
        self.iou_threshold = config.IOU_THRESHOLD
        self.vehicle_classes = config.VEHICLE_CLASSES
        
        print(f"Loading YOLOv8 model: {self.model_name}")
        self.model = YOLO(self.model_name)
        
        self.device = 'cuda' if config.USE_GPU and torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        if self.device == 'cuda':
            self.model.to(self.device)
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            max_det=config.MAX_DET,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                box = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                
                if class_id in self.vehicle_classes:
                    detection = {
                        'bbox': box.astype(int).tolist(),
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': self.vehicle_classes[class_id]
                    }
                    detections.append(detection)
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        all_detections = []
        
        for frame in frames:
            detections = self.detect(frame)
            all_detections.append(detections)
        
        return all_detections
    
    def get_vehicle_count(self, detections: List[Dict]) -> Dict[str, int]:
        counts = {vehicle_type: 0 for vehicle_type in self.vehicle_classes.values()}
        
        for detection in detections:
            vehicle_type = detection['class_name']
            counts[vehicle_type] += 1
        
        return counts
    
    def filter_by_confidence(self, detections: List[Dict], min_confidence: float) -> List[Dict]:
        return [d for d in detections if d['confidence'] >= min_confidence]
    
    def get_model_info(self) -> Dict:
        return {
            'model_name': self.model_name,
            'device': self.device,
            'confidence_threshold': self.confidence_threshold,
            'iou_threshold': self.iou_threshold,
            'vehicle_classes': list(self.vehicle_classes.values())
        }
