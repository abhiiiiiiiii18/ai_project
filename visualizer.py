import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import config

class Visualizer:
    
    
    def __init__(self):
        
        self.vehicle_colors = config.VEHICLE_COLORS
        self.display_confidence = config.DISPLAY_CONFIDENCE
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.font_thickness = 2
        self.box_thickness = 2
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        
        annotated_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']

            color = self.vehicle_colors.get(class_name, (255, 255, 255))

            x1, y1, x2, y2 = bbox
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, self.box_thickness)

            if self.display_confidence:
                label = f"{class_name}: {confidence:.2f}"
            else:
                label = class_name

            (label_width, label_height), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.font_thickness
            )

            label_y = max(y1, label_height + 10)
            cv2.rectangle(
                annotated_frame,
                (x1, label_y - label_height - 10),
                (x1 + label_width + 10, label_y),
                color,
                -1
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1 + 5, label_y - 5),
                self.font,
                self.font_scale,
                (255, 255, 255),
                self.font_thickness
            )
        
        return annotated_frame
    
    def draw_stats_overlay(self, frame: np.ndarray, stats: Dict, fps: float = None) -> np.ndarray:
        
        annotated_frame = frame.copy()
        height, width = frame.shape[:2]

        stats_lines = []
        stats_lines.append(f"Total Vehicles: {stats.get('total', 0)}")
        
        if fps is not None:
            stats_lines.append(f"FPS: {fps:.1f}")

        by_class = stats.get('by_class', {})
        if by_class:
            for vehicle_type, count in sorted(by_class.items()):
                stats_lines.append(f"{vehicle_type.capitalize()}: {count}")

        overlay_height = len(stats_lines) * 30 + 20
        overlay = annotated_frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, overlay_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)

        y_offset = 35
        for line in stats_lines:
            cv2.putText(
                annotated_frame,
                line,
                (20, y_offset),
                self.font,
                0.5,
                (255, 255, 255),
                1
            )
            y_offset += 30
        
        return annotated_frame
    
    def create_detection_chart(self, stats: Dict, output_path: str) -> None:
        
        by_class = stats.get('by_class', {})
        
        if not by_class:
            print("No detections to chart")
            return

        vehicle_types = list(by_class.keys())
        counts = list(by_class.values())
        colors = [self._bgr_to_rgb(self.vehicle_colors.get(vt, (128, 128, 128))) for vt in vehicle_types]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(vehicle_types, counts, color=[c/255.0 for c in colors])
        
        plt.xlabel('Vehicle Type', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Detections', fontsize=12, fontweight='bold')
        plt.title('Vehicle Detections by Type', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Chart saved to: {output_path}")
    
    def create_category_pie_chart(self, stats: Dict, output_path: str) -> None:
        
        by_category = stats.get('by_category', {})
        
        if not by_category:
            print("No category data to chart")
            return

        categories = [cat.replace('_', ' ').title() for cat in by_category.keys()]
        counts = list(by_category.values())

        plt.figure(figsize=(8, 8))
        plt.pie(counts, labels=categories, autopct='%1.1f%%', startangle=90)
        plt.title('Vehicle Detections by Category', fontsize=14, fontweight='bold')
        plt.axis('equal')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Pie chart saved to: {output_path}")
    
    def _bgr_to_rgb(self, bgr_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
        
        return (bgr_color[2], bgr_color[1], bgr_color[0])
    
    def draw_legend(self, frame: np.ndarray) -> np.ndarray:
        
        annotated_frame = frame.copy()
        height, width = frame.shape[:2]

        legend_x = width - 200
        legend_y = height - 30 * len(self.vehicle_colors) - 20

        overlay = annotated_frame.copy()
        cv2.rectangle(
            overlay,
            (legend_x - 10, legend_y - 10),
            (width - 10, height - 10),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.6, annotated_frame, 0.4, 0, annotated_frame)

        y_offset = legend_y
        for vehicle_type, color in self.vehicle_colors.items():

            cv2.rectangle(
                annotated_frame,
                (legend_x, y_offset),
                (legend_x + 20, y_offset + 20),
                color,
                -1
            )

            cv2.putText(
                annotated_frame,
                vehicle_type.capitalize(),
                (legend_x + 30, y_offset + 15),
                self.font,
                0.5,
                (255, 255, 255),
                1
            )
            
            y_offset += 30
        
        return annotated_frame
