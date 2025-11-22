from typing import Dict, List
from collections import defaultdict
import config


class VehicleClassifier:
    
    def __init__(self):
        self.vehicle_classes = config.VEHICLE_CLASSES
        self.vehicle_categories = config.VEHICLE_CATEGORIES
        self.stats = self._init_stats()
    
    def _init_stats(self) -> Dict:
        return {
            'total_detections': 0,
            'by_class': defaultdict(int),
            'by_category': defaultdict(int),
            'frames_processed': 0,
            'frames_with_vehicles': 0
        }
    
    def classify_detections(self, detections: List[Dict]) -> Dict:
        class_counts = defaultdict(int)
        category_counts = defaultdict(int)
        
        for detection in detections:
            vehicle_type = detection['class_name']
            class_counts[vehicle_type] += 1
            
            for category, vehicle_types in self.vehicle_categories.items():
                if vehicle_type in vehicle_types:
                    category_counts[category] += 1
        
        return {
            'total': len(detections),
            'by_class': dict(class_counts),
            'by_category': dict(category_counts),
            'detections': detections
        }
    
    def update_stats(self, detections: List[Dict]) -> None:
        self.stats['frames_processed'] += 1
        
        if detections:
            self.stats['frames_with_vehicles'] += 1
            self.stats['total_detections'] += len(detections)
            
            for detection in detections:
                vehicle_type = detection['class_name']
                self.stats['by_class'][vehicle_type] += 1
                
                for category, vehicle_types in self.vehicle_categories.items():
                    if vehicle_type in vehicle_types:
                        self.stats['by_category'][category] += 1
    
    def get_stats(self) -> Dict:
        stats = dict(self.stats)
        stats['by_class'] = dict(stats['by_class'])
        stats['by_category'] = dict(stats['by_category'])
        
        if stats['frames_processed'] > 0:
            stats['avg_vehicles_per_frame'] = stats['total_detections'] / stats['frames_processed']
            stats['vehicle_detection_rate'] = stats['frames_with_vehicles'] / stats['frames_processed']
        else:
            stats['avg_vehicles_per_frame'] = 0
            stats['vehicle_detection_rate'] = 0
        
        return stats
    
    def reset_stats(self) -> None:
        self.stats = self._init_stats()
    
    def get_summary_report(self) -> str:
        stats = self.get_stats()
        
        report = []
        report.append("=" * 60)
        report.append("VEHICLE DETECTION SUMMARY REPORT")
        report.append("=" * 60)
        report.append(f"\nFrames Processed: {stats['frames_processed']}")
        report.append(f"Frames with Vehicles: {stats['frames_with_vehicles']}")
        report.append(f"Total Vehicle Detections: {stats['total_detections']}")
        report.append(f"Average Vehicles per Frame: {stats['avg_vehicles_per_frame']:.2f}")
        report.append(f"Vehicle Detection Rate: {stats['vehicle_detection_rate']:.2%}")
        
        report.append("\n" + "-" * 60)
        report.append("DETECTIONS BY VEHICLE TYPE:")
        report.append("-" * 60)
        
        if stats['by_class']:
            for vehicle_type, count in sorted(stats['by_class'].items(), key=lambda x: x[1], reverse=True):
                percentage = (count / stats['total_detections'] * 100) if stats['total_detections'] > 0 else 0
                report.append(f"  {vehicle_type.capitalize():15s}: {count:6d} ({percentage:5.1f}%)")
        else:
            report.append("  No vehicles detected")
        
        report.append("\n" + "-" * 60)
        report.append("DETECTIONS BY CATEGORY:")
        report.append("-" * 60)
        
        if stats['by_category']:
            for category, count in sorted(stats['by_category'].items(), key=lambda x: x[1], reverse=True):
                category_name = category.replace('_', ' ').title()
                report.append(f"  {category_name:20s}: {count:6d}")
        else:
            report.append("  No categories detected")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_report(self, output_path: str) -> None:
        report = self.get_summary_report()
        with open(output_path, 'w') as f:
            f.write(report)
        print(f"Report saved to: {output_path}")
