import cv2
import time
import numpy as np
from typing import Optional, Callable
from pathlib import Path
from tqdm import tqdm

from vehicle_detector import VehicleDetector
from vehicle_classifier import VehicleClassifier
from visualizer import Visualizer
import config
import utils

class VideoProcessor:
    
    
    def __init__(self, detector: VehicleDetector = None, classifier: VehicleClassifier = None,
                 visualizer: Visualizer = None):
        
        self.detector = detector or VehicleDetector()
        self.classifier = classifier or VehicleClassifier()
        self.visualizer = visualizer or Visualizer()

        utils.create_output_dirs()
    
    def process_video(self, input_path: str, output_path: str = None,
                     display: bool = False, frame_skip: int = None,
                     progress_callback: Callable = None) -> dict:

        if not utils.validate_video_file(input_path):
            raise ValueError(f"Invalid video file: {input_path}")

        video_props = utils.get_video_properties(input_path)
        print(f"\nProcessing video: {input_path}")
        print(f"Resolution: {video_props['width']}x{video_props['height']}")
        print(f"FPS: {video_props['fps']:.2f}")
        print(f"Duration: {utils.format_time(video_props['duration'])}")
        print(f"Total frames: {video_props['frame_count']}")

        frame_skip = frame_skip or config.FRAME_SKIP

        if output_path is None:
            output_path = utils.get_output_path(
                input_path,
                config.ANNOTATED_VIDEO_DIR,
                "_annotated"
            )

        cap = cv2.VideoCapture(input_path)

        fourcc = cv2.VideoWriter_fourcc(*config.OUTPUT_CODEC)
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            video_props['fps'],
            (video_props['width'], video_props['height'])
        )

        self.classifier.reset_stats()

        frame_count = 0
        processed_count = 0
        start_time = time.time()

        pbar = tqdm(total=video_props['frame_count'], desc="Processing frames", unit="frame")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1

                if frame_count % frame_skip != 0:
                    out.write(frame)
                    pbar.update(1)
                    continue

                detections = self.detector.detect(frame)

                classification = self.classifier.classify_detections(detections)
                self.classifier.update_stats(detections)

                annotated_frame = self.visualizer.draw_detections(frame, detections)

                current_time = time.time()
                elapsed = current_time - start_time
                current_fps = processed_count / elapsed if elapsed > 0 else 0

                annotated_frame = self.visualizer.draw_stats_overlay(
                    annotated_frame,
                    classification,
                    current_fps
                )

                out.write(annotated_frame)
                processed_count += 1

                if display:
                    display_frame = cv2.resize(annotated_frame, (1280, 720))
                    cv2.imshow('Vehicle Detection', display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nProcessing interrupted by user")
                        break

                if progress_callback:
                    progress_callback(frame_count, video_props['frame_count'])
                
                pbar.update(1)
        
        finally:
            pbar.close()
            cap.release()
            out.release()
            if display:
                cv2.destroyAllWindows()

        end_time = time.time()
        processing_time = end_time - start_time
        avg_fps = processed_count / processing_time if processing_time > 0 else 0
        
        stats = self.classifier.get_stats()
        
        results = {
            'input_path': input_path,
            'output_path': output_path,
            'frames_total': frame_count,
            'frames_processed': processed_count,
            'processing_time': processing_time,
            'avg_fps': avg_fps,
            'video_properties': video_props,
            'statistics': stats
        }
        
        print(f"\n✓ Processing complete!")
        print(f"Output saved to: {output_path}")
        print(f"Processing time: {utils.format_time(processing_time)}")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Total vehicles detected: {stats['total_detections']}")
        
        return results
    
    def process_frame(self, frame: np.ndarray, annotate: bool = True) -> dict:
        
        detections = self.detector.detect(frame)
        classification = self.classifier.classify_detections(detections)
        
        annotated_frame = None
        if annotate:
            annotated_frame = self.visualizer.draw_detections(frame, detections)
            annotated_frame = self.visualizer.draw_stats_overlay(
                annotated_frame,
                classification
            )
        
        return {
            'detections': detections,
            'classification': classification,
            'annotated_frame': annotated_frame
        }
    
    def generate_report(self, output_dir: str = None) -> str:
        
        output_dir = output_dir or config.REPORTS_DIR
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        report_path = Path(output_dir) / f"detection_report_{timestamp}.txt"
        
        self.classifier.save_report(str(report_path))
        
        return str(report_path)
    
    def generate_charts(self, output_dir: str = None) -> dict:
        
        output_dir = output_dir or config.CHARTS_DIR
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        stats = self.classifier.get_stats()
        
        chart_paths = {}

        if stats['by_class']:
            bar_chart_path = Path(output_dir) / f"detections_by_type_{timestamp}.png"
            self.visualizer.create_detection_chart(stats, str(bar_chart_path))
            chart_paths['bar_chart'] = str(bar_chart_path)

        if stats['by_category']:
            pie_chart_path = Path(output_dir) / f"detections_by_category_{timestamp}.png"
            self.visualizer.create_category_pie_chart(stats, str(pie_chart_path))
            chart_paths['pie_chart'] = str(pie_chart_path)
        
        return chart_paths
    
    def get_statistics(self) -> dict:
        
        return self.classifier.get_stats()
    
    def reset_statistics(self) -> None:
        
        self.classifier.reset_stats()
