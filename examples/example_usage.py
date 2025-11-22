from video_processor import VideoProcessor
from vehicle_detector import VehicleDetector
from vehicle_classifier import VehicleClassifier
from visualizer import Visualizer

def example_basic_processing():
    
    print("Example 1: Basic Video Processing")
    print("-" * 50)

    processor = VideoProcessor()

    results = processor.process_video(
        input_path="sample_dashcam.mp4",
        output_path="output/videos/sample_output.mp4"
    )

    print(f"\nProcessed {results['frames_processed']} frames")
    print(f"Total vehicles detected: {results['statistics']['total_detections']}")
    print(f"Average FPS: {results['avg_fps']:.2f}")

def example_with_display():
    
    print("\nExample 2: Processing with Display")
    print("-" * 50)
    
    processor = VideoProcessor()
    
    results = processor.process_video(
        input_path="sample_dashcam.mp4",
        display=True  # Show video while processing
    )
    
    print(f"Processing complete!")

def example_custom_settings():
    
    print("\nExample 3: Custom Settings")
    print("-" * 50)

    detector = VehicleDetector(
        model_name="yolov8s.pt",  # Use small model instead of nano
        confidence_threshold=0.5   # Higher confidence threshold
    )
    
    processor = VideoProcessor(detector=detector)
    
    results = processor.process_video(
        input_path="sample_dashcam.mp4",
        frame_skip=2  # Process every 2nd frame for speed
    )
    
    print(f"Detections: {results['statistics']['total_detections']}")

def example_generate_reports():
    
    print("\nExample 4: Generate Reports and Charts")
    print("-" * 50)
    
    processor = VideoProcessor()

    results = processor.process_video("sample_dashcam.mp4")

    report_path = processor.generate_report()
    print(f"Report saved to: {report_path}")

    chart_paths = processor.generate_charts()
    print(f"Charts saved:")
    for chart_type, path in chart_paths.items():
        print(f"  - {chart_type}: {path}")

def example_single_frame():
    
    print("\nExample 5: Single Frame Processing")
    print("-" * 50)
    
    import cv2
    
    processor = VideoProcessor()

    cap = cv2.VideoCapture("sample_dashcam.mp4")
    ret, frame = cap.read()
    cap.release()
    
    if ret:

        result = processor.process_frame(frame, annotate=True)
        
        print(f"Detected {len(result['detections'])} vehicles")
        for detection in result['detections']:
            print(f"  - {detection['class_name']}: {detection['confidence']:.2f}")

        cv2.imwrite("output/sample_frame.jpg", result['annotated_frame'])
        print("Annotated frame saved to: output/sample_frame.jpg")

if __name__ == "__main__":
    print("=" * 50)
    print("Vehicle Detection System - Usage Examples")
    print("=" * 50)

    
    print("\nTo run these examples, you need a dashcam video file.")
    print("Update the file paths in this script and uncomment the examples below.\n")

    
    print("\nFor command-line usage, use main.py:")
    print("  python main.py your_video.mp4 --display --report --charts")
