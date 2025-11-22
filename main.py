import argparse
import sys
from pathlib import Path

from video_processor import VideoProcessor
from vehicle_detector import VehicleDetector
from vehicle_classifier import VehicleClassifier
from visualizer import Visualizer
import config

def main():
    
    parser = argparse.ArgumentParser(
        description='Vehicle Detection and Classification from Dashcam Videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Examples:\n  python main.py input.mp4\n  python main.py input.mp4 -o output.mp4\n  python main.py input.mp4 --display\n  python main.py input.mp4 --frame-skip 2\n  python main.py input.mp4 --confidence 0.6\n  python main.py input.mp4 --report --charts'
    )

    parser.add_argument(
        'input',
        type=str,
        help='Path to input video file'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Path to output video file (auto-generated if not specified)'
    )
    
    parser.add_argument(
        '-m', '--model',
        type=str,
        default=config.MODEL_NAME,
        choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
        help=f'YOLOv8 model to use (default: {config.MODEL_NAME})'
    )
    
    parser.add_argument(
        '-c', '--confidence',
        type=float,
        default=config.CONFIDENCE_THRESHOLD,
        help=f'Confidence threshold for detections (default: {config.CONFIDENCE_THRESHOLD})'
    )
    
    parser.add_argument(
        '--frame-skip',
        type=int,
        default=config.FRAME_SKIP,
        help=f'Process every Nth frame (default: {config.FRAME_SKIP})'
    )
    
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display video while processing'
    )
    
    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate detection report'
    )
    
    parser.add_argument(
        '--charts',
        action='store_true',
        help='Generate visualization charts'
    )
    
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Disable GPU acceleration'
    )
    
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    if args.no_gpu:
        config.USE_GPU = False
    
    print("=" * 70)
    print("VEHICLE DETECTION AND CLASSIFICATION SYSTEM")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Confidence Threshold: {args.confidence}")
    print(f"  Frame Skip: {args.frame_skip}")
    print(f"  GPU Enabled: {not args.no_gpu}")
    print()
    
    try:

        print("Initializing system...")
        detector = VehicleDetector(
            model_name=args.model,
            confidence_threshold=args.confidence
        )
        classifier = VehicleClassifier()
        visualizer = Visualizer()
        processor = VideoProcessor(detector, classifier, visualizer)

        results = processor.process_video(
            input_path=args.input,
            output_path=args.output,
            display=args.display,
            frame_skip=args.frame_skip
        )

        print("\n" + "=" * 70)
        print("DETECTION SUMMARY")
        print("=" * 70)
        stats = results['statistics']
        print(f"Total Detections: {stats['total_detections']}")
        print(f"Frames with Vehicles: {stats['frames_with_vehicles']}/{stats['frames_processed']}")
        print(f"Average Vehicles per Frame: {stats['avg_vehicles_per_frame']:.2f}")
        
        if stats['by_class']:
            print("\nDetections by Type:")
            for vehicle_type, count in sorted(stats['by_class'].items(), key=lambda x: x[1], reverse=True):
                print(f"  {vehicle_type.capitalize()}: {count}")

        if args.report:
            print("\nGenerating report...")
            report_path = processor.generate_report()
            print(f"✓ Report saved to: {report_path}")

        if args.charts:
            print("\nGenerating charts...")
            chart_paths = processor.generate_charts()
            for chart_type, path in chart_paths.items():
                print(f"✓ {chart_type.replace('_', ' ').title()} saved to: {path}")
        
        print("\n" + "=" * 70)
        print("✓ PROCESSING COMPLETE")
        print("=" * 70)
        
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
