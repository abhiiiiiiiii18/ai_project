import cv2
import numpy as np
import os
from pathlib import Path

def create_demo_video(output_path: str = "demo_test.mp4", duration: int = 5, fps: int = 30):
    
    width, height = 1280, 720
    total_frames = duration * fps

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating demo video: {output_path}")
    print(f"Resolution: {width}x{height}")
    print(f"Duration: {duration}s @ {fps} FPS")
    print(f"Total frames: {total_frames}")
    
    for frame_num in range(total_frames):

        frame = np.zeros((height, width, 3), dtype=np.uint8)

        for y in range(height):
            intensity = int(50 + (y / height) * 100)
            frame[y, :] = [intensity, intensity + 20, intensity + 30]

        car1_x = int((frame_num / total_frames) * width)
        car1_y = height - 200
        cv2.rectangle(frame, (car1_x, car1_y), (car1_x + 100, car1_y + 60), (0, 0, 255), -1)

        car2_x = width - int((frame_num / total_frames) * width)
        car2_y = height - 350
        cv2.rectangle(frame, (car2_x, car2_y), (car2_x + 120, car2_y + 70), (255, 0, 0), -1)

        if frame_num % 60 < 30:  # Blinking effect
            cv2.rectangle(frame, (400, height - 250), (500, height - 190), (0, 255, 0), -1)

        cv2.putText(frame, f"Demo Video - Frame {frame_num + 1}/{total_frames}", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
        
        if (frame_num + 1) % 30 == 0:
            print(f"  Progress: {frame_num + 1}/{total_frames} frames")
    
    out.release()
    print(f"✓ Demo video created: {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / 1024:.1f} KB")
    return output_path

def run_detection_on_demo():
    
    print("=" * 70)
    print("VEHICLE DETECTION SYSTEM - DEMO")
    print("=" * 70)
    print()

    demo_video = create_demo_video("demo_test.mp4", duration=5, fps=30)
    
    print("\n" + "=" * 70)
    print("Running vehicle detection on demo video...")
    print("=" * 70)
    print()

    try:
        from video_processor import VideoProcessor
        
        processor = VideoProcessor()
        
        results = processor.process_video(
            input_path=demo_video,
            output_path="output/videos/demo_annotated.mp4",
            display=False,
            frame_skip=1
        )
        
        print("\n" + "=" * 70)
        print("DEMO RESULTS")
        print("=" * 70)
        print(f"Input: {demo_video}")
        print(f"Output: {results['output_path']}")
        print(f"Frames processed: {results['frames_processed']}")
        print(f"Processing time: {results['processing_time']:.2f}s")
        print(f"Average FPS: {results['avg_fps']:.2f}")
        print(f"Total detections: {results['statistics']['total_detections']}")
        
        if results['statistics']['by_class']:
            print("\nDetections by type:")
            for vtype, count in results['statistics']['by_class'].items():
                print(f"  {vtype}: {count}")
        else:
            print("\nNote: Demo video uses simple shapes, not real vehicles.")
            print("For actual detection, use real dashcam footage.")
        
        print("\n" + "=" * 70)
        print("✓ DEMO COMPLETE")
        print("=" * 70)
        print("\nNext steps:")
        print("1. Get a real dashcam video (from Pexels, Pixabay, or your own)")
        print("2. Run: python main.py your_dashcam_video.mp4 --display")
        print("3. Check output in: output/videos/")
        
    except Exception as e:
        print(f"\nError running detection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_detection_on_demo()
