import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
from vehicle_detector import VehicleDetector
from vehicle_classifier import VehicleClassifier
from visualizer import Visualizer

def test_detector_initialization():
    
    print("Test 1: Detector Initialization")
    print("-" * 50)
    
    try:
        detector = VehicleDetector()
        info = detector.get_model_info()
        
        print(f"✓ Detector initialized successfully")
        print(f"  Model: {info['model_name']}")
        print(f"  Device: {info['device']}")
        print(f"  Confidence threshold: {info['confidence_threshold']}")
        print(f"  Vehicle classes: {', '.join(info['vehicle_classes'])}")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_classifier():
    
    print("\nTest 2: Classifier")
    print("-" * 50)
    
    try:
        classifier = VehicleClassifier()

        mock_detections = [
            {'class_name': 'car', 'confidence': 0.9},
            {'class_name': 'car', 'confidence': 0.85},
            {'class_name': 'truck', 'confidence': 0.75},
            {'class_name': 'motorcycle', 'confidence': 0.8}
        ]

        result = classifier.classify_detections(mock_detections)
        
        print(f"✓ Classifier working")
        print(f"  Total detections: {result['total']}")
        print(f"  By class: {result['by_class']}")
        print(f"  By category: {result['by_category']}")

        classifier.update_stats(mock_detections)
        stats = classifier.get_stats()
        print(f"  Stats updated: {stats['total_detections']} total detections")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_visualizer():
    
    print("\nTest 3: Visualizer")
    print("-" * 50)
    
    try:
        visualizer = Visualizer()

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (50, 50, 50)  # Dark gray background

        mock_detections = [
            {
                'bbox': [100, 100, 200, 200],
                'confidence': 0.9,
                'class_name': 'car'
            },
            {
                'bbox': [300, 150, 450, 300],
                'confidence': 0.85,
                'class_name': 'truck'
            }
        ]

        annotated = visualizer.draw_detections(frame, mock_detections)
        
        print(f"✓ Visualizer working")
        print(f"  Drew {len(mock_detections)} bounding boxes")

        output_path = "output/test_visualization.jpg"
        os.makedirs("output", exist_ok=True)
        cv2.imwrite(output_path, annotated)
        print(f"  Test image saved to: {output_path}")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_detection_on_image():
    
    print("\nTest 4: Detection on Test Image")
    print("-" * 50)
    
    try:
        detector = VehicleDetector()

        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)  # Fill with color

        cv2.rectangle(test_image, (100, 100), (300, 300), (255, 255, 255), -1)
        cv2.circle(test_image, (450, 250), 80, (200, 200, 200), -1)

        detections = detector.detect(test_image)
        
        print(f"✓ Detection pipeline working")
        print(f"  Detections on test image: {len(detections)}")
        print(f"  (Note: Test image has no real vehicles)")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_all_tests():
    
    print("=" * 60)
    print("VEHICLE DETECTION SYSTEM - TEST SUITE")
    print("=" * 60)
    print()
    
    tests = [
        test_detector_initialization,
        test_classifier,
        test_visualizer,
        test_detection_on_image
    ]
    
    results = []
    for test in tests:
        result = test()
        results.append(result)

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests passed!")
    else:
        print(f"✗ {total - passed} test(s) failed")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
