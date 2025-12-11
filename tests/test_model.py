"""
Test YOLOv8 Classification Model
Evaluate trained model on test dataset and individual images
"""

import os
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Tuple
import random

def test_on_dataset(model_path: str, dataset_path: str):
    """
    Test model on entire test dataset
    
    Args:
        model_path: Path to trained model
        dataset_path: Path to dataset directory
    """
    print("=" * 70)
    print("YOLOv8 Classification Model - Dataset Test")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = YOLO(model_path)
    
    # Run validation on test set
    print("\nRunning validation on test dataset...")
    print("-" * 70)
    
    results = model.val(data=dataset_path, split='test')
    
    # Print results
    print("\n" + "=" * 70)
    print("Test Results")
    print("=" * 70)
    print(f"Top-1 Accuracy: {results.top1:.4f} ({results.top1*100:.2f}%)")
    print(f"Top-5 Accuracy: {results.top5:.4f} ({results.top5*100:.2f}%)")
    print("=" * 70)
    
    return results

def test_on_random_images(model_path: str, dataset_path: str, num_samples: int = 10):
    """
    Test model on random images from each class
    
    Args:
        model_path: Path to trained model
        dataset_path: Path to dataset directory
        num_samples: Number of random samples to test per class
    """
    print("\n" + "=" * 70)
    print("Testing on Random Sample Images")
    print("=" * 70)
    
    model = YOLO(model_path)
    dataset_path = Path(dataset_path)
    test_path = dataset_path / 'test'
    
    # Get all classes
    classes = sorted([d.name for d in test_path.iterdir() if d.is_dir()])
    
    print(f"\nTesting {num_samples} random images per class...")
    print("-" * 70)
    
    total_correct = 0
    total_tested = 0
    
    for class_name in classes:
        class_path = test_path / class_name
        images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.png')) + list(class_path.glob('*.jpeg'))
        
        if not images:
            print(f"\n⚠️  {class_name}: No images found")
            continue
        
        # Sample random images
        sample_images = random.sample(images, min(num_samples, len(images)))
        
        correct = 0
        for img_path in sample_images:
            # Predict
            results = model.predict(str(img_path), verbose=False)
            
            # Get top prediction
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'probs'):
                    top1_idx = result.probs.top1
                    predicted_class = result.names[top1_idx]
                    confidence = result.probs.top1conf.item()
                    
                    if predicted_class == class_name:
                        correct += 1
        
        accuracy = (correct / len(sample_images)) * 100 if sample_images else 0
        total_correct += correct
        total_tested += len(sample_images)
        
        status = "✅" if accuracy >= 80 else "⚠️" if accuracy >= 60 else "❌"
        print(f"{status} {class_name:15s}: {correct}/{len(sample_images)} correct ({accuracy:.1f}%)")
    
    overall_accuracy = (total_correct / total_tested) * 100 if total_tested > 0 else 0
    print("-" * 70)
    print(f"Overall Sample Accuracy: {total_correct}/{total_tested} ({overall_accuracy:.2f}%)")
    print("=" * 70)

def test_single_image(model_path: str, image_path: str):
    """
    Test model on a single image and show prediction
    
    Args:
        model_path: Path to trained model
        image_path: Path to test image
    """
    print("\n" + "=" * 70)
    print(f"Testing Single Image: {image_path}")
    print("=" * 70)
    
    model = YOLO(model_path)
    
    # Predict
    results = model.predict(image_path, verbose=False)
    
    if results and len(results) > 0:
        result = results[0]
        
        if hasattr(result, 'probs'):
            # Get top 5 predictions
            top5_indices = result.probs.top5
            top5_conf = result.probs.top5conf
            
            print("\nTop 5 Predictions:")
            print("-" * 70)
            for i, (idx, conf) in enumerate(zip(top5_indices, top5_conf)):
                class_name = result.names[idx]
                confidence = conf.item() * 100
                bar = "█" * int(confidence / 2)
                print(f"{i+1}. {class_name:15s} {confidence:5.1f}% {bar}")
            
            print("=" * 70)
            
            # Display image with prediction
            img = cv2.imread(image_path)
            if img is not None:
                # Resize for display
                height, width = img.shape[:2]
                max_width = 800
                if width > max_width:
                    scale = max_width / width
                    img = cv2.resize(img, (int(width * scale), int(height * scale)))
                
                # Add prediction text
                top1_class = result.names[result.probs.top1]
                top1_conf = result.probs.top1conf.item() * 100
                
                cv2.putText(img, f"Prediction: {top1_class}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img, f"Confidence: {top1_conf:.1f}%", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow('Test Image', img)
                print("\nPress any key to close the image window...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()

def test_webcam(model_path: str):
    """
    Test model on webcam feed in real-time
    
    Args:
        model_path: Path to trained model
    """
    print("\n" + "=" * 70)
    print("Real-Time Webcam Test")
    print("=" * 70)
    print("\nStarting webcam... Press 'q' to quit")
    
    model = YOLO(model_path)
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Predict
        results = model.predict(frame, verbose=False)
        
        if results and len(results) > 0:
            result = results[0]
            
            if hasattr(result, 'probs'):
                # Get top prediction
                top1_idx = result.probs.top1
                top1_class = result.names[top1_idx]
                top1_conf = result.probs.top1conf.item() * 100
                
                # Get top 3 for display
                top3_indices = result.probs.top5[:3]
                top3_conf = result.probs.top5conf[:3]
                
                # Draw predictions on frame
                y_offset = 30
                cv2.putText(frame, f"Top Prediction: {top1_class}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Confidence: {top1_conf:.1f}%", (10, y_offset + 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Draw top 3
                y_offset += 80
                for i, (idx, conf) in enumerate(zip(top3_indices, top3_conf)):
                    class_name = result.names[idx]
                    confidence = conf.item() * 100
                    cv2.putText(frame, f"{i+1}. {class_name}: {confidence:.1f}%", 
                               (10, y_offset + i*30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow('Webcam Test - Press Q to quit', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    """Main test function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test YOLOv8 classification model')
    parser.add_argument('--model', type=str, 
                       default='models/yolov8n_classifier.pt',
                       help='Path to trained model')
    parser.add_argument('--dataset', type=str,
                       default='dataset',
                       help='Path to dataset directory')
    parser.add_argument('--mode', type=str, default='all',
                       choices=['all', 'dataset', 'samples', 'single', 'webcam'],
                       help='Test mode')
    parser.add_argument('--image', type=str,
                       help='Path to single test image (for single mode)')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of sample images per class to test')
    
    args = parser.parse_args()
    
    model_path = Path(args.model)
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first: python training/train_classifier.py")
        return
    
    dataset_path = Path(args.dataset)
    
    if args.mode == 'all':
        # Run all tests
        print("\n🔬 Running Complete Model Evaluation\n")
        
        # Test 1: Full dataset validation
        test_on_dataset(str(model_path), str(dataset_path))
        
        # Test 2: Random sample testing
        test_on_random_images(str(model_path), str(dataset_path), args.samples)
        
        print("\n✅ All tests completed!")
        print(f"\nModel: {model_path}")
        print("Ready for deployment in autonomous drone system!")
    
    elif args.mode == 'dataset':
        test_on_dataset(str(model_path), str(dataset_path))
    
    elif args.mode == 'samples':
        test_on_random_images(str(model_path), str(dataset_path), args.samples)
    
    elif args.mode == 'single':
        if not args.image:
            print("Error: Please provide --image path for single mode")
            return
        test_single_image(str(model_path), args.image)
    
    elif args.mode == 'webcam':
        test_webcam(str(model_path))

if __name__ == "__main__":
    main()
