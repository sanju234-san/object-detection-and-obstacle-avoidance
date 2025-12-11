"""
YOLOv8 Training Script for Drone Obstacle Detection
Trains a custom YOLOv8n model on the drone obstacle dataset
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml

def check_dataset_structure(dataset_path):
    """Verify dataset structure and print statistics"""
    print("=" * 60)
    print("Dataset Structure Check")
    print("=" * 60)
    
    train_path = dataset_path / "train"
    test_path = dataset_path / "test"
    
    if not train_path.exists():
        raise FileNotFoundError(f"Training directory not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test directory not found: {test_path}")
    
    # Count images in each class
    classes = ["chair", "door", "fence", "garbage_bin", "obstacle", 
               "plant", "pothole", "stairs", "table", "vehicle"]
    
    print("\nTraining Set:")
    train_counts = {}
    for class_name in classes:
        class_path = train_path / class_name
        if class_path.exists():
            image_files = list(class_path.glob("*.jpg")) + list(class_path.glob("*.png"))
            train_counts[class_name] = len(image_files)
            print(f"  {class_name:15s}: {len(image_files):4d} images")
        else:
            train_counts[class_name] = 0
            print(f"  {class_name:15s}: Directory not found")
    
    print("\nTest Set:")
    test_counts = {}
    for class_name in classes:
        class_path = test_path / class_name
        if class_path.exists():
            image_files = list(class_path.glob("*.jpg")) + list(class_path.glob("*.png"))
            test_counts[class_name] = len(image_files)
            print(f"  {class_name:15s}: {len(image_files):4d} images")
        else:
            test_counts[class_name] = 0
            print(f"  {class_name:15s}: Directory not found")
    
    total_train = sum(train_counts.values())
    total_test = sum(test_counts.values())
    
    print(f"\nTotal Training Images: {total_train}")
    print(f"Total Test Images: {total_test}")
    print("=" * 60)
    
    return total_train, total_test

def train_yolov8(config_path, epochs=100, batch_size=16, imgsz=640, device='cuda'):
    """
    Train YOLOv8n model for drone obstacle detection
    
    Args:
        config_path: Path to dataset_config.yaml
        epochs: Number of training epochs
        batch_size: Batch size for training
        imgsz: Input image size
        device: 'cuda' or 'cpu'
    """
    
    # Check if GPU is available
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    
    print(f"\nUsing device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Verify dataset
    config_path = Path(config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_root = config_path.parent.parent / config['path']
    check_dataset_structure(dataset_root)
    
    # Load YOLOv8n (nano) model - smallest and fastest
    print("\nInitializing YOLOv8n model...")
    model = YOLO('yolov8n.pt')  # Load pretrained YOLOv8n
    
    # Training configuration
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"Model: YOLOv8n (Nano)")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Image Size: {imgsz}x{imgsz}")
    print(f"Device: {device}")
    print(f"Dataset Config: {config_path}")
    print("=" * 60)
    
    # Start training
    print("\nStarting training...")
    results = model.train(
        data=str(config_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project='runs/train',
        name='drone_obstacle_detection',
        
        # Optimization for speed
        patience=50,  # Early stopping patience
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        
        # Performance settings
        workers=4,
        verbose=True,
        
        # Augmentation (already defined in yaml, but can override)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )
    
    # Print training results
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    
    # Validate the model
    print("\nValidating model on test set...")
    metrics = model.val()
    
    print(f"\nValidation Metrics:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    # Export model
    print("\nExporting model...")
    
    # Save best model to models directory
    models_dir = Path(__file__).parent.parent / 'models'
    models_dir.mkdir(exist_ok=True)
    
    best_model_path = models_dir / 'yolov8n_drone_obstacles.pt'
    model.save(str(best_model_path))
    print(f"Model saved to: {best_model_path}")
    
    # Export to ONNX for cross-platform deployment
    try:
        onnx_path = models_dir / 'yolov8n_drone_obstacles.onnx'
        model.export(format='onnx', imgsz=imgsz)
        print(f"ONNX model exported to: {onnx_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    # Export to TensorRT for NVIDIA optimization (if available)
    if device == 'cuda':
        try:
            tensorrt_path = models_dir / 'yolov8n_drone_obstacles.engine'
            model.export(format='engine', imgsz=imgsz, half=True)  # FP16 for speed
            print(f"TensorRT model exported to: {tensorrt_path}")
        except Exception as e:
            print(f"TensorRT export failed: {e}")
            print("You may need to install TensorRT: pip install tensorrt")
    
    print("\n" + "=" * 60)
    print("All Done! Model is ready for deployment.")
    print("=" * 60)
    
    return model, results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv8 for drone obstacle detection')
    parser.add_argument('--config', type=str, 
                        default='training/dataset_config.yaml',
                        help='Path to dataset config YAML')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')
    
    args = parser.parse_args()
    
    # Train the model
    model, results = train_yolov8(
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device
    )
