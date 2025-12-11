"""
YOLOv8 Classification Training for Drone Obstacles
For datasets organized in class folders (not bounding box format)
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

def train_classification_model(epochs=50, batch_size=32, imgsz=224, device='cpu'):
    """
    Train YOLOv8 classification model
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        imgsz: Input image size
        device: 'cuda' or 'cpu'
    """
    
    # Check if GPU is available
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    
    print("=" * 60)
    print("YOLOv8 Classification Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Image Size: {imgsz}x{imgsz}")
    print("=" * 60)
    
    # Dataset path
    dataset_path = Path(__file__).parent.parent / 'dataset'
    
    # Check dataset structure
    train_path = dataset_path / 'train'
    test_path = dataset_path / 'test'
    
    print(f"\nDataset path: {dataset_path.absolute()}")
    print(f"Train path: {train_path.absolute()}")
    print(f"Test path: {test_path.absolute()}")
    
    # Count images per class
    train_classes = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
    print(f"\nFound {len(train_classes)} classes:")
    
    print("\n" + "=" * 60)
    print(f"{'Class Name':<20} {'Train Images':<15} {'Test Images'}")
    print("=" * 60)
    
    total_train = 0
    total_test = 0
    
    for cls in train_classes:
        # Count train images
        train_cls_path = train_path / cls
        train_count = len(list(train_cls_path.glob('*.jpg')) + 
                         list(train_cls_path.glob('*.png')) +
                         list(train_cls_path.glob('*.jpeg')))
        
        # Count test images
        test_cls_path = test_path / cls
        test_count = len(list(test_cls_path.glob('*.jpg')) + 
                        list(test_cls_path.glob('*.png')) +
                        list(test_cls_path.glob('*.jpeg')))
        
        print(f"{cls:<20} {train_count:<15} {test_count}")
        total_train += train_count
        total_test += test_count
    
    print("=" * 60)
    print(f"{'TOTAL':<20} {total_train:<15} {total_test}")
    print("=" * 60)
    
    if total_train == 0:
        print("\n⚠️  WARNING: No training images found!")
        print("Please add images to dataset/train/ folders")
        print("See AERIAL_DATASET_GUIDE.md for instructions")
        return None, None

    
    # Load YOLOv8n-cls (classification model)
    print("\nLoading YOLOv8n-cls model...")
    model = YOLO('yolov8n-cls.pt')  # Classification model
    
    # Train
    print("\nStarting training...")
    results = model.train(
        data=str(dataset_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project='runs/classify',
        name='drone_obstacles',
        pretrained=True,
        optimizer='Adam',
        verbose=True,
        patience=10,
        save=True,
        plots=True
    )
    
    # Validate
    print("\nValidating model...")
    metrics = model.val()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"Top-5 Accuracy: {metrics.top5:.4f}")
    
    # Save model
    models_dir = Path(__file__).parent.parent / 'models'
    models_dir.mkdir(exist_ok=True)
    
    best_model_path = models_dir / 'yolov8n_classifier.pt'
    model.save(str(best_model_path))
    print(f"\nModel saved to: {best_model_path}")
    
    # Export to ONNX
    try:
        print("\nExporting to ONNX...")
        model.export(format='onnx', imgsz=imgsz)
        print("ONNX export successful!")
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    print("\n" + "=" * 60)
    print("All Done!")
    print("=" * 60)
    
    return model, results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train YOLOv8 classifier for drone obstacles')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')
    
    args = parser.parse_args()
    
    # Train
    model, results = train_classification_model(
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device
    )
