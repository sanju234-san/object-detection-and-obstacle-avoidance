"""
YOLOv8 Real-Time Object Detector for Drone Obstacle Avoidance
Optimized for <100ms inference time
"""

import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import torch
from ultralytics import YOLO

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import DETECTION

class Detection:
    """Class representing a single detection"""
    def __init__(self, class_id: int, class_name: str, confidence: float,
                 bbox: Tuple[int, int, int, int], center: Tuple[int, int]):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.center = center  # (cx, cy)
        self.depth = None  # Will be filled by depth estimator
        self.distance_3d = None  # 3D distance from drone
        
    def __repr__(self):
        return f"Detection({self.class_name}, conf={self.confidence:.2f}, bbox={self.bbox})"

class YOLOv8Detector:
    """
    Real-time object detector using YOLOv8
    Optimized for drone obstacle detection with <100ms latency
    """
    
    def __init__(self, model_path: Optional[str] = None, 
                 confidence_threshold: float = None,
                 device: str = None):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_path: Path to YOLOv8 model (.pt, .onnx, or .engine)
            confidence_threshold: Minimum confidence for detections
            device: 'cuda' or 'cpu'
        """
        # Load config
        self.model_path = model_path or DETECTION['model_path']
        self.confidence_threshold = confidence_threshold or DETECTION['confidence_threshold']
        self.device = device or DETECTION['device']
        self.iou_threshold = DETECTION['iou_threshold']
        self.input_size = DETECTION['input_size']
        self.classes = DETECTION['classes']
        
        # Check GPU availability
        if self.device == 'cuda' and not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        # Load model
        print(f"Loading YOLOv8 model from: {self.model_path}")
        print(f"Device: {self.device}")
        
        if not Path(self.model_path).exists():
            print(f"WARNING: Model file not found at {self.model_path}")
            print(f"Using default YOLOv8n pretrained model")
            self.model = YOLO('yolov8n.pt')
        else:
            self.model = YOLO(self.model_path)
        
        # Move to device
        self.model.to(self.device)
        
        # Warm-up model
        print("Warming up model...")
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = self.detect(dummy_frame)
        
        print("YOLOv8 Detector initialized successfully")
        
        # Performance tracking
        self.inference_times = []
        self.frame_count = 0
        
    def detect(self, frame: np.ndarray, visualize: bool = False) -> Tuple[List[Detection], Optional[np.ndarray]]:
        """
        Detect obstacles in a frame
        
        Args:
            frame: Input image (BGR format)
            visualize: If True, draw bounding boxes on image
            
        Returns:
            detections: List of Detection objects
            viz_frame: Visualized frame if visualize=True, else None
        """
        start_time = time.time()
        
        # Run inference
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
            imgsz=self.input_size[0],
            half=DETECTION.get('half_precision', False)
        )
        
        # Parse results
        detections = []
        result = results[0]  # Get first result (single image)
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()  # Bounding boxes
            confidences = result.boxes.conf.cpu().numpy()  # Confidence scores
            class_ids = result.boxes.cls.cpu().numpy().astype(int)  # Class IDs
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box.astype(int)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Get class name (handle if class_id is out of range)
                if cls_id < len(self.classes):
                    class_name = self.classes[cls_id]
                else:
                    class_name = f"class_{cls_id}"
                
                detection = Detection(
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy)
                )
                detections.append(detection)
        
        # Track inference time
        inference_time = (time.time() - start_time) * 1000  # ms
        self.inference_times.append(inference_time)
        self.frame_count += 1
        
        # Keep only last 100 inference times
        if len(self.inference_times) > 100:
            self.inference_times.pop(0)
        
        # Visualize if requested
        viz_frame = None
        if visualize:
            viz_frame = self.visualize(frame.copy(), detections, inference_time)
        
        return detections, viz_frame
    
    def visualize(self, frame: np.ndarray, detections: List[Detection], 
                  inference_time: float) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input image
            detections: List of detections
            inference_time: Inference time in ms
            
        Returns:
            Annotated frame
        """
        # Color map for different classes (BGR format)
        colors = [
            (255, 0, 0),    # Blue
            (0, 255, 0),    # Green
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 0),  # Olive
        ]
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            color = colors[detection.class_id % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw center point
            cv2.circle(frame, detection.center, 5, color, -1)
            
            # Create label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            if detection.distance_3d is not None:
                label += f" | {detection.distance_3d:.1f}m"
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 2)
        
        # Draw performance info
        fps = 1000 / inference_time if inference_time > 0 else 0
        info_text = f"FPS: {fps:.1f} | Latency: {inference_time:.1f}ms | Objects: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0), 2)
        
        return frame
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics"""
        if not self.inference_times:
            return {}
        
        return {
            'avg_latency_ms': np.mean(self.inference_times),
            'min_latency_ms': np.min(self.inference_times),
            'max_latency_ms': np.max(self.inference_times),
            'avg_fps': 1000 / np.mean(self.inference_times),
            'total_frames': self.frame_count
        }
    
    def print_stats(self):
        """Print performance statistics"""
        stats = self.get_performance_stats()
        if stats:
            print("\n" + "=" * 60)
            print("YOLOv8 Detector Performance Statistics")
            print("=" * 60)
            print(f"Total Frames Processed: {stats['total_frames']}")
            print(f"Average Latency: {stats['avg_latency_ms']:.2f} ms")
            print(f"Min Latency: {stats['min_latency_ms']:.2f} ms")
            print(f"Max Latency: {stats['max_latency_ms']:.2f} ms")
            print(f"Average FPS: {stats['avg_fps']:.2f}")
            print("=" * 60)

# Test function
def test_detector():
    """Test the detector with webcam or video file"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test YOLOv8 detector')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model file')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold')
    args = parser.parse_args()
    
    # Initialize detector
    detector = YOLOv8Detector(
        model_path=args.model,
        confidence_threshold=args.conf
    )
    
    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source: {args.source}")
        return
    
    print("\nPress 'q' to quit, 's' to show stats")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            detections, viz_frame = detector.detect(frame, visualize=True)
            
            # Display
            cv2.imshow('YOLOv8 Obstacle Detection', viz_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                detector.print_stats()
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.print_stats()

if __name__ == "__main__":
    test_detector()
