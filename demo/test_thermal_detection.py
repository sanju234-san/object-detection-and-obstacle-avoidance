"""
Test script for thermal detection on static images
Shows labeled detections for PERSON, POTTED PLANT, and other objects
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse

class ThermalDetectionTest:
    def __init__(self):
        print("Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')
        
        # HUD colors
        self.hud_green = (0, 255, 100)
        self.hud_yellow = (0, 255, 255)
        self.hud_red = (0, 0, 255)
        self.hud_gray = (100, 100, 100)
        
        self.conf_threshold = 0.5
        
    def apply_thermal_effect(self, frame, detections):
        """Apply thermal imaging effect with realistic heat signatures"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        heat_map = gray.astype(np.float32)
        
        # Apply different heat signatures
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            
            h, w = heat_map.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if class_name == 'person':
                # Warmest - orange/red
                heat_map[y1:y2, x1:x2] = np.clip(heat_map[y1:y2, x1:x2] * 1.5 + 60, 0, 255)
            elif class_name == 'potted plant':
                # Medium warm - yellow/green
                heat_map[y1:y2, x1:x2] = np.clip(heat_map[y1:y2, x1:x2] * 1.2 + 30, 0, 255)
        
        heat_map = heat_map.astype(np.uint8)
        thermal = cv2.applyColorMap(heat_map, cv2.COLORMAP_JET)
        
        return thermal
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes with clear labels"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            conf = det['confidence']
            
            # Color coding
            if class_name == 'person':
                color = self.hud_yellow  # Yellow
            elif class_name == 'potted plant':
                color = (0, 200, 0)  # Bright green
            elif class_name in ['car', 'truck', 'bus']:
                color = self.hud_red  # Red
            else:
                color = self.hud_green  # Default
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Label
            label = f"{class_name.upper()} {conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            
            # Label background
            cv2.rectangle(frame, (x1, y1 - th - 15), (x1 + tw + 10, y1), color, -1)
            # Label text
            cv2.putText(frame, label, (x1 + 5, y1 - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    def process_image(self, image_path, thermal_mode=False):
        """Process a single image and show results"""
        print(f"\nProcessing: {image_path}")
        
        # Load image
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Error: Could not load image {image_path}")
            return
        
        # Resize if too large
        h, w = frame.shape[:2]
        if w > 1280:
            scale = 1280 / w
            frame = cv2.resize(frame, (1280, int(h * scale)))
        
        original = frame.copy()
        
        # Detect objects
        print("Running detection...")
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        
        detections = []
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'boxes') and len(result.boxes) > 0:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': conf * 100,
                        'class': class_name,
                    })
        
        # Print detection summary
        print(f"\n✅ Found {len(detections)} objects:")
        person_count = sum(1 for d in detections if d['class'] == 'person')
        plant_count = sum(1 for d in detections if d['class'] == 'potted plant')
        
        if person_count > 0:
            print(f"   🟡 PERSON: {person_count}")
        if plant_count > 0:
            print(f"   🟢 POTTED PLANT: {plant_count}")
        
        for det in detections:
            if det['class'] not in ['person', 'potted plant']:
                print(f"   • {det['class'].upper()}: {det['confidence']:.0f}%")
        
        # Apply thermal if requested
        if thermal_mode:
            print("\n🌡️  Applying thermal mode...")
            frame = self.apply_thermal_effect(frame, detections)
        
        # Draw detections
        self.draw_detections(frame, detections)
        
        # Show results
        cv2.imshow('Original Image', original)
        cv2.imshow('Detection Result' + (' [THERMAL]' if thermal_mode else ''), frame)
        
        print("\nPress any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test thermal detection on images")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--thermal", action="store_true", help="Apply thermal mode")
    
    args = parser.parse_args()
    
    tester = ThermalDetectionTest()
    tester.process_image(args.image, thermal_mode=args.thermal)
