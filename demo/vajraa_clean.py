"""
VAJRAA Professional Drone System - Clean UI
Minimal, spacious interface with toggleable panels
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import math

class VAJRAACleanUI:
    """Clean professional UI for drone detection system"""
    
    def __init__(self):
        print("╔══════════════════════════════════════════════════════════╗")
        print("║          VAJRAA PROFESSIONAL DRONE SYSTEM                ║")
        print("╚══════════════════════════════════════════════════════════╝")
        
        # Load model
        print("\n⏳ Loading detection model...")
        self.model = YOLO('yolov8n.pt')
        
        # UI toggles
        self.show_boxes = True
        self.show_labels = True
        self.show_stats = True
        self.show_path = True
        self.show_zones = False
        
        # Detection settings
        self.conf_threshold = 0.5
        
        # Important classes only
        self.priority_classes = ['person', 'car', 'truck', 'bus', 'chair', 'couch', 'bottle']
        
        # Clean color palette
        self.colors = {
            'person': (46, 204, 113),    # Emerald green
            'car': (52, 152, 219),       # Sky blue
            'truck': (52, 152, 219),
            'bus': (52, 152, 219),
            'chair': (241, 196, 15),     # Golden
            'couch': (241, 196, 15),
            'bottle': (230, 126, 34),    # Orange
            'default': (149, 165, 166),  # Gray
        }
        
        # State
        self.fps_history = deque(maxlen=20)
        
        print("✅ Ready!\n")
        print("Controls:")
        print("  Q - Quit")
        print("  B - Toggle Boxes")
        print("  L - Toggle Labels")
        print("  S - Toggle Stats")
        print("  P - Toggle Path")
        print("  Z - Toggle Danger Zones")
        print("=" * 60)
    
    def draw_minimal_header(self, frame):
        """Minimal clean header"""
        h, w = frame.shape[:2]
        
        # Thin dark bar
        cv2.rectangle(frame, (0, 0), (w, 50), (25, 25, 25), -1)
        
        # Logo
        cv2.putText(frame, "VAJRAA", (20, 32),
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 215, 0), 2)
        
        # Status (right side)
        status = "ACTIVE"
        cv2.circle(frame, (w - 100, 25), 5, (46, 204, 113), -1)
        cv2.putText(frame, status, (w - 85, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def draw_clean_boxes(self, frame, detections):
        """Clean, minimal bounding boxes"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            
            # Filter to priority classes
            if class_name not in self.priority_classes:
                continue
            
            color = self.colors.get(class_name, self.colors['default'])
            
            # Thin boxes
            if self.show_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Minimal labels
            if self.show_labels:
                label = f"{class_name}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Small label box
                cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+10, y1), color, -1)
                cv2.putText(frame, label, (x1+5, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_minimal_stats(self, frame, fps, person_count, total_objects):
        """Minimal stats overlay"""
        h, w = frame.shape[:2]
        
        # Compact stats bar at bottom
        bar_height = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-bar_height), (w, h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        y = h - 15
        
        # FPS
        cv2.putText(frame, f"FPS {fps:.0f}", (20, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
        
        # Objects
        cv2.putText(frame, f"Objects {total_objects}", (150, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # People
        if person_count > 0:
            cv2.putText(frame, f"People {person_count}", (300, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (46, 204, 113), 1)
        
        # Controls hint
        cv2.putText(frame, "[Q]Quit [B]Boxes [L]Labels [S]Stats [P]Path", 
                   (w - 450, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    def draw_clean_path(self, frame):
        """Clean path visualization"""
        h, w = frame.shape[:2]
        
        # Drone position (bottom center)
        drone_x, drone_y = w // 2, h - 80
        
        # Simple drone icon
        cv2.circle(frame, (drone_x, drone_y), 15, (0, 255, 255), 2)
        cv2.circle(frame, (drone_x, drone_y), 3, (0, 255, 255), -1)
        
        # Target (top center)
        target_x, target_y = w // 2, 100
        cv2.drawMarker(frame, (target_x, target_y), (46, 204, 113),
                      cv2.MARKER_STAR, 20, 2)
        
        # Simple path line
        cv2.line(frame, (drone_x, drone_y), (target_x, target_y),
                (100, 100, 100), 1, cv2.LINE_AA)
    
    def draw_clean_zones(self, frame, detections):
        """Minimal danger zones"""
        for det in detections:
            if det['class'] not in self.priority_classes:
                continue
            
            x1, y1, x2, y2 = det['bbox']
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Small circle around high-priority objects
            if det['class'] == 'person':
                radius = max((x2-x1), (y2-y1)) // 2 + 20
                cv2.circle(frame, (center_x, center_y), radius, (46, 204, 113), 1)
    
    def draw_side_panel(self, frame, detections):
        """Optional detailed stats panel"""
        h, w = frame.shape[:2]
        
        # Count by class
        class_counts = {}
        for det in detections:
            if det['class'] in self.priority_classes:
                cls = det['class']
                class_counts[cls] = class_counts.get(cls, 0) + 1
        
        if not class_counts:
            return
        
        # Panel dimensions
        panel_w = 200
        panel_h = min(len(class_counts) * 40 + 60, h - 100)
        panel_x = w - panel_w - 20
        panel_y = 70
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (70, 70, 70), 1)
        
        # Title
        cv2.putText(frame, "DETECTIONS", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # List
        y_off = panel_y + 50
        for cls, count in sorted(class_counts.items()):
            color = self.colors.get(cls, self.colors['default'])
            
            # Dot
            cv2.circle(frame, (panel_x + 15, y_off - 5), 4, color, -1)
            
            # Text
            text = f"{cls}: {count}"
            cv2.putText(frame, text, (panel_x + 30, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            
            y_off += 35
    
    def run(self):
        """Run system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            return
        
        print("✅ System running...\n")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect
                results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
                
                detections = []
                person_count = 0
                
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
                            
                            if class_name == 'person':
                                person_count += 1
                
                # FPS
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                self.fps_history.append(fps)
                avg_fps = np.mean(self.fps_history)
                
                # Draw UI
                self.draw_minimal_header(frame)
                
                if self.show_zones:
                    self.draw_clean_zones(frame, detections)
                
                if self.show_path:
                    self.draw_clean_path(frame)
                
                self.draw_clean_boxes(frame, detections)
                
                if self.show_stats:
                    self.draw_minimal_stats(frame, avg_fps, person_count, len(detections))
                    self.draw_side_panel(frame, detections)
                
                # Show
                cv2.imshow('VAJRAA Professional System', frame)
                
                # Keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('b') or key == ord('B'):
                    self.show_boxes = not self.show_boxes
                    print(f"Boxes: {'ON' if self.show_boxes else 'OFF'}")
                elif key == ord('l') or key == ord('L'):
                    self.show_labels = not self.show_labels
                    print(f"Labels: {'ON' if self.show_labels else 'OFF'}")
                elif key == ord('s') or key == ord('S'):
                    self.show_stats = not self.show_stats
                    print(f"Stats: {'ON' if self.show_stats else 'OFF'}")
                elif key == ord('p') or key == ord('P'):
                    self.show_path = not self.show_path
                    print(f"Path: {'ON' if self.show_path else 'OFF'}")
                elif key == ord('z') or key == ord('Z'):
                    self.show_zones = not self.show_zones
                    print(f"Zones: {'ON' if self.show_zones else 'OFF'}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n✅ Session complete")

if __name__ == "__main__":
    system = VAJRAACleanUI()
    system.run()
