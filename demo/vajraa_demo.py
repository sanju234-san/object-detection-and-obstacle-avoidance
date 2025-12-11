"""
VAJRAA - Advanced Drone Obstacle Detection & Avoidance System
Multi-object detection with people counting and interactive UI
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import defaultdict

class VAJRAADetectionSystem:
    """VAJRAA Drone Detection System with enhanced UI"""
    
    def __init__(self):
        print("=" * 80)
        print("╔═══════════════════════════════════════════════════════════════════════════╗")
        print("║                    VAJRAA DRONE DETECTION SYSTEM                          ║")
        print("║              Autonomous Obstacle Detection & Avoidance                    ║")
        print("╚═══════════════════════════════════════════════════════════════════════════╝")
        print("=" * 80)
        
        # Load YOLOv8 detection model (not classification)
        print("\n🔄 Loading YOLOv8 Detection Model...")
        self.model = YOLO('yolov8n.pt')  # Pretrained detection model
        
        # Detection settings
        self.conf_threshold = 0.5
        self.iou_threshold = 0.45
        
        # Tracking
        self.object_counts = defaultdict(int)
        self.people_count = 0
        self.total_objects = 0
        
        # Colors for different classes (BGR)
        self.colors = {
            'person': (0, 255, 0),      # Green for people
            'car': (255, 0, 0),         # Blue for vehicles
            'truck': (255, 0, 0),
            'motorcycle': (255, 165, 0),
            'chair': (0, 165, 255),     # Orange for furniture
            'couch': (0, 165, 255),
            'potted plant': (0, 255, 255),  # Yellow for plants
            'default': (147, 20, 255)   # Purple for others
        }
        
        # Performance metrics
        self.fps_history = []
        self.detection_history = []
        
        print("✅ System Ready!")
        print("\n📋 Controls:")
        print("  [Q] - Quit")
        print("  [S] - Save Screenshot")
        print("  [R] - Reset Counters")
        print("  [D] - Toggle Detection Boxes")
        print("  [C] - Toggle Confidence Display")
        print("=" * 80)
    
    def draw_vajraa_header(self, frame):
        """Draw VAJRAA branded header"""
        h, w = frame.shape[:2]
        
        # Create gradient header background
        header_height = 120
        overlay = frame.copy()
        
        # Gradient from dark blue to lighter blue
        for i in range(header_height):
            alpha = i / header_height
            color = (int(139 * (1-alpha) + 50 * alpha),  # B
                    int(69 * (1-alpha) + 20 * alpha),    # G
                    int(19 * (1-alpha) + 10 * alpha))    # R
            cv2.line(overlay, (0, i), (w, i), color, 1)
        
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # VAJRAA logo/title
        cv2.putText(frame, "VAJRAA", (20, 45),
                   cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 215, 0), 3)
        cv2.putText(frame, "Autonomous Drone System", (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Status indicator (blinking green dot)
        status_x = w - 150
        blink = int(time.time() * 2) % 2
        color = (0, 255, 0) if blink else (0, 200, 0)
        cv2.circle(frame, (status_x, 40), 8, color, -1)
        cv2.putText(frame, "ACTIVE", (status_x + 15, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Divider line
        cv2.line(frame, (0, header_height), (w, header_height), (255, 215, 0), 2)
    
    def draw_stats_panel(self, frame, fps, people_count, total_objects):
        """Draw statistics panel"""
        h, w = frame.shape[:2]
        
        # Panel position (bottom right)
        panel_w = 300
        panel_h = 200
        panel_x = w - panel_w - 20
        panel_y = h - panel_h - 20
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (255, 215, 0), 2)
        
        # Title
        cv2.putText(frame, "DETECTION STATS", (panel_x + 10, panel_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 215, 0), 2)
        
        # Stats
        y_offset = panel_y + 60
        line_height = 30
        
        stats = [
            (f"FPS: {fps:.1f}", (0, 255, 0)),
            (f"People: {people_count}", (0, 255, 255)),
            (f"Objects: {total_objects}", (255, 255, 255)),
        ]
        
        for i, (text, color) in enumerate(stats):
            y = y_offset + i * line_height
            cv2.putText(frame, text, (panel_x + 15, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Detection bar chart (mini visualization)
        if people_count > 0:
            bar_y = y_offset + len(stats) * line_height + 10
            bar_w = int((people_count / max(10, people_count)) * (panel_w - 30))
            cv2.rectangle(frame, (panel_x + 15, bar_y), 
                         (panel_x + 15 + bar_w, bar_y + 15), 
                         (0, 255, 255), -1)
    
    def draw_object_list(self, frame, detections):
        """Draw list of detected objects"""
        h, w = frame.shape[:2]
        
        # Panel position (left side)
        panel_x = 20
        panel_y = 140
        panel_w = 250
        
        # Count objects by class
        class_counts = defaultdict(int)
        for det in detections:
            class_counts[det['class']] += 1
        
        if not class_counts:
            return
        
        panel_h = min(len(class_counts) * 35 + 50, h - panel_y - 20)
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (255, 215, 0), 2)
        
        # Title
        cv2.putText(frame, "DETECTED OBJECTS", (panel_x + 10, panel_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 215, 0), 2)
        
        # List objects
        y_offset = panel_y + 55
        for class_name, count in sorted(class_counts.items()):
            color = self.colors.get(class_name, self.colors['default'])
            
            # Icon (colored circle)
            cv2.circle(frame, (panel_x + 20, y_offset - 5), 6, color, -1)
            
            # Text
            text = f"{class_name}: {count}"
            cv2.putText(frame, text, (panel_x + 35, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset += 30
    
    def draw_detection_boxes(self, frame, detections):
        """Draw bounding boxes for detected objects"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            
            # Get color for this class
            color = self.colors.get(class_name, self.colors['default'])
            
            # Draw box
            thickness = 3 if class_name == 'person' else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Label background
            label = f"{class_name} {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(frame, (x1, y1 - label_h - 10), 
                         (x1 + label_w + 10, y1), color, -1)
            
            # Label text
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 4, color, -1)
    
    def draw_drone_hud(self, frame):
        """Draw heads-up display like a drone interface"""
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Crosshair
        color = (0, 255, 255)
        cv2.circle(frame, (center_x, center_y), 80, color, 2)
        cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        # Crosshair lines
        line_len = 25
        gap = 80
        cv2.line(frame, (center_x - gap - line_len, center_y), 
                (center_x - gap, center_y), color, 2)
        cv2.line(frame, (center_x + gap, center_y), 
                (center_x + gap + line_len, center_y), color, 2)
        cv2.line(frame, (center_x, center_y - gap - line_len), 
                (center_x, center_y - gap), color, 2)
        cv2.line(frame, (center_x, center_y + gap), 
                (center_x, center_y + gap + line_len), color, 2)
        
        # Altitude indicator (fake)
        altitude_text = "ALT: 15.3m"
        cv2.putText(frame, altitude_text, (center_x - 50, center_y + 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def run(self):
        """Run the detection system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("\n❌ Error: Cannot open webcam")
            return
        
        print("\n✅ VAJRAA System Active\n")
        
        frame_count = 0
        start_time = time.time()
        
        show_boxes = True
        show_confidence = True
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Run detection
                results = self.model.predict(
                    frame, 
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False
                )
                
                # Process detections
                detections = []
                people_count = 0
                
                if results and len(results) > 0:
                    result = results[0]
                    if hasattr(result, 'boxes') and len(result.boxes) > 0:
                        boxes = result.boxes
                        
                        for box in boxes:
                            # Get box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            confidence = float(box.conf[0])
                            class_id = int(box.cls[0])
                            class_name = result.names[class_id]
                            
                            detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'confidence': confidence,
                                'class': class_name,
                                'class_id': class_id
                            })
                            
                            if class_name == 'person':
                                people_count += 1
                
                total_objects = len(detections)
                
                # Calculate FPS
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                self.fps_history.append(fps)
                if len(self.fps_history) > 30:
                    self.fps_history.pop(0)
                avg_fps = np.mean(self.fps_history)
                
                # Draw all UI elements
                self.draw_vajraa_header(frame)
                
                if show_boxes:
                    self.draw_detection_boxes(frame, detections)
                
                self.draw_drone_hud(frame)
                self.draw_stats_panel(frame, avg_fps, people_count, total_objects)
                self.draw_object_list(frame, detections)
                
                # Show frame
                cv2.imshow('VAJRAA Drone Detection System', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('s') or key == ord('S'):
                    filename = f"vajraa_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Screenshot saved: {filename}")
                elif key == ord('r') or key == ord('R'):
                    frame_count = 0
                    start_time = time.time()
                    print("🔄 Counters reset")
                elif key == ord('d') or key == ord('D'):
                    show_boxes = not show_boxes
                    print(f"📦 Detection boxes: {'ON' if show_boxes else 'OFF'}")
                elif key == ord('c') or key == ord('C'):
                    show_confidence = not show_confidence
                    print(f"💯 Confidence display: {'ON' if show_confidence else 'OFF'}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            print("\n" + "=" * 80)
            print("VAJRAA Session Complete")
            print("=" * 80)
            print(f"Frames Processed: {frame_count}")
            print(f"Average FPS: {avg_fps:.2f}")
            print(f"Duration: {elapsed:.1f}s")
            print("=" * 80)

if __name__ == "__main__":
    system = VAJRAADetectionSystem()
    system.run()
