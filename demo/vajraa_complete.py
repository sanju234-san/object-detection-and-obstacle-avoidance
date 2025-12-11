"""
VAJRAA Complete Autonomous Drone System
- Multi-object detection with bounding boxes
- Real-time path planning visualization
- Obstacle avoidance trajectory display
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import math

class VAJRAACompleteSystem:
    """Complete system with detection boxes and path planning"""
    
    def __init__(self):
        print("=" * 90)
        print("╔══════════════════════════════════════════════════════════════════════════════════╗")
        print("║              VAJRAA COMPLETE AUTONOMOUS DRONE DETECTION SYSTEM                       ║")
        print("║         Multi-Object Detection + Real-Time Path Planning & Avoidance                 ║")
        print("╚══════════════════════════════════════════════════════════════════════════════════╝")
        print("=" * 90)
        
        # Load YOLOv8 DETECTION model (not classifier)
        print("\n🔄 Loading YOLOv8 Detection Model (for bounding boxes)...")
        self.model = YOLO('yolov8n.pt')  # Detection model with 80 classes
        
        # Relevant classes to detect (filter from 80 COCO classes)
        self.relevant_classes = {
            'person': 0,
            'bicycle': 1,
            'car': 2,
            'motorcycle': 3,
            'bus': 5,
            'truck': 7,
            'traffic light': 9,
            'fire hydrant': 10,
            'stop sign': 11,
            'chair': 56,
            'couch': 57,
            'potted plant': 58,
            'bed': 59,
            'dining table': 60,
            'toilet': 61,
            'tv': 62,
            'laptop': 63,
            'cell phone': 67,
            'bottle': 39,
        }
        
        # Obstacle priorities (higher = more dangerous)
        self.obstacle_priority = {
            'person': 10,  # Highest priority
            'car': 8,
            'truck': 8,
            'bus': 8,
            'chair': 3,
            'table': 3,
            'couch': 4,
            'potted plant': 2,
        }
        
        # Colors for different object types
        self.colors = {
            'person': (0, 255, 0),       # Green
            'car': (255, 0, 0),          # Blue
            'truck': (255, 0, 0),
            'bus': (255, 100, 0),
            'chair': (0, 165, 255),      # Orange
            'couch': (0, 165, 255),
            'table': (0, 165, 255),
            'potted plant': (0, 255, 255),  # Yellow
            'default': (147, 20, 255),   # Purple
        }
        
        # Path planning
        self.drone_position = None
        self.target_position = None
        self.planned_path = deque(maxlen=50)
        self.current_obstacles = []
        
        # Simulated drone state
        self.altitude = 15.0  # meters
        self.speed = 3.0  # m/s
        self.heading = 0.0  # degrees
        
        # Performance
        self.fps_history = deque(maxlen=30)
        self.detection_count_history = deque(maxlen=100)
        
        print("✅ System Initialized!")
        print(f"✅ Monitoring {len(self.relevant_classes)} object types")
        print("\n🎮 Controls:")
        print("  [Q] Quit | [S] Screenshot | [R] Reset | [SPACE] Pause")
        print("  [T] Set Target | [C] Clear Path")
        print("=" * 90)
    
    def draw_header(self, frame):
        """Draw VAJRAA header with gradient"""
        h, w = frame.shape[:2]
        header_h = 80
        
        # Gradient
        overlay = frame.copy()
        for i in range(header_h):
            alpha = i / header_h
            color = (int(50 - 30*alpha), int(20 - 10*alpha), int(10 - 5*alpha))
            cv2.line(overlay, (0, i), (w, i), color, 1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        
        # Title
        cv2.putText(frame, "VAJRAA", (15, 35),
                   cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 215, 0), 3)
        cv2.putText(frame, "Autonomous Detection & Path Planning", (15, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Divider
        cv2.line(frame, (0, header_h), (w, header_h), (255, 215, 0), 2)
    
    def draw_detection_boxes(self, frame, detections):
        """Draw bounding boxes for all detected objects"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            confidence = det['confidence']
            
            # Get color
            color = self.colors.get(class_name, self.colors['default'])
            
            # Priority indicator
            priority = self.obstacle_priority.get(class_name, 1)
            thickness = 3 if priority >= 8 else 2
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw filled box for high priority
            if priority >= 8:
                cv2.rectangle(frame, (x1, y1-25), (x2, y1), color, -1)
                label_color = (255, 255, 255)
            else:
                label_color = color
            
            # Label
            label = f"{class_name} {confidence:.0f}%"
            cv2.putText(frame, label, (x1+5, y1-8 if priority >= 8 else y1-8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, label_color, 2)
            
            # Center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 4, color, -1)
            
            # Distance indicator (simulated)
            distance = np.random.randint(3, 20)  # Simulated distance
            cv2.putText(frame, f"{distance}m", (center_x + 10, center_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    def draw_path_planning(self, frame):
        """Draw planned path and avoidance trajectory"""
        h, w = frame.shape[:2]
        
        # Drone position (center bottom)
        if self.drone_position is None:
            self.drone_position = (w // 2, h - 100)
        
        drone_x, drone_y = self.drone_position
        
        # Draw drone icon
        cv2.circle(frame, (drone_x, drone_y), 25, (0, 255, 255), 3)
        cv2.circle(frame, (drone_x, drone_y), 4, (0, 255, 255), -1)
        cv2.putText(frame, "DRONE", (drone_x - 30, drone_y + 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Target position
        if self.target_position is None:
            self.target_position = (w // 2, 150)
        
        target_x, target_y = self.target_position
        
        # Draw target
        cv2.drawMarker(frame, (target_x, target_y), (0, 255, 0), 
                      cv2.MARKER_STAR, 30, 3)
        cv2.putText(frame, "TARGET", (target_x + 20, target_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw planned path
        if len(self.planned_path) > 1:
            # Draw path line
            points = np.array(list(self.planned_path), dtype=np.int32)
            cv2.polylines(frame, [points], False, (0, 255, 0), 2)
            
            # Draw waypoints
            for i, point in enumerate(self.planned_path):
                cv2.circle(frame, point, 3, (0, 255, 0), -1)
        
        # Draw direct path (for comparison)
        cv2.line(frame, (drone_x, drone_y), (target_x, target_y), 
                (100, 100, 100), 1, cv2.LINE_AA)
    
    def draw_obstacle_zones(self, frame, detections):
        """Draw danger zones around obstacles"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Calculate danger radius based on object size
            obj_width = x2 - x1
            obj_height = y2 - y1
            danger_radius = int(max(obj_width, obj_height) * 0.8)
            
            # Draw danger zone (semi-transparent)
            overlay = frame.copy()
            cv2.circle(overlay, (center_x, center_y), danger_radius, 
                      (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            
            # Draw zone border
            cv2.circle(frame, (center_x, center_y), danger_radius, 
                      (0, 0, 255), 1)
    
    def draw_stats_panel(self, frame, fps, detection_count, person_count):
        """Draw statistics panel"""
        h, w = frame.shape[:2]
        
        # Panel dimensions
        panel_w = 300
        panel_h = 220
        panel_x = w - panel_w - 15
        panel_y = 100
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (255, 215, 0), 2)
        
        # Title
        cv2.putText(frame, "FLIGHT DATA", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 215, 0), 2)
        
        y_offset = panel_y + 50
        spacing = 28
        
        # Stats
        stats = [
            ("FPS", f"{fps:.1f}", (0, 255, 0)),
            ("Altitude", f"{self.altitude:.1f}m", (0, 255, 255)),
            ("Speed", f"{self.speed:.1f}m/s", (255, 255, 0)),
            ("Heading", f"{self.heading:.0f}°", (255, 255, 255)),
            ("Objects", f"{detection_count}", (255, 165, 0)),
            ("People", f"{person_count}", (0, 255, 0)),
        ]
        
        for label, value, color in stats:
            cv2.putText(frame, f"{label}:", (panel_x + 15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(frame, value, (panel_x + 150, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_offset += spacing
    
    def calculate_avoidance_path(self, detections):
        """Calculate path that avoids obstacles"""
        if not self.drone_position or not self.target_position:
            return
        
        drone_x, drone_y = self.drone_position
        target_x, target_y = self.target_position
        
        # Simple path planning: create waypoints avoiding obstacles
        self.planned_path.clear()
        
        # Start point
        self.planned_path.append((drone_x, drone_y))
        
        # If obstacles detected, create avoidance waypoints
        if detections:
            # Find closest obstacle
            closest_obs = None
            min_dist = float('inf')
            
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                obs_center_x = (x1 + x2) // 2
                obs_center_y = (y1 + y2) // 2
                
                dist = math.sqrt((obs_center_x - drone_x)**2 + (obs_center_y - drone_y)**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_obs = (obs_center_x, obs_center_y, det)
            
            if closest_obs and min_dist < 300:  # If obstacle is close
                obs_x, obs_y, det = closest_obs
                
                # Create waypoint that goes around obstacle
                # Calculate perpendicular direction
                dx = target_x - drone_x
                dy = target_y - drone_y
                
                # Go around to the right
                avoid_x = obs_x + 100
                avoid_y = obs_y
                
                self.planned_path.append((avoid_x, avoid_y))
        
        # Add intermediate waypoints
        steps = 5
        for i in range(1, steps):
            if len(self.planned_path) > 1:
                last_x, last_y = self.planned_path[-1]
            else:
                last_x, last_y = drone_x, drone_y
            
            t = i / steps
            inter_x = int(last_x + (target_x - last_x) * t)
            inter_y = int(last_y + (target_y - last_y) * t)
            self.planned_path.append((inter_x, inter_y))
        
        # End point
        self.planned_path.append((target_x, target_y))
    
    def run(self):
        """Run the complete system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("\n❌ Error: Cannot open webcam")
            return
        
        print("\n✅ VAJRAA Complete System Active\n")
        
        frame_count = 0
        start_time = time.time()
        paused = False
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Detect objects
                    results = self.model.predict(frame, conf=0.4, verbose=False)
                    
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
                                
                                # Filter to relevant classes
                                if class_name in self.relevant_classes or class_name == 'person':
                                    detections.append({
                                        'bbox': (x1, y1, x2, y2),
                                        'confidence': conf * 100,
                                        'class': class_name,
                                    })
                                    
                                    if class_name == 'person':
                                        person_count += 1
                    
                    # Calculate path
                    self.calculate_avoidance_path(detections)
                    
                    # Calculate FPS
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    self.fps_history.append(fps)
                    avg_fps = np.mean(self.fps_history)
                
                # Draw everything
                self.draw_header(frame)
                self.draw_obstacle_zones(frame, detections)
                self.draw_path_planning(frame)
                self.draw_detection_boxes(frame, detections)
                self.draw_stats_panel(frame, avg_fps, len(detections), person_count)
                
                # Show frame
                cv2.imshow('VAJRAA Complete Autonomous System', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('s') or key == ord('S'):
                    filename = f"vajraa_complete_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Saved: {filename}")
                elif key == ord('r') or key == ord('R'):
                    self.planned_path.clear()
                    print("🔄 Path reset")
                elif key == ord(' '):
                    paused = not paused
                elif key == ord('c') or key == ord('C'):
                    self.planned_path.clear()
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n✅ VAJRAA Session Complete")

if __name__ == "__main__":
    system = VAJRAACompleteSystem()
    system.run()
