"""
VAJRAA Autonomous Drone System - Final Integrated Demo
Uses custom-trained 13-class model with real obstacle avoidance navigation
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config.config import PLANNING

class VAJRAAAutonomousSystem:
    """Integrated system with custom model and autonomous navigation"""
    
    def __init__(self, model_path='models/yolov8n_classifier.pt'):
        print("=" * 80)
        print("╔═══════════════════════════════════════════════════════════════════════════╗")
        print("║                  VAJRAA AUTONOMOUS DRONE SYSTEM                           ║")
        print("║         Professional Obstacle Detection & Path Avoidance                 ║")
        print("╚═══════════════════════════════════════════════════════════════════════════╝")
        print("=" * 80)
        
        # Load CUSTOM trained model
        print(f"\n🔄 Loading Custom Trained Model: {model_path}")
        
        if not Path(model_path).exists():
            print(f"❌ Error: Custom model not found at {model_path}")
            print("Please ensure the model is trained first.")
            sys.exit(1)
        
        self.model = YOLO(model_path)
        
        # YOUR 13 custom classes
        self.obstacle_classes = [
            'chair', 'door', 'fence', 'garbage_bin', 'obstacle',
            'plant', 'pothole', 'stairs', 'table', 'vehicle',
            'tree', 'forest', 'mountains'
        ]
        
        # Avoidance strategies for each obstacle type
        self.avoidance_strategies = {
            # Ground obstacles
            'chair': {'action': 'GO_AROUND', 'direction': 'RIGHT', 'altitude_change': 0},
            'door': {'action': 'TURN', 'direction': 'LEFT', 'altitude_change': 0},
            'fence': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +3},
            'garbage_bin': {'action': 'GO_AROUND', 'direction': 'LEFT', 'altitude_change': 0},
            'obstacle': {'action': 'AVOID', 'direction': 'RIGHT', 'altitude_change': +2},
            'plant': {'action': 'GO_AROUND', 'direction': 'RIGHT', 'altitude_change': 0},
            'pothole': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +2},
            'stairs': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +3},
            'table': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +2},
            'vehicle': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +3},
            
            # Aerial obstacles
            'tree': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +5},
            'forest': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +10},
            'mountains': {'action': 'CLIMB', 'direction': 'UP', 'altitude_change': +15},
        }
        
        # Navigation state
        self.current_obstacle = None
        self.avoidance_active = False
        self.current_strategy = None
        self.simulated_altitude = 10.0  # meters
        self.simulated_speed = 0.0  # m/s
        
        # Performance
        self.fps_history = []
        self.detection_confidence_threshold = 70.0  # Only act on high confidence
        
        print("✅ VAJRAA System Ready!")
        print(f"✅ Loaded {len(self.obstacle_classes)} obstacle classes")
        print("\n📋 Custom Obstacle Classes:")
        for i, cls in enumerate(self.obstacle_classes, 1):
            print(f"  {i:2d}. {cls}")
        
        print("\n🎮 Controls:")
        print("  [Q] - Quit | [S] - Screenshot | [R] - Reset | [SPACE] - Pause")
        print("=" * 80)
    
    def draw_vajraa_header(self, frame):
        """Professional VAJRAA header"""
        h, w = frame.shape[:2]
        header_height = 100
        
        # Gradient background
        overlay = frame.copy()
        for i in range(header_height):
            alpha = i / header_height
            color = (int(40 + 20*alpha), int(15 + 10*alpha), int(10 + 5*alpha))
            cv2.line(overlay, (0, i), (w, i), color, 1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Logo
        cv2.putText(frame, "VAJRAA", (15, 40),
                   cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 215, 0), 3)
        cv2.putText(frame, "v1.0", (15, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Status
        status = "AUTONOMOUS MODE" if self.avoidance_active else "STANDBY"
        status_color = (0, 165, 255) if self.avoidance_active else (0, 255, 0)
        cv2.putText(frame, status, (w - 250, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Active indicator
        if self.avoidance_active:
            blink = int(time.time() * 3) % 2
            if blink:
                cv2.circle(frame, (w - 270, 35), 6, (0, 0, 255), -1)
        
        cv2.line(frame, (0, header_height), (w, header_height), (255, 215, 0), 2)
    
    def draw_flight_telemetry(self, frame):
        """Draw flight telemetry like a real drone"""
        h, w = frame.shape[:2]
        panel_x = 15
        panel_y = 120
        
        # Telemetry data
        telemetry = [
            ("ALTITUDE", f"{self.simulated_altitude:.1f}m", (0, 255, 255)),
            ("SPEED", f"{self.simulated_speed:.1f}m/s", (0, 255, 0)),
            ("MODE", "AUTO" if self.avoidance_active else "IDLE", (255, 255, 255)),
        ]
        
        for i, (label, value, color) in enumerate(telemetry):
            y = panel_y + i * 30
            cv2.putText(frame, f"{label}:", (panel_x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(frame, value, (panel_x + 100, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def draw_obstacle_alert(self, frame, obstacle_class, confidence, strategy):
        """Draw obstacle alert and avoidance plan"""
        h, w = frame.shape[:2]
        
        if not obstacle_class:
            return
        
        # Alert panel (center top)
        panel_w = 500
        panel_h = 150
        panel_x = (w - panel_w) // 2
        panel_y = 120
        
        # Background with warning color
        overlay = frame.copy()
        alert_color = (0, 0, 200) if confidence > 85 else (0, 100, 200)
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     alert_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_w, panel_y + panel_h), 
                     (0, 0, 255), 3)
        
        # Alert icon (warning triangle)
        triangle_pts = np.array([
            [panel_x + 30, panel_y + 30],
            [panel_x + 50, panel_y + 70],
            [panel_x + 10, panel_y + 70]
        ], np.int32)
        cv2.fillPoly(frame, [triangle_pts], (0, 255, 255))
        cv2.putText(frame, "!", (panel_x + 25, panel_y + 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        
        # Obstacle info
        y_offset = panel_y + 35
        cv2.putText(frame, "OBSTACLE DETECTED", (panel_x + 70, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"{obstacle_class.upper()}", (panel_x + 70, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Confidence: {confidence:.1f}%", (panel_x + 70, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Avoidance action
        if strategy:
            y_offset += 35
            action_text = f"ACTION: {strategy['action']} {strategy['direction']}"
            cv2.putText(frame, action_text, (panel_x + 70, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    def draw_navigation_path(self, frame, strategy):
        """Visualize navigation path and avoidance maneuver"""
        if not strategy:
            return
        
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Draw current position
        cv2.circle(frame, (center_x, center_y), 20, (0, 255, 255), 3)
        cv2.putText(frame, "DRONE", (center_x - 30, center_y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Draw avoidance arrow
        direction = strategy['direction']
        arrow_color = (0, 255, 0)
        arrow_length = 100
        
        if direction == 'UP':
            end_pt = (center_x, center_y - arrow_length)
            cv2.arrowedLine(frame, (center_x, center_y), end_pt, 
                           arrow_color, 4, tipLength=0.3)
        elif direction == 'LEFT':
            end_pt = (center_x - arrow_length, center_y)
            cv2.arrowedLine(frame, (center_x, center_y), end_pt, 
                           arrow_color, 4, tipLength=0.3)
        elif direction == 'RIGHT':
            end_pt = (center_x + arrow_length, center_y)
            cv2.arrowedLine(frame, (center_x, center_y), end_pt, 
                           arrow_color, 4, tipLength=0.3)
        
        # Draw new path
        new_altitude_change = strategy.get('altitude_change', 0)
        if new_altitude_change != 0:
            cv2.putText(frame, f"+{new_altitude_change}m", 
                       (center_x + 30, center_y - arrow_length - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    def process_detection(self, frame):
        """Process frame with custom trained model"""
        results = self.model.predict(frame, verbose=False)
        
        if not results or len(results) == 0:
            return None, 0.0
        
        result = results[0]
        if not hasattr(result, 'probs'):
            return None, 0.0
        
        # Get top prediction
        top1_idx = result.probs.top1
        confidence = result.probs.top1conf.item() * 100
        
        # Get class name
        if top1_idx < len(self.obstacle_classes):
            class_name = self.obstacle_classes[top1_idx]
        else:
            class_name = result.names[top1_idx]
        
        # Only consider high confidence detections
        if confidence < self.detection_confidence_threshold:
            return None, confidence
        
        return class_name, confidence
    
    def run(self):
        """Run integrated system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("\n❌ Error: Cannot open webcam")
            return
        
        print("\n✅ VAJRAA Autonomous System Active\n")
        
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
                    
                    # Detect obstacles
                    obstacle_class, confidence = self.process_detection(frame)
                    
                    # Determine avoidance strategy
                    if obstacle_class and obstacle_class in self.avoidance_strategies:
                        self.current_obstacle = obstacle_class
                        self.current_strategy = self.avoidance_strategies[obstacle_class]
                        self.avoidance_active = True
                        
                        # Update simulated altitude
                        alt_change = self.current_strategy.get('altitude_change', 0)
                        self.simulated_altitude += alt_change * 0.1  # Gradual change
                        self.simulated_speed = 3.5  # Active navigation
                    else:
                        self.avoidance_active = False
                        self.current_strategy = None
                        self.simulated_speed = 2.0  # Cruising
                    
                    # Calculate FPS
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    self.fps_history.append(fps)
                    if len(self.fps_history) > 30:
                        self.fps_history.pop(0)
                
                # Draw UI
                self.draw_vajraa_header(frame)
                self.draw_flight_telemetry(frame)
                
                if self.avoidance_active and self.current_obstacle:
                    self.draw_obstacle_alert(frame, self.current_obstacle, 
                                            confidence, self.current_strategy)
                    self.draw_navigation_path(frame, self.current_strategy)
                
                # FPS display
                avg_fps = np.mean(self.fps_history) if self.fps_history else 0
                cv2.putText(frame, f"FPS: {avg_fps:.1f}", (frame.shape[1] - 120, frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Show frame
                cv2.imshow('VAJRAA Autonomous Drone System', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('s') or key == ord('S'):
                    filename = f"vajraa_flight_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"📸 Saved: {filename}")
                elif key == ord('r') or key == ord('R'):
                    self.simulated_altitude = 10.0
                    frame_count = 0
                    start_time = time.time()
                    print("🔄 Reset")
                elif key == ord(' '):
                    paused = not paused
                    print(f"{'⏸️  Paused' if paused else '▶️  Resumed'}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            print("\n" + "=" * 80)
            print("VAJRAA Flight Session Complete")
            print("=" * 80)
            print(f"Frames: {frame_count} | FPS: {avg_fps:.2f} | Duration: {elapsed:.1f}s")
            print("=" * 80)

if __name__ == "__main__":
    system = VAJRAAAutonomousSystem()
    system.run()
