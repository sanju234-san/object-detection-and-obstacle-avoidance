"""
VAJRAA Complete System with GPS Navigator
Clean UI + Object Detection + GPS Waypoint Navigation
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.navigation.gps_navigator import GPSNavigator

class VAJRAANavigatorSystem:
    """Complete system with GPS navigation"""
    
    def __init__(self):
        print("╔══════════════════════════════════════════════════════════╗")
        print("║    VAJRAA AUTONOMOUS NAVIGATION & DETECTION SYSTEM       ║")
        print("╚══════════════════════════════════════════════════════════╝")
        
        # Load detection model
        print("\n⏳ Loading detection model...")
        self.model = YOLO('yolov8n.pt')
        
        # GPS Navigator
        print("⏳ Initializing GPS navigator...")
        self.navigator = GPSNavigator()
        
        # Set home position (example coordinates)
        self.navigator.set_home_position(28.6139, 77.2090, 50.0)  # New Delhi
        
        # Add sample waypoints
        self.navigator.add_waypoint(28.6239, 77.2190, 60.0)  # ~1.4km NE
        self.navigator.add_waypoint(28.6339, 77.2290, 70.0)  # Another ~1.4km NE
        
        # UI settings
        self.show_boxes = True
        self.show_stats = True
        self.show_nav = True
        
        # Priority classes
        self.priority_classes = ['person', 'car', 'truck', 'bus', 'chair']
        
        # Colors
        self.colors = {
            'person': (46, 204, 113),
            'car': (52, 152, 219),
            'truck': (52, 152, 219),
            'bus': (52, 152, 219),
            'chair': (241, 196, 15),
            'default': (149, 165, 166),
        }
        
        # Simulated drone position
        self.current_position = (0, 0, 50)  # Local NED
        self.altitude = 50.0
        self.speed = 5.0
        
        # FPS tracking
        self.fps_history = deque(maxlen=20)
        
        print("✅ System ready!\n")
        print("Waypoints loaded:")
        for i, wp in enumerate(self.navigator.waypoints, 1):
            print(f"  {i}. ({wp.latitude:.4f}, {wp.longitude:.4f}) @ {wp.altitude}m")
        
        print("\nControls:")
        print("  Q - Quit  |  N - Next Waypoint  |  R - Reset Navigation")
        print("  B - Toggle Boxes  |  S - Toggle Stats  |  V - Toggle Nav Panel")
        print("=" * 60)
    
    def draw_header(self, frame):
        """Clean header"""
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 50), (25, 25, 25), -1)
        
        # Logo
        cv2.putText(frame, "VAJRAA", (20, 32),
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 215, 0), 2)
        
        # Mode
        mode = "NAVIGATING" if len(self.navigator.waypoints) > 0 else "STANDBY"
        color = (46, 204, 113) if mode == "NAVIGATING" else (149, 165, 166)
        cv2.putText(frame, mode, (w - 150, 32),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def draw_navigation_panel(self, frame):
        """GPS navigation panel"""
        h, w = frame.shape[:2]
        
        # Panel on left side
        panel_w = 280
        panel_h = 200
        panel_x = 20
        panel_y = 70
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (255, 215, 0), 2)
        
        # Title
        cv2.putText(frame, "GPS NAVIGATION", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 215, 0), 2)
        
        y_off = panel_y + 55
        
        # Current waypoint
        current_wp = self.navigator.get_current_waypoint()
        if current_wp:
            wp_idx = self.navigator.current_waypoint_index + 1
            total_wps = len(self.navigator.waypoints)
            
            cv2.putText(frame, f"Waypoint: {wp_idx}/{total_wps}", 
                       (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_off += 30
            
            # Coordinates
            cv2.putText(frame, f"Lat: {current_wp.latitude:.4f}", 
                       (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            y_off += 25
            
            cv2.putText(frame, f"Lon: {current_wp.longitude:.4f}", 
                       (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            y_off += 25
            
            cv2.putText(frame, f"Alt: {current_wp.altitude:.0f}m", 
                       (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            y_off += 35
            
            # Progress bar
            progress = wp_idx / total_wps
            bar_w = panel_w - 30
            filled_w = int(bar_w * progress)
            
            cv2.rectangle(frame, (panel_x + 15, y_off),
                         (panel_x + 15 + bar_w, y_off + 12),
                         (50, 50, 50), -1)
            cv2.rectangle(frame, (panel_x + 15, y_off),
                         (panel_x + 15 + filled_w, y_off + 12),
                         (46, 204, 113), -1)
            
            cv2.putText(frame, f"{int(progress*100)}%", 
                       (panel_x + panel_w - 50, y_off + 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "No waypoints", (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    def draw_flight_data(self, frame, fps, detections):
        """Flight data on right side"""
        h, w = frame.shape[:2]
        
        panel_w = 220
        panel_h = 180
        panel_x = w - panel_w - 20
        panel_y = 70
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y),
                     (panel_x + panel_w, panel_y + panel_h),
                     (52, 152, 219), 2)
        
        # Title
        cv2.putText(frame, "FLIGHT DATA", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (52, 152, 219), 2)
        
        y_off = panel_y + 55
        
        # Stats
        stats = [
            ("FPS", f"{fps:.0f}", (46, 204, 113)),
            ("Altitude", f"{self.altitude:.0f}m", (52, 152, 219)),
            ("Speed", f"{self.speed:.1f}m/s", (241, 196, 15)),
            ("Objects", f"{len(detections)}", (149, 165, 166)),
        ]
        
        for label, value, color in stats:
            cv2.putText(frame, f"{label}:", (panel_x + 15, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(frame, value, (panel_x + 125, y_off),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_off += 30
    
    def draw_boxes(self, frame, detections):
        """Clean detection boxes"""
        for det in detections:
            if det['class'] not in self.priority_classes:
                continue
            
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            conf = det['confidence']
            
            color = self.colors.get(class_name, self.colors['default'])
            
            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Label
            label = f"{class_name}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1-th-8), (x1+tw+10, y1), color, -1)
            cv2.putText(frame, label, (x1+5, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_bottom_bar(self, frame):
        """Bottom control hints"""
        h, w = frame.shape[:2]
        
        cv2.rectangle(frame, (0, h-35), (w, h), (25, 25, 25), -1)
        
        hints = "[Q]Quit [N]Next WP [R]Reset [B]Boxes [S]Stats [V]Nav"
        cv2.putText(frame, hints, (20, h-12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    
    def run(self):
        """Run complete system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            return
        
        print("\n✅ System running...\n")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect objects
                results = self.model.predict(frame, conf=0.5, verbose=False)
                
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
                
                # FPS
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                self.fps_history.append(fps)
                avg_fps = np.mean(self.fps_history)
                
                # Draw UI
                self.draw_header(frame)
                
                if self.show_boxes:
                    self.draw_boxes(frame, detections)
                
                if self.show_nav:
                    self.draw_navigation_panel(frame)
                
                if self.show_stats:
                    self.draw_flight_data(frame, avg_fps, detections)
                
                self.draw_bottom_bar(frame)
                
                # Show frame
                cv2.imshow('VAJRAA Navigator System', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('n') or key == ord('N'):
                    if self.navigator.advance_waypoint():
                        print(f"✓ Advanced to waypoint {self.navigator.current_waypoint_index + 1}")
                    else:
                        print("✓ Mission complete!")
                elif key == ord('r') or key == ord('R'):
                    self.navigator.current_waypoint_index = 0
                    print("🔄 Navigation reset")
                elif key == ord('b') or key == ord('B'):
                    self.show_boxes = not self.show_boxes
                elif key == ord('s') or key == ord('S'):
                    self.show_stats = not self.show_stats
                elif key == ord('v') or key == ord('V'):
                    self.show_nav = not self.show_nav
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n✅ Session complete")

if __name__ == "__main__":
    system = VAJRAANavigatorSystem()
    system.run()
