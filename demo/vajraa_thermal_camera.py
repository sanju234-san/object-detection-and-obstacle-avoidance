"""
VAJRAA Professional Drone Camera View with THERMAL MODE
Full-screen drone HUD with professional overlays and thermal imaging capability
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque
import sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))
from src.navigation.gps_navigator import GPSNavigator
from src.navigation.flight_controller import FlightController

class VajraaThermalCamera:
    """Professional drone camera view with HUD overlay and thermal imaging"""
    
    def __init__(self):
        print("╔══════════════════════════════════════════════════════════╗")
        print("║    VAJRAA PROFESSIONAL DRONE CAMERA - THERMAL EDITION    ║")
        print("╚══════════════════════════════════════════════════════════╝")
        
        # Load model
        print("\n⏳ Initializing detection system...")
        self.model = YOLO('yolov8n.pt')
        
        # GPS Navigator
        self.navigator = GPSNavigator()
        self.navigator.set_home_position(28.6139, 77.2090, 50.0)
        self.navigator.add_waypoint(28.6239, 77.2190, 60.0)
        self.navigator.add_waypoint(28.6339, 77.2290, 70.0)
        
        # Flight Controller (simulation mode)
        print("⏳ Connecting to flight controller...")
        self.flight_controller = FlightController(simulation=True)
        
        # Flight mode
        self.auto_mode = False  # Start in MANUAL mode
        self.mode_text = "MANUAL"
        
        # Thermal mode
        self.thermal_mode = False  # Start in normal mode
        self.thermal_style = cv2.COLORMAP_JET  # Default thermal colormap
        
        # Drone state (will be updated from flight controller)
        self.altitude = 50.0
        self.speed = 5.5
        self.heading = 45.0
        self.battery = 87.0
        self.satellites = 12
        
        # Detection settings (higher threshold = more accurate, less false detections)
        self.conf_threshold = 0.6  # Only show 60%+ confidence detections
        
        # HUD colors (military green theme)
        self.hud_green = (0, 255, 100)
        self.hud_yellow = (0, 255, 255)
        self.hud_red = (0, 0, 255)
        self.hud_gray = (100, 100, 100)
        self.hud_cyan = (255, 255, 0)
        
        self.fps_history = deque(maxlen=20)
        
        print("✅ Drone camera ready!\n")
        print("Controls: Q - Quit | M - Mode | T - Thermal | N - Next WP | F - Fullscreen")
        print("=" * 60)
    
    def apply_thermal_effect(self, frame, detections):
        """Apply thermal imaging effect to frame with realistic heat signatures"""
        # Convert to grayscale first
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Create a heat map where we'll enhance different object temperatures
        heat_map = gray.astype(np.float32)
        
        # Apply different heat signatures based on object type
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            
            # Ensure coordinates are within frame bounds
            h, w = heat_map.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Different heat levels for different objects
            if class_name == 'person':
                # Humans: Warmest (body heat ~98.6°F / 37°C)
                # Brightest = orange/red in thermal
                heat_map[y1:y2, x1:x2] = np.clip(heat_map[y1:y2, x1:x2] * 1.5 + 60, 0, 255)
                
            elif class_name == 'potted plant':
                # Plants: Medium warm (transpiration and photosynthesis)
                # Medium brightness = yellow/green in thermal
                heat_map[y1:y2, x1:x2] = np.clip(heat_map[y1:y2, x1:x2] * 1.2 + 30, 0, 255)
        
        # Convert back to uint8
        heat_map = heat_map.astype(np.uint8)
        
        # Apply thermal colormap
        # Brighter pixels = warmer colors (red/orange)
        # Darker pixels = cooler colors (blue/purple)
        thermal = cv2.applyColorMap(heat_map, self.thermal_style)
        
        return thermal
    
    def draw_crosshair(self, frame):
        """Professional targeting crosshair"""
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        
        color = self.hud_green
        
        # Center circle
        cv2.circle(frame, (cx, cy), 3, color, -1)
        cv2.circle(frame, (cx, cy), 30, color, 2)
        cv2.circle(frame, (cx, cy), 60, color, 1)
        
        # Crosshair lines
        line_len = 40
        gap = 65
        
        # Top
        cv2.line(frame, (cx, cy - gap), (cx, cy - gap - line_len), color, 2)
        # Bottom
        cv2.line(frame, (cx, cy + gap), (cx, cy + gap + line_len), color, 2)
        # Left
        cv2.line(frame, (cx - gap, cy), (cx - gap - line_len, cy), color, 2)
        # Right
        cv2.line(frame, (cx + gap, cy), (cx + gap + line_len, cy), color, 2)
        
        # Corner brackets
        bracket_size = 15
        corners = [
            (cx - gap - 20, cy - gap - 20),
            (cx + gap + 20, cy - gap - 20),
            (cx - gap - 20, cy + gap + 20),
            (cx + gap + 20, cy + gap + 20)
        ]
        
        for x, y in corners:
            cv2.line(frame, (x, y), (x + bracket_size, y), color, 2)
            cv2.line(frame, (x, y), (x, y + bracket_size), color, 2)
    
    def draw_hud_frame(self, frame):
        """Draw corner brackets like professional drone HUD"""
        h, w = frame.shape[:2]
        color = self.hud_green
        
        # Corner size
        size = 60
        thickness = 3
        
        # Top-left
        cv2.line(frame, (20, 20), (20 + size, 20), color, thickness)
        cv2.line(frame, (20, 20), (20, 20 + size), color, thickness)
        
        # Top-right
        cv2.line(frame, (w - 20, 20), (w - 20 - size, 20), color, thickness)
        cv2.line(frame, (w - 20, 20), (w - 20, 20 + size), color, thickness)
        
        # Bottom-left
        cv2.line(frame, (20, h - 20), (20 + size, h - 20), color, thickness)
        cv2.line(frame, (20, h - 20), (20, h - 20 - size), color, thickness)
        
        # Bottom-right
        cv2.line(frame, (w - 20, h - 20), (w - 20 - size, h - 20), color, thickness)
        cv2.line(frame, (w - 20, h - 20), (w - 20, h - 20 - size), color, thickness)
    
    def draw_top_hud(self, frame, fps):
        """Top HUD bar with mode status"""
        h, w = frame.shape[:2]
        
        # Semi-transparent bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        y = 35
        
        # Left: VAJRAA logo
        cv2.putText(frame, "VAJRAA", (20, y),
                   cv2.FONT_HERSHEY_DUPLEX, 0.9, self.hud_yellow, 2)
        
        # Center: MODE indicator (prominent)
        mode_color = self.hud_green if self.auto_mode else self.hud_yellow
        mode_bg_color = (0, 100, 0) if self.auto_mode else (100, 100, 0)
        
        # Mode background box
        mode_w = 180
        mode_x = (w - mode_w) // 2
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (mode_x - 10, 10), (mode_x + mode_w, 50), mode_bg_color, -1)
        cv2.addWeighted(overlay2, 0.5, frame, 0.5, 0, frame)
        
        # Mode text
        cv2.putText(frame, f"MODE: {self.mode_text}", (mode_x, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)
        
        # Right: Time and THERMAL indicator
        current_time = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, current_time, (w - 220, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.hud_gray, 2)
        
        # Thermal indicator
        if self.thermal_mode:
            cv2.putText(frame, "[THERMAL]", (w - 220, y - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_cyan, 2)
    
    def draw_left_panel(self, frame):
        """Left side - FLIGHT TELEMETRY with descriptions"""
        h, w = frame.shape[:2]
        
        x = 30
        y_start = 80
        spacing = 38
        
        # Panel title
        cv2.putText(frame, "FLIGHT DATA", (x, y_start - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_yellow, 2)
        
        data = [
            ("Mode", self.mode_text, self.hud_green if self.auto_mode else self.hud_yellow),
            ("Altitude", f"{self.altitude:.1f}m", self.hud_green),
            ("Speed", f"{self.speed:.1f}m/s", self.hud_green),
            ("Heading", f"{self.heading:.0f}°", self.hud_yellow),
            ("Battery", f"{self.battery:.0f}%", self.hud_green if self.battery > 30 else self.hud_red),
            ("Satellites", f"{self.satellites}", self.hud_green),
        ]
        
        for i, (label, value, color) in enumerate(data):
            y = y_start + 20 + i * spacing
            
            # Full descriptive label
            cv2.putText(frame, label + ":", (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_gray, 1)
            
            # Value (slightly to right)
            cv2.putText(frame, value, (x + 105, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def draw_right_panel(self, frame, detections, fps):
        """Right side - DETECTION STATISTICS with descriptions"""
        h, w = frame.shape[:2]
        
        x = w - 220
        y_start = 80
        spacing = 38
        
        # Panel title
        cv2.putText(frame, "DETECTIONS", (x, y_start - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_yellow, 2)
        
        person_count = sum(1 for d in detections if d['class'] == 'person')
        vehicle_count = sum(1 for d in detections if d['class'] in ['car', 'truck', 'bus'])
        plant_count = sum(1 for d in detections if d['class'] == 'potted plant')
        
        data = [
            ("Frame Rate", f"{fps:.0f}", self.hud_green),
            ("Total Objects", f"{len(detections)}", self.hud_yellow),
            ("People", f"{person_count}", self.hud_yellow if person_count > 0 else self.hud_gray),
            ("Plants", f"{plant_count}", (0, 200, 0) if plant_count > 0 else self.hud_gray),
            ("Vehicles", f"{vehicle_count}", self.hud_red if vehicle_count > 0 else self.hud_gray),
        ]
        
        for i, (label, value, color) in enumerate(data):
            y = y_start + 20 + i * spacing
            
            # Full descriptive label
            cv2.putText(frame, label + ":", (x, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.hud_gray, 1)
            
            # Value (aligned to right)
            cv2.putText(frame, value, (x + 135, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def draw_bottom_hud(self, frame):
        """Bottom HUD with waypoint info"""
        h, w = frame.shape[:2]
        
        # Semi-transparent bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        y = h - 20
        
        # Waypoint info
        current_wp = self.navigator.get_current_waypoint()
        if current_wp:
            wp_idx = self.navigator.current_waypoint_index + 1
            total = len(self.navigator.waypoints)
            
            wp_text = f"WP {wp_idx}/{total} | {current_wp.latitude:.4f}, {current_wp.longitude:.4f} @ {current_wp.altitude:.0f}m"
            cv2.putText(frame, wp_text, (30, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.hud_green, 1)
        
        # Controls hint
        hint = "[Q]Quit [M]Mode [T]Thermal [N]Next WP [A]Arm [F]Fullscreen"
        cv2.putText(frame, hint, (w - 550, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.hud_gray, 1)
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes - larger labels"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class']
            conf = det['confidence']
            
            # Different colors for different object types
            color = self.hud_green  # Default color
            
            if class_name == 'person':
                color = self.hud_yellow  # Yellow for persons
            elif class_name == 'potted plant':
                color = (0, 200, 0)  # Bright green for plants
            elif class_name in ['car', 'truck', 'bus']:
                color = self.hud_red  # Red for vehicles
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Label with class name and confidence
            label = f"{class_name.upper()} {conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Draw label background
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
            # Draw label text
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    def draw_horizon_line(self, frame):
        """Artificial horizon for orientation"""
        h, w = frame.shape[:2]
        cy = h // 2
        
        # Horizon line
        cv2.line(frame, (w//3, cy), (2*w//3, cy), self.hud_gray, 1)
        
        # Pitch markers
        for i in [-2, -1, 1, 2]:
            y = cy + i * 30
            cv2.line(frame, (w//2 - 30, y), (w//2 + 30, y), self.hud_gray, 1)
    
    def run(self):
        """Run professional drone camera with thermal mode"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # Set higher resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("✅ Drone camera active!\n")
        
        frame_count = 0
        start_time = time.time()
        fullscreen = False
        
        cv2.namedWindow('VAJRAA Thermal Camera', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('VAJRAA Thermal Camera', 1280, 720)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Resize to consistent size
                frame = cv2.resize(frame, (1280, 720))
                
                # Store original for detection (before thermal effect)
                original_frame = frame.copy()
                
                frame_count += 1
                
                # Get flight controller telemetry (simulation mode)
                telemetry = self.flight_controller.get_telemetry()
                if telemetry:
                    # Update real-time data from flight controller
                    # Altitude is negative Z in NED frame (Down is positive)
                    if telemetry.position:
                        self.altitude = abs(telemetry.position[2])  # Convert NED to altitude
                    
                    # Speed calculation from velocity
                    if telemetry.velocity:
                        vx, vy, vz = telemetry.velocity
                        self.speed = (vx**2 + vy**2 + vz**2)**0.5
                    
                    # Update heading from attitude
                    if telemetry.attitude:
                        _, _, yaw = telemetry.attitude
                        self.heading = yaw
                    
                    # Update battery and satellites
                    self.battery = telemetry.battery
                    self.satellites = telemetry.satellites
                
                # Detect on original frame (before thermal effect)
                results = self.model.predict(original_frame, conf=self.conf_threshold, verbose=False)
                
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
                
                # Apply thermal effect if enabled
                if self.thermal_mode:
                    frame = self.apply_thermal_effect(frame, detections)
                
                # FPS
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                self.fps_history.append(fps)
                avg_fps = np.mean(self.fps_history)
                
                # Draw all HUD elements
                self.draw_detections(frame, detections)
                self.draw_hud_frame(frame)
                self.draw_crosshair(frame)
                self.draw_top_hud(frame, avg_fps)
                self.draw_left_panel(frame)
                self.draw_right_panel(frame, detections, avg_fps)
                self.draw_bottom_hud(frame)
                
                # Show
                cv2.imshow('VAJRAA Thermal Camera', frame)
                
                # Keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('t') or key == ord('T'):
                    # Toggle thermal mode
                    self.thermal_mode = not self.thermal_mode
                    status = "ON" if self.thermal_mode else "OFF"
                    print(f"🌡️  Thermal mode: {status}")
                elif key == ord('n') or key == ord('N'):
                    self.navigator.advance_waypoint()
                    print(f"✓ Waypoint {self.navigator.current_waypoint_index + 1}")
                elif key == ord('m') or key == ord('M'):
                    # Toggle AUTO/MANUAL mode
                    self.auto_mode = not self.auto_mode
                    self.mode_text = "AUTO" if self.auto_mode else "MANUAL"
                    
                    if self.auto_mode:
                        # Set to GUIDED mode for autonomous navigation
                        self.flight_controller.set_mode("GUIDED")
                        print("🤖 AUTO mode activated - Autonomous navigation enabled")
                    else:
                        # Set to manual/stabilize mode
                        self.flight_controller.set_mode("STABILIZE")
                        print("👤 MANUAL mode activated - Pilot control")
                elif key == ord('a') or key == ord('A'):
                    # Arm/Disarm toggle
                    if self.flight_controller.sim_armed:
                        self.flight_controller.disarm()
                        print("✓ Disarmed")
                    else:
                        self.flight_controller.arm()
                        print("✓ Armed")
                elif key == ord('f') or key == ord('F'):
                    fullscreen = not fullscreen
                    if fullscreen:
                        cv2.setWindowProperty('VAJRAA Thermal Camera', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    else:
                        cv2.setWindowProperty('VAJRAA Thermal Camera', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.flight_controller.close()
            print("\n✅ Camera session complete")

if __name__ == "__main__":
    camera = VajraaThermalCamera()
    camera.run()
