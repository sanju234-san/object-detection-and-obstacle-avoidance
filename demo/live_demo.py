"""
Live Webcam Demo - Obstacle Detection and Avoidance Visualization
Shows real-time object detection with simulated drone avoidance behavior
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from pathlib import Path
import random

class ObstacleAvoidanceDemo:
    """Live demo showing obstacle detection and avoidance"""
    
    def __init__(self, model_path='models/yolov8n_classifier.pt'):
        print("=" * 70)
        print("Autonomous Drone - Obstacle Detection & Avoidance Demo")
        print("=" * 70)
        
        # Load model
        print(f"\nLoading model: {model_path}")
        self.model = YOLO(model_path)
        
        # Detection parameters
        self.detection_threshold = 0.6  # Minimum confidence
        
        # Simulated drone position (center of screen)
        self.drone_position = None
        
        # Avoidance parameters
        self.avoidance_active = False
        self.avoidance_direction = None
        self.obstacle_detected = None
        
        # Performance tracking
        self.fps_history = []
        
        print("✅ Model loaded successfully!")
        print("\nControls:")
        print("  - Press 'Q' to quit")
        print("  - Press 'S' to save screenshot")
        print("  - Press 'A' to toggle avoidance visualization")
        print("=" * 70)
    
    def draw_drone_indicator(self, frame):
        """Draw drone position indicator"""
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        self.drone_position = (center_x, center_y)
        
        # Draw crosshair for drone
        color = (0, 255, 255)  # Yellow
        thickness = 2
        size = 30
        
        # Horizontal line
        cv2.line(frame, (center_x - size, center_y), 
                (center_x + size, center_y), color, thickness)
        # Vertical line
        cv2.line(frame, (center_x, center_y - size), 
                (center_x, center_y + size), color, thickness)
        # Circle
        cv2.circle(frame, (center_x, center_y), 15, color, 2)
        
        # Label
        cv2.putText(frame, "DRONE", (center_x - 30, center_y - 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def draw_detection_info(self, frame, class_name, confidence, fps):
        """Draw detection information overlay"""
        h, w = frame.shape[:2]
        
        # Semi-transparent panel at top
        panel_height = 150
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Title
        cv2.putText(frame, "AUTONOMOUS DRONE - OBSTACLE DETECTION", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Detection info
        y_offset = 60
        
        # Detected obstacle
        if class_name:
            status_color = (0, 0, 255) if confidence > 0.8 else (0, 165, 255)
            cv2.putText(frame, f"DETECTED: {class_name.upper()}", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
            # Confidence bar
            cv2.putText(frame, f"Confidence: {confidence:.1f}%", (10, y_offset + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw confidence bar
            bar_width = int(300 * (confidence / 100))
            cv2.rectangle(frame, (10, y_offset + 40), (310, y_offset + 55), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, y_offset + 40), (10 + bar_width, y_offset + 55), 
                         status_color, -1)
        else:
            cv2.putText(frame, "No Obstacle Detected", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Status indicator
        status = "AVOIDING" if self.avoidance_active else "NAVIGATING"
        status_color = (0, 165, 255) if self.avoidance_active else (0, 255, 0)
        cv2.putText(frame, f"Status: {status}", (w - 300, y_offset + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
    
    def draw_avoidance_indicator(self, frame, obstacle_class):
        """Draw avoidance direction indicator"""
        if not obstacle_class:
            self.avoidance_active = False
            return
        
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Determine avoidance direction based on obstacle type
        avoidance_map = {
            'tree': 'UP',
            'forest': 'UP',
            'mountains': 'UP',
            'door': 'LEFT',
            'fence': 'UP',
            'obstacle': 'RIGHT',
            'vehicle': 'UP',
            'stairs': 'AROUND',
            'pothole': 'UP',
            'table': 'UP',
            'chair': 'AROUND',
            'plant': 'AROUND',
            'garbage_bin': 'AROUND'
        }
        
        direction = avoidance_map.get(obstacle_class.lower(), 'UP')
        self.avoidance_active = True
        self.avoidance_direction = direction
        
        # Draw avoidance arrow
        arrow_length = 80
        arrow_color = (0, 165, 255)  # Orange
        arrow_thickness = 3
        
        if direction == 'UP':
            end_point = (center_x, center_y - arrow_length)
            cv2.arrowedLine(frame, (center_x, center_y), end_point, 
                           arrow_color, arrow_thickness, tipLength=0.3)
            label = "CLIMB"
            label_pos = (center_x - 30, center_y - arrow_length - 10)
        
        elif direction == 'LEFT':
            end_point = (center_x - arrow_length, center_y)
            cv2.arrowedLine(frame, (center_x, center_y), end_point, 
                           arrow_color, arrow_thickness, tipLength=0.3)
            label = "TURN LEFT"
            label_pos = (center_x - arrow_length - 80, center_y - 10)
        
        elif direction == 'RIGHT':
            end_point = (center_x + arrow_length, center_y)
            cv2.arrowedLine(frame, (center_x, center_y), end_point, 
                           arrow_color, arrow_thickness, tipLength=0.3)
            label = "TURN RIGHT"
            label_pos = (center_x + arrow_length + 10, center_y - 10)
        
        elif direction == 'AROUND':
            # Draw curved path
            end_point = (center_x + arrow_length, center_y)
            cv2.arrowedLine(frame, (center_x, center_y), end_point, 
                           arrow_color, arrow_thickness, tipLength=0.3)
            label = "GO AROUND"
            label_pos = (center_x + 20, center_y + 50)
        
        # Draw avoidance label
        cv2.putText(frame, label, label_pos,
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, arrow_color, 2)
        
        # Draw warning zone
        cv2.circle(frame, (center_x, center_y), 100, (0, 0, 255), 2)
        cv2.putText(frame, "DANGER ZONE", (center_x - 60, center_y + 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    def run(self):
        """Run the live demo"""
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("\n❌ Error: Could not open webcam")
            print("Please check if your webcam is connected and not in use by another application")
            return
        
        print("\n✅ Webcam opened successfully")
        print("Starting detection...\n")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                frame_count += 1
                
                # Predict
                results = self.model.predict(frame, verbose=False)
                
                detected_class = None
                confidence = 0
                
                if results and len(results) > 0:
                    result = results[0]
                    
                    if hasattr(result, 'probs'):
                        top1_idx = result.probs.top1
                        detected_class = result.names[top1_idx]
                        confidence = result.probs.top1conf.item() * 100
                        
                        # Only consider high confidence detections
                        if confidence < self.detection_threshold * 100:
                            detected_class = None
                
                # Calculate FPS
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0
                self.fps_history.append(fps)
                if len(self.fps_history) > 30:
                    self.fps_history.pop(0)
                avg_fps = np.mean(self.fps_history)
                
                # Draw all overlays
                self.draw_drone_indicator(frame)
                
                if detected_class and confidence > self.detection_threshold * 100:
                    self.draw_avoidance_indicator(frame, detected_class)
                
                self.draw_detection_info(frame, detected_class, confidence, avg_fps)
                
                # Show top 3 predictions in sidebar
                if results and len(results) > 0 and hasattr(results[0], 'probs'):
                    h, w = frame.shape[:2]
                    y_start = 170
                    
                    cv2.putText(frame, "Top Predictions:", (10, y_start),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    top3_indices = results[0].probs.top5[:3]
                    top3_conf = results[0].probs.top5conf[:3]
                    
                    for i, (idx, conf) in enumerate(zip(top3_indices, top3_conf)):
                        class_name = results[0].names[idx]
                        conf_pct = conf.item() * 100
                        
                        y_pos = y_start + 25 + (i * 25)
                        text = f"{i+1}. {class_name}: {conf_pct:.1f}%"
                        cv2.putText(frame, text, (10, y_pos),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Drone Obstacle Detection & Avoidance Demo', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q'):
                    print("\nExiting demo...")
                    break
                
                elif key == ord('s') or key == ord('S'):
                    # Save screenshot
                    screenshot_path = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(screenshot_path, frame)
                    print(f"Screenshot saved: {screenshot_path}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            print("\n" + "=" * 70)
            print("Demo Session Summary")
            print("=" * 70)
            print(f"Frames Processed: {frame_count}")
            print(f"Average FPS: {np.mean(self.fps_history) if self.fps_history else 0:.2f}")
            print(f"Duration: {elapsed:.1f} seconds")
            print("=" * 70)

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Live Obstacle Detection Demo')
    parser.add_argument('--model', type=str, 
                       default='models/yolov8n_classifier.pt',
                       help='Path to trained model')
    
    args = parser.parse_args()
    
    model_path = Path(args.model)
    
    if not model_path.exists():
        print(f"\n❌ Error: Model not found at {model_path}")
        print("Please ensure the model is trained first")
        return
    
    # Run demo
    demo = ObstacleAvoidanceDemo(str(model_path))
    demo.run()

if __name__ == "__main__":
    main()
