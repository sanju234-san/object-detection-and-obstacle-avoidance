"""
Main Autonomous Drone System
Integrates all components: Detection, Planning, Navigation, Control, and Backend API
"""

import time
import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import sys
import asyncio
import threading

sys.path.append(str(Path(__file__).parent.parent))

from config.config import *
from src.detection.yolov8_detector import YOLOv8Detector
from src.detection.depth_estimator import DepthEstimator
from src.planning.hybrid_planner import HybridPathPlanner
from src.planning.collision_predictor import CollisionPredictor
from src.navigation.gps_navigator import GPSNavigator
from src.navigation.flight_controller import FlightController

class AutonomousDroneSystem:
    """
    Main autonomous drone system
    State machine: IDLE -> ARMED -> TAKEOFF -> NAVIGATE -> LAND
    """
    
    def __init__(self, simulation=True):
        print("=" * 80)
        print("AUTONOMOUS DRONE OBSTACLE DETECTION AND AVOIDANCE SYSTEM")
        print("=" * 80)
        
        self.simulation = simulation
        self.state = "IDLE"
        
        # Initialize components
        print("\nInitializing components...")
        
        # Detection
        self.detector = YOLOv8Detector()
        self.depth_estimator = DepthEstimator()
        
        # Planning
        self.planner = HybridPathPlanner()
        self.collision_predictor = CollisionPredictor()
        
        # Navigation
        self.gps_navigator = GPSNavigator()
        self.flight_controller = FlightController(simulation=simulation)
        
        # Current state
        self.current_position = (0.0, 0.0, 0.0)  # Local NED frame
        self.current_velocity = (0.0, 0.0, 0.0)
        self.obstacles = []  # List of (x, y, z, radius)
        
        #Control loop
        self.running = False
        self.control_rate = CONTROL['control_rate']
        
        print("\nAll components initialized successfully!")
        print("=" * 80)
    
    def set_home_position(self, latitude: float, longitude: float, altitude: float):
        """Set home position"""
        self.gps_navigator.set_home_position(latitude, longitude, altitude)
    
    def add_waypoint(self, latitude: float, longitude: float, altitude: float = None):
        """Add GPS waypoint to mission"""
        self.gps_navigator.add_waypoint(latitude, longitude, altitude)
    
    def process_camera_frame(self, frame: np.ndarray, depth_frame: Optional[np.ndarray] = None) -> Tuple[List, np.ndarray]:
        """
        Process camera frame for obstacle detection
        
        Args:
            frame: RGB camera frame
            depth_frame: Depth frame (if available)
            
        Returns:
            obstacles: List of obstacles (x, y, z, radius)
            viz_frame: Visualized frame
        """
        # Detect objects
        detections, viz_frame = self.detector.detect(frame, visualize=True)
        
        # Estimate depth
        if depth_frame is not None:
            depth_map = self.depth_estimator.estimate_depth_rgbd(depth_frame)
        else:
            # Use stereo or mono estimation
            depth_map = self.depth_estimator.estimate_depth_mono(frame)
        
        # Add depth information to detections
        detections = self.depth_estimator.process_detections(detections, depth_map)
        
        # Convert detections to obstacles in local frame
        obstacles = []
        for det in detections:
            if det.distance_3d is not None:
                # Assume camera is forward-facing
                # Position in drone frame: forward = x, right = y, down = z
                x = det.distance_3d  # Forward distance
                y = 0  # Assume centered (can be improved with camera calibration)
                z = self.current_position[2]  # Same altitude as drone
                
                # Estimate obstacle radius from bounding box
                bbox_width = det.bbox[2] - det.bbox[0]
                bbox_height = det.bbox[3] - det.bbox[1]
                radius = max(bbox_width, bbox_height) / 2 * 0.01  # Rough estimate
                
                # Transform to global frame (simplified)
                global_x = self.current_position[0] + x
                global_y = self.current_position[1] + y
                global_z = z
                
                obstacles.append((global_x, global_y, global_z, radius))
        
        self.obstacles = obstacles
        return obstacles, viz_frame
    
    def control_loop(self):
        """Main control loop"""
        print("\nStarting control loop...")
        self.running = True
        
        dt = 1.0 / self.control_rate
        
        while self.running:
            loop_start = time.time()
            
            try:
                # Get current telemetry
                telemetry = self.flight_controller.get_telemetry()
                if telemetry:
                    # self.current_position = telemetry.position
                    self.current_velocity = telemetry.velocity
                
                # State machine
                if self.state == "NAVIGATE":
                    # Get current waypoint
                    waypoint = self.gps_navigator.get_current_waypoint()
                    
                    if waypoint:
                        # Convert waypoint to local frame
                        wp_local = self.gps_navigator.gps_to_local(
                            waypoint.latitude,
                            waypoint.longitude,
                            waypoint.altitude
                        )
                        
                        # Check if waypoint reached
                        if self.gps_navigator.is_waypoint_reached(self.current_position):
                            print(f"Waypoint {self.gps_navigator.current_waypoint_index + 1} reached")
                            
                            # Advance to next waypoint
                            if not self.gps_navigator.advance_waypoint():
                                # Mission complete
                                self.state = "HOVER"
                                print("Mission complete!")
                                break
                            
                            continue
                        
                        # Assess collision risk
                        risk = self.collision_predictor.assess_collision_risk(
                            self.current_position,
                            self.current_velocity,
                            self.obstacles
                        )
                        
                        # Emergency stop if critical risk
                        if self.collision_predictor.should_emergency_stop(risk):
                            print(f"EMERGENCY STOP! Risk: {risk.risk_score:.2f}, TTC: {risk.time_to_collision:.2f}s")
                            self.flight_controller.emergency_stop()
                            self.state = "EMERGENCY"
                            continue
                        
                        # Get velocity command with obstacle avoidance
                        use_apf = len(self.obstacles) > 0
                        velocity_cmd = self.planner.get_velocity_command(
                            self.current_position,
                            wp_local,
                            self.obstacles,
                            use_apf=use_apf
                        )
                        
                        # Send velocity command
                        vx, vy, vz = velocity_cmd
                        self.flight_controller.send_velocity_command(vx, vy, vz)
                        
                        # Update position (for simulation)
                        if self.simulation:
                            self.current_position = (
                                self.current_position[0] + vx * dt,
                                self.current_position[1] + vy * dt,
                                self.current_position[2] + vz * dt
                            )
                
                elif self.state == "HOVER":
                    # Hover in place
                    self.flight_controller.send_velocity_command(0, 0, 0)
                
                elif self.state == "EMERGENCY":
                    # Emergency hover
                    self.flight_controller.send_velocity_command(0, 0, 0)
                    print("System in EMERGENCY state. Manual intervention required.")
                    break
            
            except Exception as e:
                print(f"ERROR in control loop: {e}")
                import traceback
                traceback.print_exc()
                self.flight_controller.emergency_stop()
                break
            
            # Maintain loop rate
            elapsed = time.time() - loop_start
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        print("Control loop stopped")
    
    def start_mission(self):
        """Start autonomous mission"""
        if not self.gps_navigator.waypoints:
            print("ERROR: No waypoints uploaded")
            return False
        
        print("\nStarting mission...")
        print(f"Waypoints: {len(self.gps_navigator.waypoints)}")
        
        # Arm and takeoff
        print("Arming...")
        self.flight_controller.arm()
        time.sleep(1)
        
        # Start navigation
        self.state = "NAVIGATE"
        
        # Start control loop in separate thread
        control_thread = threading.Thread(target=self.control_loop)
        control_thread.start()
        
        return True
    
    def stop_mission(self):
        """Stop mission and hover"""
        print("\nStopping mission...")
        self.running = False
        self.state = "HOVER"
        self.flight_controller.send_velocity_command(0, 0, 0)
    
    def emergency_stop(self):
        """Emergency stop"""
        print("\n!!! EMERGENCY STOP !!!")
        self.running = False
        self.state = "EMERGENCY"
        self.flight_controller.emergency_stop()
    
    def shutdown(self):
        """Shutdown system"""
        print("\nShutting down system...")
        self.running = False
        self.flight_controller.close()
        print("System shutdown complete")

# Test function
def test_autonomous_system():
    """Test autonomous system in simulation"""
    print("\nTesting Autonomous Drone System (Simulation)")
    
    # Create system
    drone = AutonomousDroneSystem(simulation=True)
    
    # Set home position
    drone.set_home_position(37.7749, -122.4194, 10.0)
    
    # Add waypoints
    drone.add_waypoint(37.7849, -122.4094, 20.0)  # ~1.1km north-east
    drone.add_waypoint(37.7949, -122.3994, 25.0)  # Another ~1.1km north-east
    
    # Simulate camera frames with obstacles
    print("\nSimulating detection...")
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    obstacles, viz = drone.process_camera_frame(frame)
    print(f"Detected {len(obstacles)} obstacles")
    
    # Start mission
    print("\nStarting mission...")
    drone.start_mission()
    
    # Run for 10 seconds
    time.sleep(10)
    
    # Stop mission
    drone.stop_mission()
    time.sleep(1)
    
    # Shutdown
    drone.shutdown()
    
    print("\nTest complete!")

if __name__ == "__main__":
    test_autonomous_system()
