"""
Configuration file for Autonomous Drone System
All system-wide parameters and constants
"""

from pathlib import Path

# ===== PROJECT PATHS =====
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
LOGS_DIR = PROJECT_ROOT / 'logs'
CONFIG_DIR = PROJECT_ROOT / 'config'

# ===== DETECTION SETTINGS =====
DETECTION = {
    # Model configuration
    'model_path': str(MODELS_DIR / 'yolov8n_drone_obstacles.pt'),
    'model_format': 'pt',  # 'pt', 'onnx', or 'engine' (TensorRT)
    'confidence_threshold': 0.5,  # Minimum confidence for detection
    'iou_threshold': 0.45,  # NMS IOU threshold
    'max_detections': 100,  # Maximum detections per frame
    
    # Performance
    'target_fps': 10,  # Target detection FPS
    'input_size': (640, 640),  # Model input size (width, height)
    'device': 'cuda',  # 'cuda' or 'cpu'
    'half_precision': True,  # Use FP16 for faster inference on GPU
    
    # Classes
    'classes': [
        'chair', 'door', 'fence', 'garbage_bin', 'obstacle',
        'plant', 'pothole', 'stairs', 'table', 'vehicle'
    ],
    'num_classes': 10,
}

# ===== DEPTH ESTIMATION SETTINGS =====
DEPTH = {
    'camera_type': 'stereo',  # 'stereo', 'rgbd', or 'mono'
    'baseline': 0.12,  # Stereo baseline in meters (for stereo cameras)
    'focal_length': 500,  # Camera focal length in pixels
    'max_depth': 50.0,  # Maximum depth to consider (meters)
    'min_depth': 0.5,  # Minimum depth to consider (meters)
    'depth_smoothing': 0.3,  # Exponential smoothing factor for depth
}

# ===== PATH PLANNING SETTINGS =====
PLANNING = {
    # Safety distances
    'safety_distance': 3.0,  # Minimum safe distance from obstacles (meters)
    'critical_distance': 1.5,  # Critical distance triggering emergency stop (meters)
    'collision_buffer': 0.5,  # Additional buffer for collision prediction (meters)
    
    # Path planning
    'planning_horizon': 10.0,  # Look-ahead distance for planning (meters)
    'grid_resolution': 0.5,  # Grid cell size for A* (meters)
    'replanning_threshold': 0.7,  # Replan if >70% of path is blocked
    'path_smoothing_weight': 0.3,  # Bezier curve smoothing weight
    
    # APF (Artificial Potential Field) parameters
    'apf_attractive_gain': 1.0,  # Attractive force gain to goal
    'apf_repulsive_gain': 2.0,  # Repulsive force gain from obstacles
    'apf_influence_distance': 5.0,  # Distance at which obstacles influence drone
    
    # Speed limits
    'max_velocity': 5.0,  # Maximum velocity (m/s)
    'max_acceleration': 2.0,  # Maximum acceleration (m/s^2)
    'cruise_speed': 3.0,  # Normal cruise speed (m/s)
    'approach_speed': 1.0,  # Speed when approaching waypoint (m/s)
}

# ===== NAVIGATION SETTINGS =====
NAVIGATION = {
    # Waypoint tolerance
    'waypoint_radius': 2.0,  # Horizontal distance to consider waypoint reached (meters)
    'altitude_tolerance': 1.0,  # Vertical distance tolerance (meters)
    
    # GPS settings
    'gps_update_rate': 5,  # GPS update frequency (Hz)
    'min_satellites': 6,  # Minimum satellites for GPS lock
    
    # Altitude control
    'default_altitude': 10.0,  # Default flight altitude (meters)
    'min_altitude': 3.0,  # Minimum safe altitude (meters)
    'max_altitude': 120.0,  # Maximum altitude (meters) - FAA limit
    'ground_clearance': 2.0,  # Minimum clearance above ground (meters)
    
    # Mission settings
    'max_mission_distance': 1000.0,  # Maximum single waypoint distance (meters)
    'return_to_home_battery': 25.0,  # Battery % to trigger RTH
}

# ===== FLIGHT CONTROL SETTINGS =====
CONTROL = {
    # MAVLink connection
    'mavlink_connection': '/dev/ttyACM0',  # Serial port for Pixhawk
    'mavlink_baud': 57600,  # Baud rate
    'connection_timeout': 10.0,  # Connection timeout (seconds)
    
    # Control loop
    'control_rate': 10,  # Control loop frequency (Hz)
    'command_timeout': 1.0,  # Command timeout (seconds)
    
    # PID tuning (if needed for custom controllers)
    'pid_position': {'kp': 1.0, 'ki': 0.1, 'kd': 0.5},
    'pid_velocity': {'kp': 0.5, 'ki': 0.05, 'kd': 0.2},
    
    # Limits
    'max_roll': 30.0,  # Maximum roll angle (degrees)
    'max_pitch': 30.0,  # Maximum pitch angle (degrees)
    'max_yaw_rate': 45.0,  # Maximum yaw rate (degrees/second)
}

# ===== SAFETY SETTINGS =====
SAFETY = {
    # Battery
    'battery_rtl_threshold': 25.0,  # Return to launch battery %
    'battery_land_threshold': 15.0,  # Emergency land battery %
    'battery_critical_threshold': 10.0,  # Critical battery %
    
    # Geofencing
    'geofence_enabled': True,
    'geofence_radius': 500.0,  # Maximum distance from home (meters)
    'geofence_max_altitude': 120.0,  # Maximum altitude (meters)
    
    # Communication
    'heartbeat_timeout': 5.0,  # Heartbeat timeout (seconds)
    'telemetry_timeout': 3.0,  # Telemetry timeout (seconds)
    
    # Emergency behaviors
    'emergency_stop_enabled': True,
    'auto_land_on_signal_loss': True,
    'failsafe_action': 'RTL',  # 'RTL' (return to launch), 'LAND', or 'HOLD'
    
    # Collision avoidance
    'collision_check_rate': 10,  # Collision check frequency (Hz)
    'time_to_collision_threshold': 2.0,  # Trigger avoidance if TTC < this (seconds)
}

# ===== BACKEND API SETTINGS =====
BACKEND = {
    # Server configuration
    'host': '0.0.0.0',  # Listen on all interfaces
    'port': 8000,  # API port
    'debug': False,  # Debug mode
    
    # WebSocket
    'ws_heartbeat_interval': 1.0,  # WebSocket heartbeat interval (seconds)
    'ws_message_queue_size': 100,  # Maximum queued messages
    
    # Telemetry
    'telemetry_rate': 5,  # Telemetry broadcast rate (Hz)
    'video_enabled': False,  # Enable video streaming
    'video_quality': 80,  # JPEG quality for video stream (0-100)
    'video_fps': 10,  # Video stream FPS
    
    # Security
    'api_key_enabled': False,  # Enable API key authentication
    'api_key': 'your-secret-api-key-here',  # API key
    'cors_origins': ['*'],  # CORS allowed origins
    
    # Connection
    'max_connections': 10,  # Maximum concurrent connections
    'connection_timeout': 30.0,  # Connection timeout (seconds)
}

# ===== SYSTEM SETTINGS =====
SYSTEM = {
    # Logging
    'log_level': 'INFO',  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'log_to_file': True,
    'log_file': str(LOGS_DIR / 'drone_system.log'),
    'log_rotation': '1 day',  # Rotate logs daily
    'log_retention': '7 days',  # Keep logs for 7 days
    
    # Performance monitoring
    'monitor_performance': True,
    'performance_log_interval': 10.0,  # Log performance every N seconds
    
    # State machine
    'states': [
        'IDLE',
        'INITIALIZING',
        'ARMED',
        'TAKEOFF',
        'NAVIGATE',
        'AVOID_OBSTACLE',
        'HOVER',
        'RTL',
        'LANDING',
        'EMERGENCY'
    ],
    'initial_state': 'IDLE',
}

# ===== SIMULATION SETTINGS =====
SIMULATION = {
    'enabled': False,  # Enable simulation mode
    'simulator': 'gazebo',  # 'gazebo' or 'airsim'
    'use_fake_gps': True,  # Use simulated GPS
    'use_fake_camera': True,  # Use simulated camera
    'time_scale': 1.0,  # Simulation time scale (1.0 = real-time)
}

# ===== HELPER FUNCTIONS =====
def get_config(category: str) -> dict:
    """Get configuration for a specific category"""
    configs = {
        'detection': DETECTION,
        'depth': DEPTH,
        'planning': PLANNING,
        'navigation': NAVIGATION,
        'control': CONTROL,
        'safety': SAFETY,
        'backend': BACKEND,
        'system': SYSTEM,
        'simulation': SIMULATION,
    }
    return configs.get(category.lower(), {})

def update_config(category: str, key: str, value):
    """Update a configuration value"""
    config = get_config(category)
    if config and key in config:
        config[key] = value
        return True
    return False

def print_config():
    """Print all configuration settings"""
    print("=" * 80)
    print("AUTONOMOUS DRONE SYSTEM CONFIGURATION")
    print("=" * 80)
    
    sections = [
        ('DETECTION', DETECTION),
        ('DEPTH', DEPTH),
        ('PLANNING', PLANNING),
        ('NAVIGATION', NAVIGATION),
        ('CONTROL', CONTROL),
        ('SAFETY', SAFETY),
        ('BACKEND', BACKEND),
        ('SYSTEM', SYSTEM),
        ('SIMULATION', SIMULATION),
    ]
    
    for name, config in sections:
        print(f"\n{name}:")
        for key, value in config.items():
            print(f"  {key:30s}: {value}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    # Print configuration when run directly
    print_config()
