"""
GPS Navigation and Waypoint Management
Handles GPS waypoint navigation and coordinate transformations
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import NAVIGATION

@dataclass
class GPSWaypoint:
    """GPS waypoint"""
    latitude: float
    longitude: float
    altitude: float
    tolerance: float = 2.0  # meters

class GPSNavigator:
    """
    GPS navigation and waypoint management
    """
    
    def __init__(self):
        self.waypoint_radius = NAVIGATION['waypoint_radius']
        self.altitude_tolerance = NAVIGATION['altitude_tolerance']
        self.default_altitude = NAVIGATION['default_altitude']
        
        # Home position
        self.home_position = None  # (lat, lon, alt)
        self.home_local = (0, 0, 0)  # Local reference frame
        
        # Mission
        self.waypoints = []
        self.current_waypoint_index = 0
        
        print("GPS Navigator initialized")
    
    def set_home_position(self, latitude: float, longitude: float, altitude: float):
        """Set home position as reference"""
        self.home_position = (latitude, longitude, altitude)
        print(f"Home position set: {latitude:.6f}, {longitude:.6f}, {altitude:.1f}m")
    
    def gps_to_local(self, latitude: float, longitude: float, altitude: float) -> Tuple[float, float, float]:
        """
        Convert GPS coordinates to local NED frame (North-East-Down)
        
        Args:
            latitude: Latitude in degrees
            longitude: Longitude in degrees
            altitude: Altitude in meters
            
        Returns:
            position: Local position (x_north, y_east, z_down) in meters
        """
        if self.home_position is None:
            raise ValueError("Home position not set")
        
        home_lat, home_lon, home_alt = self.home_position
        
        # Earth radius (meters)
        R = 6371000.0
        
        # Convert to radians
        lat1 = np.radians(home_lat)
        lon1 = np.radians(home_lon)
        lat2 = np.radians(latitude)
        lon2 = np.radians(longitude)
        
        # Calculate North and East distances
        d_lat = lat2 - lat1
        d_lon = lon2 - lon1
        
        # North distance (meters)
        x = d_lat * R
        
        # East distance (meters)
        y = d_lon * R * np.cos(lat1)
        
        # Down distance (negative of altitude difference for NED)
        z = -(altitude - home_alt)
        
        return (x, y, z)
    
    def local_to_gps(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """
        Convert local NED coordinates to GPS
        
        Args:
            x: North distance (meters)
            y: East distance (meters)
            z: Down distance (meters)
            
        Returns:
            gps: (latitude, longitude, altitude)
        """
        if self.home_position is None:
            raise ValueError("Home position not set")
        
        home_lat, home_lon, home_alt = self.home_position
        
        # Earth radius
        R = 6371000.0
        
        # Convert North distance to latitude change
        d_lat = x / R
        lat = np.degrees(np.radians(home_lat) + d_lat)
        
        # Convert East distance to longitude change
        d_lon = y / (R * np.cos(np.radians(home_lat)))
        lon = np.degrees(np.radians(home_lon) + d_lon)
        
        # Altitude (NED down is negative altitude)
        alt = home_alt - z
        
        return (lat, lon, alt)
    
    def add_waypoint(self, latitude: float, longitude: float, altitude: float = None):
        """Add waypoint to mission"""
        if altitude is None:
            altitude = self.default_altitude
        
        waypoint = GPSWaypoint(latitude, longitude, altitude, self.waypoint_radius)
        self.waypoints.append(waypoint)
        print(f"Waypoint added: {latitude:.6f}, {longitude:.6f}, {altitude:.1f}m")
    
    def get_current_waypoint(self) -> Optional[GPSWaypoint]:
        """Get current waypoint"""
        if 0 <= self.current_waypoint_index < len(self.waypoints):
            return self.waypoints[self.current_waypoint_index]
        return None
    
    def is_waypoint_reached(self, position: Tuple[float, float, float]) -> bool:
        """
        Check if current waypoint is reached
        
        Args:
            position: Current position in local frame (x, y, z)
            
        Returns:
            reached: True if waypoint reached
        """
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return False
        
        # Convert waypoint to local frame
        wp_local = self.gps_to_local(waypoint.latitude, waypoint.longitude, waypoint.altitude)
        
        # Calculate horizontal and vertical distance
        dx = position[0] - wp_local[0]
        dy = position[1] - wp_local[1]
        dz = abs(position[2] - wp_local[2])
        
        horizontal_dist = np.sqrt(dx**2 + dy**2)
        
        # Check if within tolerance
        if horizontal_dist < self.waypoint_radius and dz < self.altitude_tolerance:
            return True
        
        return False
    
    def advance_waypoint(self) -> bool:
        """
        Move to next waypoint
        
        Returns:
            has_more: True if more waypoints remain
        """
        self.current_waypoint_index += 1
        
        if self.current_waypoint_index < len(self.waypoints):
            print(f"Advanced to waypoint {self.current_waypoint_index + 1}/{len(self.waypoints)}")
            return True
        else:
            print("Mission complete - all waypoints reached")
            return False
    
    def get_distance_to_waypoint(self, position: Tuple[float, float, float]) -> float:
        """
        Get distance to current waypoint
        
        Args:
            position: Current position in local frame
            
        Returns:
            distance: Distance in meters
        """
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return 0.0
        
        wp_local = self.gps_to_local(waypoint.latitude, waypoint.longitude, waypoint.altitude)
        
        dx = position[0] - wp_local[0]
        dy = position[ 1] - wp_local[1]
        dz = position[2] - wp_local[2]
        
        return np.sqrt(dx**2 + dy**2 + dz**2)
    
    def get_bearing_to_waypoint(self, position: Tuple[float, float, float]) -> float:
        """
        Get bearing to current waypoint
        
        Args:
            position: Current position in local frame
            
        Returns:
            bearing: Bearing in degrees (0-360, 0=North)
        """
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return 0.0
        
        wp_local = self.gps_to_local(waypoint.latitude, waypoint.longitude, waypoint.altitude)
        
        dx = wp_local[0] - position[0]
        dy = wp_local[1] - position[1]
        
        bearing = np.degrees(np.arctan2(dy, dx))
        
        # Convert to 0-360 range
        bearing = (bearing + 360) % 360
        
        return bearing
    
    def clear_mission(self):
        """Clear all waypoints"""
        self.waypoints.clear()
        self.current_waypoint_index = 0
        print("Mission cleared")

# Test function
def test_gps_navigator():
    """Test GPS navigator"""
    navigator = GPSNavigator()
    
    # Set home position (example: San Francisco)
    home_lat = 37.7749
    home_lon = -122.4194
    home_alt = 10.0
    
    navigator.set_home_position(home_lat, home_lon, home_alt)
    
    # Test coordinate conversion
    print("\nTest 1: Coordinate Conversion")
    test_lat = 37.7849  # 100m north
    test_lon = -122.4094  # ~100m east
    test_alt = 20.0
    
    local = navigator.gps_to_local(test_lat, test_lon, test_alt)
    print(f"GPS: ({test_lat, test_lon}, {test_alt})")
    print(f"Local: ({local[0]:.1f}, {local[1]:.1f}, {local[2]:.1f})")
    
    # Convert back
    gps_back = navigator.local_to_gps(*local)
    print(f"Back to GPS: ({gps_back[0]:.6f}, {gps_back[1]:.6f}, {gps_back[2]:.1f})")
    
    # Test waypoint management
    print("\nTest 2: Waypoint Management")
    navigator.add_waypoint(37.7849, -122.4094, 20.0)
    navigator.add_waypoint(37.7949, -122.3994, 25.0)
    
    current_wp = navigator.get_current_waypoint()
    print(f"Current waypoint: {current_wp}")
    
    # Test waypoint reached check
    current_pos = local
    reached = navigator.is_waypoint_reached(current_pos)
    print(f"Waypoint reached: {reached}")
    
    # Test distance and bearing
    distance = navigator.get_distance_to_waypoint(current_pos)
    bearing = navigator.get_bearing_to_waypoint(current_pos)
    print(f"Distance to waypoint: {distance:.1f}m")
    print(f"Bearing to waypoint: {bearing:.1f}°")

if __name__ == "__main__":
    test_gps_navigator()
