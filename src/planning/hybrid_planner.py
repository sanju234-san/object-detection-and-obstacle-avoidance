"""
Hybrid Path Planning Algorithm: A* + Artificial Potential Field
Combines global optimal planning with local reactive obstacle avoidance
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import heapq
from scipy.interpolate import CubicSpline
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import PLANNING

@dataclass
class Node:
    """A* node"""
    x: float
    y: float
    z: float
    g: float = float('inf')  # Cost from start
    h: float = 0.0  # Heuristic to goal
    parent: Optional['Node'] = None
    
    @property
    def f(self):
        return self.g + self.h
    
    def __lt__(self, other):
        return self.f < other.f
    
    def __eq__(self, other):
        return (self.x == other.x and self.y == other.y and self.z == other.z)
    
    def __hash__(self):
        return hash((self.x, self.y, self.z))

class HybridPathPlanner:
    """
    Hybrid path planner combining A* global planning with APF local avoidance
    """
    
    def __init__(self):
        # Load planning parameters
        self.safety_distance = PLANNING['safety_distance']
        self.critical_distance = PLANNING['critical_distance']
        self.grid_resolution = PLANNING['grid_resolution']
        self.planning_horizon = PLANNING['planning_horizon']
        self.replanning_threshold = PLANNING['replanning_threshold']
        
        # APF parameters
        self.apf_attractive_gain = PLANNING['apf_attractive_gain']
        self.apf_repulsive_gain = PLANNING['apf_repulsive_gain']
        self.apf_influence_distance = PLANNING['apf_influence_distance']
        
        # Speed limits
        self.max_velocity = PLANNING['max_velocity']
        self.cruise_speed = PLANNING['cruise_speed']
        
        # Current path
        self.current_path = []
        self.path_index = 0
        
        print("Hybrid Path Planner initialized")
    
    def plan_global_path(self, start: Tuple[float, float, float],
                        goal: Tuple[float, float, float],
                        obstacles: List[Tuple[float, float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Plan global path using A* algorithm
        
        Args:
            start: Start position (x, y, z)
            goal: Goal position (x, y, z)
            obstacles: List of obstacles (x, y, z, radius)
            
        Returns:
            path: List of waypoints [(x, y, z), ...]
        """
        # Create grid
        start_node = Node(*start, g=0)
        goal_node = Node(*goal)
        start_node.h = self._heuristic(start_node, goal_node)
        
        # Initialize open and closed lists
        open_list = [start_node]
        closed_set = set()
        
        while open_list:
            # Get node with lowest f score
            current = heapq.heappop(open_list)
            
            # Check if goal reached
            if self._distance_3d(current, goal_node) < self.grid_resolution:
                return self._reconstruct_path(current)
            
            closed_set.add((current.x, current.y, current.z))
            
            # Explore neighbors
            for neighbor in self._get_neighbors(current):
                neighbor_tuple = (neighbor.x, neighbor.y, neighbor.z)
                
                if neighbor_tuple in closed_set:
                    continue
                
                # Check if neighbor collides with obstacles
                if self._collides_with_obstacles(neighbor, obstacles):
                    continue
                
                # Calculate tentative g score
                tentative_g = current.g + self._distance_3d(current, neighbor)
                
                # Check if this is better path
                if tentative_g < neighbor.g:
                    neighbor.parent = current
                    neighbor.g = tentative_g
                    neighbor.h = self._heuristic(neighbor, goal_node)
                    
                    if neighbor not in open_list:
                        heapq.heappush(open_list, neighbor)
        
        # No path found, return direct line
        print("WARNING: A* failed to find path, using direct line")
        return [start, goal]
    
    def _get_neighbors(self, node: Node) -> List[Node]:
        """Get neighboring nodes in 3D grid"""
        neighbors = []
        
        # 26 directions in 3D (3^3 - 1)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    
                    x = node.x + dx * self.grid_resolution
                    y = node.y + dy * self.grid_resolution
                    z = node.z + dz * self.grid_resolution
                    
                    neighbors.append(Node(x, y, z))
        
        return neighbors
    
    def _heuristic(self, node1: Node, node2: Node) -> float:
        """Euclidean distance heuristic"""
        return self._distance_3d(node1, node2)
    
    def _distance_3d(self, node1: Node, node2: Node) -> float:
        """3D Euclidean distance"""
        return np.sqrt((node1.x - node2.x)**2 + 
                      (node1.y - node2.y)**2 + 
                      (node1.z - node2.z)**2)
    
    def _collides_with_obstacles(self, node: Node, 
                                 obstacles: List[Tuple[float, float, float, float]]) -> bool:
        """Check if node collides with any obstacle"""
        for obs_x, obs_y, obs_z, obs_radius in obstacles:
            distance = np.sqrt((node.x - obs_x)**2 + 
                             (node.y - obs_y)**2 + 
                             (node.z - obs_z)**2)
            
            if distance < (obs_radius + self.safety_distance):
                return True
        
        return False
    
    def _reconstruct_path(self, node: Node) -> List[Tuple[float, float, float]]:
        """Reconstruct path from goal to start"""
        path = []
        current = node
        
        while current is not None:
            path.append((current.x, current.y, current.z))
            current = current.parent
        
        path.reverse()
        return path
    
    def compute_apf_force(self, position: Tuple[float, float, float],
                         goal: Tuple[float, float, float],
                         obstacles: List[Tuple[float, float, float, float]]) -> Tuple[float, float, float]:
        """
        Compute artificial potential field force
        
        Args:
            position: Current position (x, y, z)
            goal: Goal position (x, y, z)
            obstacles: List of obstacles (x, y, z, radius)
            
        Returns:
            force: Force vector (fx, fy, fz)
        """
        px, py, pz = position
        gx, gy, gz = goal
        
        # Attractive force toward goal
        dx = gx - px
        dy = gy - py
        dz = gz - pz
        dist_to_goal = np.sqrt(dx**2 + dy**2 + dz**2)
        
        if dist_to_goal > 0:
            f_attr_x = self.apf_attractive_gain * dx / dist_to_goal
            f_attr_y = self.apf_attractive_gain * dy / dist_to_goal
            f_attr_z = self.apf_attractive_gain * dz / dist_to_goal
        else:
            f_attr_x = f_attr_y = f_attr_z = 0
        
        # Repulsive force from obstacles
        f_rep_x = f_rep_y = f_rep_z = 0
        
        for obs_x, obs_y, obs_z, obs_radius in obstacles:
            dx_obs = px - obs_x
            dy_obs = py - obs_y
            dz_obs = pz - obs_z
            dist_to_obs = np.sqrt(dx_obs**2 + dy_obs**2 + dz_obs**2)
            
            # Only consider obstacles within influence distance
            if dist_to_obs < self.apf_influence_distance and dist_to_obs > 0:
                # Repulsive force magnitude
                force_mag = self.apf_repulsive_gain * (
                    1.0 / dist_to_obs - 1.0 / self.apf_influence_distance
                ) / (dist_to_obs ** 2)
                
                # Force direction (away from obstacle)
                f_rep_x += force_mag * dx_obs / dist_to_obs
                f_rep_y += force_mag * dy_obs / dist_to_obs
                f_rep_z += force_mag * dz_obs / dist_to_obs
        
        # Total force
        fx = f_attr_x + f_rep_x
        fy = f_attr_y + f_rep_y
        fz = f_attr_z + f_rep_z
        
        return (fx, fy, fz)
    
    def smooth_path(self, path: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Smooth path using cubic spline interpolation
        
        Args:
            path: Original path
            
        Returns:
            smoothed_path: Smoothed path with more waypoints
        """
        if len(path) < 3:
            return path
        
        # Extract x, y, z coordinates
        path_array = np.array(path)
        
        # Create parameter t
        t = np.linspace(0, 1, len(path))
        t_smooth = np.linspace(0, 1, len(path) * 5)  # 5x more points
        
        # Interpolate each dimension
        try:
            cs_x = CubicSpline(t, path_array[:, 0])
            cs_y = CubicSpline(t, path_array[:, 1])
            cs_z = CubicSpline(t, path_array[:, 2])
            
            x_smooth = cs_x(t_smooth)
            y_smooth = cs_y(t_smooth)
            z_smooth = cs_z(t_smooth)
            
            smoothed_path = list(zip(x_smooth, y_smooth, z_smooth))
            return smoothed_path
        except:
            # If smoothing fails, return original path
            return path
    
    def check_path_blocked(self, path: List[Tuple[float, float, float]],
                          obstacles: List[Tuple[float, float, float, float]]) -> float:
        """
        Check what percentage of path is blocked by obstacles
        
        Args:
            path: Path to check
            obstacles: List of obstacles
            
        Returns:
            blocked_ratio: Ratio of path that is blocked (0.0 to 1.0)
        """
        if not path:
            return 0.0
        
        blocked_count = 0
        
        for waypoint in path:
            wx, wy, wz = waypoint
            
            for obs_x, obs_y, obs_z, obs_radius in obstacles:
                distance = np.sqrt((wx - obs_x)**2 + 
                                 (wy - obs_y)**2 + 
                                 (wz - obs_z)**2)
                
                if distance < (obs_radius + self.safety_distance):
                    blocked_count += 1
                    break
        
        return blocked_count / len(path)
    
    def get_velocity_command(self, position: Tuple[float, float, float],
                            goal: Tuple[float, float, float],
                            obstacles: List[Tuple[float, float, float, float]],
                            use_apf: bool = True) -> Tuple[float, float, float]:
        """
        Get velocity command toward goal while avoiding obstacles
        
        Args:
            position: Current position
            goal: Goal position
            obstacles: List of obstacles
            use_apf: Whether to use APF for local avoidance
            
        Returns:
            velocity: Velocity command (vx, vy, vz)
        """
        if use_apf:
            # Use APF for reactive avoidance
            fx, fy, fz = self.compute_apf_force(position, goal, obstacles)
            
            # Convert force to velocity
            force_mag = np.sqrt(fx**2 + fy**2 + fz**2)
            
            if force_mag > 0:
                vx = (fx / force_mag) * self.cruise_speed
                vy = (fy / force_mag) * self.cruise_speed
                vz = (fz / force_mag) * self.cruise_speed
            else:
                vx = vy = vz = 0
        else:
            # Direct velocity toward goal
            px, py, pz = position
            gx, gy, gz = goal
            
            dx = gx - px
            dy = gy - py
            dz = gz - pz
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            
            if dist > 0:
                vx = (dx / dist) * self.cruise_speed
                vy = (dy / dist) * self.cruise_speed
                vz = (dz / dist) * self.cruise_speed
            else:
                vx = vy = vz = 0
        
        # Limit velocity
        vel_mag = np.sqrt(vx**2 + vy**2 + vz**2)
        if vel_mag > self.max_velocity:
            scale = self.max_velocity / vel_mag
            vx *= scale
            vy *= scale
            vz *= scale
        
        return (vx, vy, vz)

# Test function
def test_planner():
    """Test path planner"""
    planner = HybridPathPlanner()
    
    # Test scenario
    start = (0, 0, 5)
    goal = (20, 20, 5)
    obstacles = [
        (5, 5, 5, 2),   # x, y, z, radius
        (10, 10, 5, 3),
        (15, 8, 5, 2),
    ]
    
    print("\nTesting A* Path Planning")
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Obstacles: {len(obstacles)}")
    
    path = planner.plan_global_path(start, goal, obstacles)
    print(f"\nPath found with {len(path)} waypoints")
    
    # Test path smoothing
    smoothed_path = planner.smooth_path(path)
    print(f"Smoothed path has {len(smoothed_path)} waypoints")
    
    # Test APF
    print("\nTesting APF Force")
    force = planner.compute_apf_force(start, goal, obstacles)
    print(f"Force at start: {force}")
    
    # Test velocity command
    velocity = planner.get_velocity_command(start, goal, obstacles, use_apf=True)
    print(f"Velocity command: {velocity}")

if __name__ == "__main__":
    test_planner()
