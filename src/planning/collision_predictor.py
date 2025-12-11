"""
Collision Prediction and Risk Assessment
Predicts potential collisions based on drone trajectory and obstacle positions
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import PLANNING, SAFETY

@dataclass
class CollisionRisk:
    """Collision risk assessment"""
    risk_score: float  # 0.0 to 1.0
    time_to_collision: float  # seconds
    closest_obstacle: Optional[Tuple[float, float, float, float]] = None  # (x, y, z, radius)
    collision_point: Optional[Tuple[float, float, float]] = None

class CollisionPredictor:
    """
    Predict collisions and assess risk
    """
    
    def __init__(self):
        self.safety_distance = PLANNING['safety_distance']
        self.critical_distance = PLANNING['critical_distance']
        self.collision_buffer = PLANNING['collision_buffer']
        self.ttc_threshold = SAFETY['time_to_collision_threshold']
        self.prediction_horizon = 2.0  # seconds
        
        print("Collision Predictor initialized")
    
    def predict_trajectory(self, position: Tuple[float, float, float],
                          velocity: Tuple[float, float, float],
                          time_horizon: float = None) -> List[Tuple[float, float, float]]:
        """
        Predict drone trajectory
        
        Args:
            position: Current position (x, y, z)
            velocity: Current velocity (vx, vy, vz)
            time_horizon: Prediction time in seconds
            
        Returns:
            trajectory: List of future positions
        """
        if time_horizon is None:
            time_horizon = self.prediction_horizon
        
        px, py, pz = position
        vx, vy, vz = velocity
        
        # Sample trajectory at 10 Hz
        dt = 0.1
        num_steps = int(time_horizon / dt)
        
        trajectory = []
        for i in range(num_steps):
            t = i * dt
            x = px + vx * t
            y = py + vy * t
            z = pz + vz * t
            trajectory.append((x, y, z))
        
        return trajectory
    
    def calculate_time_to_collision(self, position: Tuple[float, float, float],
                                    velocity: Tuple[float, float, float],
                                    obstacle: Tuple[float, float, float, float]) -> float:
        """
        Calculate time to collision with obstacle
        
        Args:
            position: Current position
            velocity: Current velocity
            obstacle: Obstacle (x, y, z, radius)
            
        Returns:
            ttc: Time to collision in seconds (inf if no collision)
        """
        px, py, pz = position
        vx, vy, vz = velocity
        ox, oy, oz, radius = obstacle
        
        # Relative position
        dx = px - ox
        dy = py - oy
        dz = pz - oz
        
        # Velocity magnitude
        v_squared = vx**2 + vy**2 + vz**2
        
        if v_squared < 1e-6:
            # Not moving, check if already in collision
            distance = np.sqrt(dx**2 + dy**2 + dz**2)
            if distance < (radius + self.safety_distance):
                return 0.0
            else:
                return float('inf')
        
        # Coefficients for quadratic equation
        # ||p + v*t - o||^2 = r^2
        a = v_squared
        b = 2 * (dx * vx + dy * vy + dz * vz)
        c = dx**2 + dy**2 + dz**2 - (radius + self.safety_distance)**2
        
        # Solve quadratic equation
        discriminant = b**2 - 4*a*c
        
        if discriminant < 0:
            # No collision
            return float('inf')
        
        # Two solutions
        t1 = (-b - np.sqrt(discriminant)) / (2*a)
        t2 = (-b + np.sqrt(discriminant)) / (2*a)
        
        # We want the smaller positive time
        if t1 > 0:
            return t1
        elif t2 > 0:
            return t2
        else:
            return float('inf')
    
    def assess_collision_risk(self, position: Tuple[float, float, float],
                             velocity: Tuple[float, float, float],
                             obstacles: List[Tuple[float, float, float, float]]) -> CollisionRisk:
        """
        Assess overall collision risk
        
        Args:
            position: Current position
            velocity: Current velocity
            obstacles: List of obstacles
            
        Returns:
            risk: CollisionRisk object
        """
        if not obstacles:
            return CollisionRisk(risk_score=0.0, time_to_collision=float('inf'))
        
        # Find closest obstacle and minimum TTC
        min_ttc = float('inf')
        closest_obstacle = None
        collision_point = None
        
        for obstacle in obstacles:
            ttc = self.calculate_time_to_collision(position, velocity, obstacle)
            
            if ttc < min_ttc:
                min_ttc = ttc
                closest_obstacle = obstacle
                
                # Calculate collision point
                if ttc < float('inf'):
                    px, py, pz = position
                    vx, vy, vz = velocity
                    collision_point = (
                        px + vx * ttc,
                        py + vy * ttc,
                        pz + vz * ttc
                    )
        
        # Calculate risk score
        # Risk = 1.0 if TTC < threshold, decreases to 0 at 2x threshold
        if min_ttc < self.ttc_threshold:
            risk_score = 1.0
        elif min_ttc < 2 * self.ttc_threshold:
            risk_score = 1.0 - (min_ttc - self.ttc_threshold) / self.ttc_threshold
        else:
            risk_score = 0.0
        
        # Also consider immediate distance
        px, py, pz = position
        
        for obstacle in obstacles:
            ox, oy, oz, radius = obstacle
            distance = np.sqrt((px - ox)**2 + (py - oy)**2 + (pz - oz)**2)
            
            # Critical if very close
            if distance < self.critical_distance:
                risk_score = max(risk_score, 0.9)
            elif distance < self.safety_distance:
                risk_score = max(risk_score, 0.5)
        
        return CollisionRisk(
            risk_score=risk_score,
            time_to_collision=min_ttc,
            closest_obstacle=closest_obstacle,
            collision_point=collision_point
        )
    
    def should_emergency_stop(self, risk: CollisionRisk) -> bool:
        """
        Determine if emergency stop should be triggered
        
        Args:
            risk: CollisionRisk object
            
        Returns:
            stop: True if emergency stop needed
        """
        # Emergency stop if high risk or very close
        if risk.risk_score >= 0.9:
            return True
        
        if risk.time_to_collision < 0.5:  # Less than 0.5 seconds
            return True
        
        return False
    
    def get_avoidance_direction(self, position: Tuple[float, float, float],
                               obstacle: Tuple[float, float, float, float]) -> Tuple[float, float, float]:
        """
        Get recommended avoidance direction
        
        Args:
            position: Current position
            obstacle: Closest obstacle
            
        Returns:
            direction: Unit vector pointing away from obstacle
        """
        px, py, pz = position
        ox, oy, oz, _ = obstacle
        
        # Direction away from obstacle
        dx = px - ox
        dy = py - oy
        dz = pz - oz
        
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        
        if distance > 0:
            return (dx/distance, dy/distance, dz/distance)
        else:
            # Default: move up
            return (0, 0, 1)

# Test function
def test_collision_predictor():
    """Test collision predictor"""
    predictor = CollisionPredictor()
    
    # Test scenario 1: Direct collision
    print("\nTest 1: Direct Collision Course")
    position = (0, 0, 5)
    velocity = (2, 2, 0)  # Moving at 2 m/s
    obstacle = (10, 10, 5, 2)  # 10m away, 2m radius
    
    ttc = predictor.calculate_time_to_collision(position, velocity, obstacle)
    print(f"Position: {position}")
    print(f"Velocity: {velocity}")
    print(f"Obstacle: {obstacle}")
    print(f"Time to Collision: {ttc:.2f} seconds")
    
    # Test scenario 2: No collision
    print("\nTest 2: No Collision")
    position = (0, 0, 5)
    velocity = (1, 0, 0)  # Moving perpendicular
    obstacle = (0, 10, 5, 2)
    
    ttc = predictor.calculate_time_to_collision(position, velocity, obstacle)
    print(f"Time to Collision: {ttc:.2f} seconds (should be inf)")
    
    # Test scenario 3: Risk assessment
    print("\nTest 3: Risk Assessment")
    position = (0, 0, 5)
    velocity = (3, 3, 0)
    obstacles = [
        (5, 5, 5, 2),
        (10, 10, 5, 3),
        (20, 20, 5, 2),
    ]
    
    risk = predictor.assess_collision_risk(position, velocity, obstacles)
    print(f"Risk Score: {risk.risk_score:.2f}")
    print(f"Time to Collision: {risk.time_to_collision:.2f}s")
    print(f"Emergency Stop: {predictor.should_emergency_stop(risk)}")

if __name__ == "__main__":
    test_collision_predictor()
