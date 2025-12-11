"""
Flight Controller Interface
MAVLink communication with Pixhawk/ArduPilot flight controller
"""

import time
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from pathlib import Path
import sys

try:
    from pymavlink import mavutil
    MAVLINK_AVAILABLE = True
except ImportError:
    MAVLINK_AVAILABLE = False
    print("WARNING: pymavlink not installed, using simulation mode")

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import CONTROL, NAVIGATION

@dataclass
class Telemetry:
    """Drone telemetry data"""
    timestamp: float
    position: Tuple[float, float, float]  # (x, y, z) in local frame
    velocity: Tuple[float, float, float]  # (vx, vy, vz)
    attitude: Tuple[float, float, float]  # (roll, pitch, yaw) in degrees
    battery: float  # Battery percentage
    armed: bool
    mode: str
    gps_fix: int  # 0=no fix, 2=2D, 3=3D
    satellites: int

class FlightController:
    """
    Interface to flight controller via MAVLink
    """
    
    def __init__(self, connection_string: str = None, simulation: bool = False):
        """
        Initialize flight controller connection
        
        Args:
            connection_string: MAVLink connection string (e.g., '/dev/ttyACM0')
            simulation: Use simulation mode (no real hardware)
        """
        self.connection_string = connection_string or CONTROL['mavlink_connection']
        self.simulation = simulation or not MAVLINK_AVAILABLE
        self.connection = None
        self.telemetry = None
        self.connected = False
        
        # Simulation state
        self.sim_position = (0.0, 0.0, 0.0)
        self.sim_velocity = (0.0, 0.0, 0.0)
        self.sim_attitude = (0.0, 0.0, 0.0)
        self.sim_armed = False
        
        if not self.simulation:
            self._connect()
        else:
            print("Flight Controller initialized in SIMULATION mode")
            self.connected = True
    
    def _connect(self):
        """Connect to flight controller"""
        if not MAVLINK_AVAILABLE:
            print("ERROR: pymavlink not available")
            return
        
        try:
            print(f"Connecting to flight controller: {self.connection_string}")
            self.connection = mavutil.mavlink_connection(
                self.connection_string,
                baud=CONTROL['mavlink_baud']
            )
            
            # Wait for heartbeat
            print("Waiting for heartbeat...")
            self.connection.wait_heartbeat(timeout=CONTROL['connection_timeout'])
            print(f"Heartbeat received from system {self.connection.target_system}")
            
            self.connected = True
            
        except Exception as e:
            print(f"ERROR: Failed to connect to flight controller: {e}")
            print("Falling back to simulation mode")
            self.simulation = True
            self.connected = True
    
    def arm(self) -> bool:
        """Arm the drone"""
        if self.simulation:
            self.sim_armed = True
            print("Simulation: Drone ARMED")
            return True
        
        if not self.connected:
            return False
        
        try:
            self.connection.mav.command_long_send(
                self.connection.target_system,
                self.connection.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,  # confirmation
                1,  # arm
                0, 0, 0, 0, 0, 0
            )
            
            print("Arming command sent")
            return True
            
        except Exception as e:
            print(f"ERROR: Failed to arm: {e}")
            return False
    
    def disarm(self) -> bool:
        """Disarm the drone"""
        if self.simulation:
            self.sim_armed = False
            print("Simulation: Drone DISARMED")
            return True
        
        if not self.connected:
            return False
        
        try:
            self.connection.mav.command_long_send(
                self.connection.target_system,
                self.connection.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,  # confirmation
                0,  # disarm
                0, 0, 0, 0, 0, 0
            )
            
            print("Disarming command sent")
            return True
            
        except Exception as e:
            print(f"ERROR: Failed to disarm: {e}")
            return False
    
    def send_velocity_command(self, vx: float, vy: float, vz: float, yaw_rate: float = 0.0):
        """
        Send velocity command in NED frame
        
        Args:
            vx: North velocity (m/s)
            vy: East velocity (m/s)
            vz: Down velocity (m/s, positive = down)
            yaw_rate: Yaw rate (deg/s)
        """
        if self.simulation:
            # Update simulation state
            dt = 0.1  # 10 Hz update
            self.sim_position = (
                self.sim_position[0] + vx * dt,
                self.sim_position[1] + vy * dt,
                self.sim_position[2] + vz * dt
            )
            self.sim_velocity = (vx, vy, vz)
            return
        
        if not self.connected:
            return
        
        try:
            # Send velocity command in NED frame
            self.connection.mav.set_position_target_local_ned_send(
                0,  # time_boot_ms
                self.connection.target_system,
                self.connection.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                0b0000111111000111,  # type_mask (velocity components)
                0, 0, 0,  # position
                vx, vy, vz,  # velocity
                0, 0, 0,  # acceleration
                0, np.radians(yaw_rate)  # yaw, yaw_rate
            )
            
        except Exception as e:
            print(f"ERROR: Failed to send velocity command: {e}")
    
    def send_position_command(self, x: float, y: float, z: float, heading: float = 0.0):
        """
        Send position command in NED frame
        
        Args:
            x: North position (m)
            y: East position (m)
            z: Down position (m, negative = altitude)
            heading: Heading (degrees)
        """
        if self.simulation:
            self.sim_position = (x, y, z)
            return
        
        if not self.connected:
            return
        
        try:
            self.connection.mav.set_position_target_local_ned_send(
                0,
                self.connection.target_system,
                self.connection.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                0b0000111111111000,  # type_mask (position components)
                x, y, z,
                0, 0, 0,  # velocity
                0, 0, 0,  # acceleration
                np.radians(heading), 0
            )
            
        except Exception as e:
            print(f"ERROR: Failed to send position command: {e}")
    
    def get_telemetry(self) -> Optional[Telemetry]:
        """Get current telemetry"""
        if self.simulation:
            return Telemetry(
                timestamp=time.time(),
                position=self.sim_position,
                velocity=self.sim_velocity,
                attitude=self.sim_attitude,
                battery=75.0,
                armed=self.sim_armed,
                mode="GUIDED",
                gps_fix=3,
                satellites=12
            )
        
        if not self.connected:
            return None
        
        # Read messages from flight controller
        # This is simplified - real implementation would parse multiple message types
        return self.telemetry
    
    def set_mode(self, mode: str) -> bool:
        """
        Set flight mode
        
        Args:
            mode: Flight mode (e.g., 'GUIDED', 'STABILIZE', 'RTL')
        """
        if self.simulation:
            print(f"Simulation: Mode set to {mode}")
            return True
        
        if not self.connected:
            return False
        
        # Mode mapping depends on flight controller type (ArduPilot, PX4, etc.)
        # This is a simplified version
        print(f"Setting mode to: {mode}")
        return True
    
    def emergency_stop(self):
        """Emergency stop - hover in place"""
        print("EMERGENCY STOP")
        self.send_velocity_command(0, 0, 0, 0)
    
    def return_to_launch(self):
        """Return to launch position"""
        print("RETURN TO LAUNCH")
        if not self.simulation:
            self.set_mode('RTL')
        else:
            print("Simulation: Returning to home")
    
    def close(self):
        """Close connection"""
        if self.connection:
            self.connection.close()
        print("Flight controller connection closed")

# Test function
def test_flight_controller():
    """Test flight controller in simulation mode"""
    print("Testing Flight Controller (Simulation)")
    
    fc = FlightController(simulation=True)
    
    # Test basic commands
    print("\nTest: Arm/Disarm")
    fc.arm()
    time.sleep(0.5)
    fc.disarm()
    
    print("\nTest: Velocity Commands")
    fc.arm()
    for i in range(5):
        fc.send_velocity_command(1.0, 0.5, 0.0)
        telem = fc.get_telemetry()
        print(f"Position: {telem.position}, Velocity: {telem.velocity}")
        time.sleep(0.1)
    
    print("\nTest: Emergency Stop")
    fc.emergency_stop()
    
    fc.close()

if __name__ == "__main__":
    test_flight_controller()
