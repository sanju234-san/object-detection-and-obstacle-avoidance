"""
FastAPI Backend Server for Drone Communication
Provides REST API and WebSocket for mobile app integration
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import asyncio
import json
from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import BACKEND

# Pydantic models for API
class Waypoint(BaseModel):
    latitude: float
    longitude: float
    altitude: float

class MissionRequest(BaseModel):
    waypoints: List[Waypoint]

class StatusResponse(BaseModel):
    status: str
    armed: bool
    mode: str
    battery: float
    position: Dict[str, float]
    current_waypoint: Optional[int] = None
    obstacles_detected: int = 0

app = FastAPI(title="Drone Control API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=BACKEND['cors_origins'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (in production, use proper state management)
class DroneState:
    def __init__(self):
        self.mission_active = False
        self.waypoints = []
        self.current_status = {
            "status": "IDLE",
            "armed": False,
            "mode": "STABILIZE",
            "battery": 100.0,
            "position": {"latitude": 0.0, "longitude": 0.0, "altitude": 0.0},
            "obstacles": []
        }
        self.connected_clients = set()

drone_state = DroneState()

# WebSocket manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        drone_state.connected_clients.add(websocket)
        print(f"Client connected. Total connections: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        drone_state.connected_clients.discard(websocket)
        print(f"Client disconnected. Total connections: {len(self.active_connections)}")
    
    async def broadcast(self, message: dict):
        """Broadcast message to all connected clients"""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                print(f"Error sending to client: {e}")
                disconnected.append(connection)
        
        # Remove disconnected clients
        for conn in disconnected:
            self.disconnect(conn)

manager = ConnectionManager()

# REST API Endpoints

@app.get("/")
async def root():
    return {
        "message": "Drone Control API",
        "version": "1.0.0",
        "endpoints": {
            "status": "/api/status",
            "mission": "/api/mission/*",
            "websocket": "/ws/telemetry"
        }
    }

@app.get("/api/status", response_model=StatusResponse)
async def get_status():
    """Get current drone status"""
    return StatusResponse(
        status=drone_state.current_status["status"],
        armed=drone_state.current_status["armed"],
        mode=drone_state.current_status["mode"],
        battery=drone_state.current_status["battery"],
        position=drone_state.current_status["position"],
        current_waypoint=0 if drone_state.waypoints else None,
        obstacles_detected=len(drone_state.current_status.get("obstacles", []))
    )

@app.post("/api/mission/waypoints")
async def upload_waypoints(mission: MissionRequest):
    """Upload mission waypoints"""
    try:
        drone_state.waypoints = [
            {
                "latitude": wp.latitude,
                "longitude": wp.longitude,
                "altitude": wp.altitude
            }
            for wp in mission.waypoints
        ]
        
        print(f"Received {len(drone_state.waypoints)} waypoints")
        
        # Broadcast update to connected clients
        await manager.broadcast({
            "type": "mission_updated",
            "waypoints": drone_state.waypoints,
            "timestamp": datetime.now().isoformat()
        })
        
        return {
            "success": True,
            "message": f"Mission uploaded with {len(drone_state.waypoints)} waypoints",
            "waypoints_count": len(drone_state.waypoints)
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/mission/start")
async def start_mission():
    """Start autonomous mission"""
    if not drone_state.waypoints:
        raise HTTPException(status_code=400, detail="No waypoints uploaded")
    
    drone_state.mission_active = True
    drone_state.current_status["status"] = "MISSION_ACTIVE"
    
    await manager.broadcast({
        "type": "mission_started",
        "timestamp": datetime.now().isoformat()
    })
    
    print("Mission STARTED")
    
    return {
        "success": True,
        "message": "Mission started",
        "waypoints_count": len(drone_state.waypoints)
    }

@app.post("/api/mission/stop")
async def stop_mission():
    """Stop current mission and hover"""
    drone_state.mission_active = False
    drone_state.current_status["status"] = "HOVERING"
    
    await manager.broadcast({
        "type": "mission_stopped",
        "timestamp": datetime.now().isoformat()
    })
    
    print("Mission STOPPED")
    
    return {
        "success": True,
        "message": "Mission stopped, drone hovering"
    }

@app.post("/api/mission/clear")
async def clear_mission():
    """Clear all waypoints"""
    drone_state.waypoints.clear()
    drone_state.mission_active = False
    
    await manager.broadcast({
        "type": "mission_cleared",
        "timestamp": datetime.now().isoformat()
    })
    
    return {
        "success": True,
        "message": "Mission cleared"
    }

@app.post("/api/emergency-stop")
async def emergency_stop():
    """Emergency stop - immediate hover"""
    drone_state.mission_active = False
    drone_state.current_status["status"] = "EMERGENCY_STOP"
    
    await manager.broadcast({
        "type": "emergency_stop",
        "timestamp": datetime.now().isoformat()
    })
    
    print("EMERGENCY STOP ACTIVATED")
    
    return {
        "success": True,
        "message": "Emergency stop activated"
    }

@app.post("/api/rtl")
async def return_to_launch():
    """Return to launch position"""
    drone_state.mission_active = False
    drone_state.current_status["status"] = "RTL"
    
    await manager.broadcast({
        "type": "rtl_activated",
        "timestamp": datetime.now().isoformat()
    })
    
    print("RETURN TO LAUNCH activated")
    
    return {
        "success": True,
        "message": "Returning to launch"
    }

# WebSocket endpoint for real-time telemetry
@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    """
    WebSocket endpoint for real-time telemetry streaming
    """
    await manager.connect(websocket)
    
    try:
        # Send initial connection message
        await websocket.send_json({
            "type": "connected",
            "message": "Connected to drone telemetry stream",
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep connection alive and listen for client messages
        while True:
            try:
                # Wait for client message with timeout
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=BACKEND['ws_heartbeat_interval']
                )
                
                # Handle client messages (heartbeat, commands, etc.)
                message = json.loads(data)
                
                if message.get("type") == "ping":
                    await websocket.send_json({
                        "type": "pong",
                        "timestamp": datetime.now().isoformat()
                    })
                
            except asyncio.TimeoutError:
                # Send periodic telemetry update
                telemetry_data = {
                    "type": "telemetry",
                    "data": drone_state.current_status,
                    "timestamp": datetime.now().isoformat()
                }
                await websocket.send_json(telemetry_data)
            
            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON format"
                })
    
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        print("WebSocket disconnected")
    
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)

# Background task to update telemetry (would be called by main system)
async def update_telemetry(telemetry_data: dict):
    """
    Update telemetry and broadcast to all connected clients
    Called by the main autonomous system
    """
    drone_state.current_status.update(telemetry_data)
    
    await manager.broadcast({
        "type": "telemetry",
        "data": drone_state.current_status,
        "timestamp": datetime.now().isoformat()
    })

# Utility function to update obstacle data
async def update_obstacles(obstacles: List[dict]):
    """Update obstacle detection data"""
    drone_state.current_status["obstacles"] = obstacles
    
    await manager.broadcast({
        "type": "obstacles",
        "data": obstacles,
        "timestamp": datetime.now().isoformat()
    })

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "connected_clients": len(manager.active_connections),
        "mission_active": drone_state.mission_active
    }

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("Drone Backend API Server")
    print("=" * 60)
    print(f"Host: {BACKEND['host']}")
    print(f"Port: {BACKEND['port']}")
    print(f"WebSocket: ws://{BACKEND['host']}:{BACKEND['port']}/ws/telemetry")
    print("=" * 60)
    
    uvicorn.run(
        app,
        host=BACKEND['host'],
        port=BACKEND['port'],
        log_level="info"
    )
