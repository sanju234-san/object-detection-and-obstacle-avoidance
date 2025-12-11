# VAJRAA - Autonomous Drone Navigation System

🚁 **Vision AI Joint Real-time Autonomous Aviation**

A comprehensive autonomous drone system with real-time obstacle detection, GPS navigation, and intelligent avoidance capabilities. Built for Smart India Hackathon 2025.

## ✨ Key Features

- 🎯 **Real-time Object Detection** - YOLOv8-powered multi-object detection with bounding boxes
- 🧭 **GPS Waypoint Navigation** - Automated navigation with coordinate tracking
- 🎮 **Flight Controller Integration** - MAVLink communication with Pixhawk/ArduPilot
- 🤖 **AUTO/MANUAL Modes** - Toggle between autonomous and pilot control
- 📹 **Professional Drone Camera View** - Military-style HUD interface
- 🛡️ **Collision Avoidance** - Distance-based warnings with directional guidance
- 🎓 **Custom Trained Model** - 13-class obstacle classifier with 100% accuracy

---

## 📁 Complete File Structure & Documentation

### 🎬 Demo Applications (`demo/`)

#### ⭐ **`vajraa_pro_camera.py`** - RECOMMENDED FOR HACKATHON
**Complete professional drone system with full integration**
- **Features:** Military-style HUD, GPS navigation, flight controller, AUTO/MANUAL mode toggle
- **Detection:** YOLOv8n (80 COCO classes) with bounding boxes
- **Display:** 1280x720 professional drone camera view
- **Panels:** Flight data (left), Detection stats (right), Mode indicator (top center)
- **Controls:** `M` (mode), `N` (waypoint), `A` (arm), `F` (fullscreen), `Q` (quit)
- **Best For:** Final presentation - shows complete autonomous system

#### **`vajraa_enhanced.py`** - Collision Warnings
**Universal object detection with proximity alerts**
- **Features:** Detects ALL objects, color-coded danger zones, avoidance directions
- **Detection:** All 80 classes with 35% confidence threshold
- **Warnings:** RED (danger), ORANGE (caution), GREEN (safe) zones
- **Guidance:** Shows "MOVE LEFT/RIGHT/CLIMB UP" with directional arrows
- **Best For:** Demonstrating collision avoidance logic

#### **`vajraa_navigator.py`** - GPS Navigation
**Clean UI focused on waypoint navigation**
- **Features:** GPS waypoint tracking, progress bar, compact panels
- **Detection:** Priority objects (people, vehicles, furniture)
- **UI:** Left panel (GPS), Right panel (Stats)
- **Best For:** GPS navigation demonstration

#### **`vajraa_clean.py`** - Minimal Interface
**Clean, customizable UI**
- **Features:** Toggleable panels (boxes, labels, stats, path, zones)
- **Detection:** Filter to important objects only
- **Controls:** Toggle everything on/off
- **Best For:** Simple professional presentation

#### **`vajraa_complete.py`** - Path Planning
**Visualizes path planning algorithms**
- **Features:** Obstacle zones, planned paths, avoidance trajectories
- **Visualization:** Green path lines, red danger zones, drone/target markers
- **Best For:** Technical demonstration of planning algorithms

#### **`vajraa_autonomous.py`** - Custom Model
**Shows YOUR trained model in action**
- **Model:** Your custom 13-class classifier (models/yolov8n_classifier.pt)
- **Features:** Specific avoidance actions per obstacle type
- **Classes:** 10 ground + 3 aerial obstacles
- **Strategies:** CLIMB, TURN, GO_AROUND with altitude changes
- **Best For:** Highlighting custom training achievement

#### **`live_demo.py`** - Basic Demo
**Simple interactive webcam demo**
- **Features:** Real-time detection, performance metrics
- **Best For:** Quick testing

---

### 🧠 Core System Modules (`src/`)

#### **Detection (`src/detection/`)**

**`detector.py`**
- Main YOLOv8 detection engine
- Loads and manages detection models
- Processes frames and returns detections with confidence scores
- Handles model initialization and inference

**`depth_estimator.py`**
- Estimates distance to detected objects
- Uses monocular depth estimation (size-based and position-based)
- Provides 3D spatial awareness for collision avoidance
- Calculates object depth from camera

#### **Planning (`src/planning/`)**

**`hybrid_planner.py`**
- Combines A* global path planning with Artificial Potential Field (APF)
- Generates collision-free paths around obstacles
- Optimizes routes while maintaining safety distances
- Real-time path updates based on obstacle detection

**`collision_predictor.py`**
- Calculates Time-to-Collision (TTC) for detected obstacles
- Assesses collision risk probability
- Triggers emergency stops when risk > threshold
- Provides early warning system

#### **Navigation (`src/navigation/`)**

**`gps_navigator.py`**
- Manages GPS waypoint lists and mission progress
- Converts GPS (lat/lon) to local NED coordinates
- Calculates distances and bearings to waypoints
- Tracks current position and navigation state
- Supports waypoint advancement and mission completion

**`flight_controller.py`**
- MAVLink communication interface
- Supports Pixhawk/ArduPilot flight controllers
- Sends velocity and position commands
- Reads telemetry: altitude, speed, attitude, battery, GPS
- ARM/DISARM control
- Flight mode setting (GUIDED, STABILIZE, RTL)
- Includes simulation mode for testing without hardware

#### **Backend API (`src/backend/`)**

**`drone_backend.py`**
- FastAPI REST API server for mobile app integration
- WebSocket for real-time telemetry streaming
- Endpoints: waypoints, mission control, emergency stop
- JSON telemetry format for mobile apps
- CORS enabled for cross-origin requests

#### **Main Integration (`src/`)**

**`autonomous_system.py`**
- Main autonomous system integrating all modules
- State machine: IDLE → ARM → NAVIGATE → LAND
- Real-time control loop (10Hz)
- Coordinates detection, planning, and control
- Implements safety checks and failsafes

---

### 🎓 Training & Testing

#### **Training Scripts (`training/`)**

**`train_classifier.py`** ⭐ **Primary training script**
- Trains YOLOv8 classification model on your dataset
- 13 custom classes (10 ground + 3 aerial obstacles)
- Saves to `models/yolov8n_classifier.pt`
- Shows training progress and class distribution
- Usage: `python training/train_classifier.py`

**`train_yolov8.py`**
- Alternative: trains object detection model (bounding boxes)
- Uses YOLO format annotations
- For detection instead of classification

**`setup_aerial_dataset.py`**
- Creates folder structure for aerial images
- Sets up tree/forest/mountains directories
- Provides data collection instructions

**`download_aerial_images.py`**
- Attempts automated aerial image download
- Note: May have API limitations

**`dataset_config.yaml`**
- Dataset configuration for training
- Paths, class names, augmentation settings

#### **Testing (`tests/`)**

**`test_model.py`** ⭐ **Comprehensive testing suite**
- Validates dataset structure and organization
- Tests model on random sample images
- Calculates accuracy on test set
- Includes webcam demo mode
- **Achieved:** 100% accuracy on test dataset
- Usage: `python tests/test_model.py`

---

### 📦 Models

#### **Active Models (`models/`)**

**`yolov8n_classifier.pt`** (3 MB)
- YOUR custom-trained 13-class obstacle classifier
- 100% test accuracy
- Used in `vajraa_autonomous.py`

#### **Model Backups (`trained_models/`)**

**`best.pt`** (9 MB)
- Best training checkpoint
**`yolov8n_classifier.pt`** (3 MB)
- Backup of custom model

#### **Training Results (`runs/classify/`)**
- `drone_obstacles/` - First training run
- `drone_obstacles2/` - Second training run
- Each contains: weights, metrics, confusion matrix

---

### 📚 Documentation Files

**`README.md`** (this file)
- Complete project documentation
- Setup and usage instructions
- File structure guide

**`DEMO_GUIDE.md`**
- Comparison of all demo options
- Feature table
- Hackathon presentation tips
- Controls reference

**`TRAINED_MODELS_SUMMARY.md`**
- Detailed model documentation
- Training achievements
- Model comparison
- Usage instructions

**`AERIAL_DATASET_GUIDE.md`**
- Guide for collecting aerial images
- Free data sources
- Quality requirements
- Dataset organization

**`HACKATHON_SETUP.md`**
- Quick setup for Smart India Hackathon
- Fast track instructions
- Next steps

**`MODEL_TEST_RESULTS.md`**
- Test results and metrics
- Accuracy documentation
- Deployment readiness

**`walkthrough.md`**
- Implementation details
- System architecture
- Module integration guide

---

### ⚙️ Configuration

**`config/config.py`**
- Central configuration file for all system parameters
- Detection settings (model path, confidence, input size)
- Navigation parameters (waypoint tolerance, altitude limits)
- Control settings (MAVLink connection, baud rate)
- Safety thresholds (battery, distance, collision risk)
- Planning parameters (A*, APF settings)

**`requirements.txt`**
- All Python dependencies
- Install with: `pip install -r requirements.txt`
- Includes: ultralytics, opencv-python, numpy, torch, fastapi, etc.

---

### 📊 Dataset Structure

**`dataset/`**
```
dataset/
├── train/          # Training images organized by class
│   ├── chair/
│   ├── door/
│   ├── fence/
│   ├── garbage_bin/
│   ├── obstacle/
│   ├── plant/
│   ├── pothole/
│   ├── stairs/
│   ├── table/
│   ├── vehicle/
│   ├── tree/       # Aerial obstacles
│   ├── forest/
│   └── mountains/
└── test/           # Test images (same structure)
    ├── chair/
    └── ...
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Professional Drone Camera (Recommended)
```bash
python demo/vajraa_pro_camera.py
```

**Controls:**
- **M** - Toggle AUTO/MANUAL mode
- **N** - Next GPS waypoint
- **A** - Arm/Disarm motors
- **F** - Fullscreen
- **Q** - Quit

### 3. (Optional) Train Custom Model
```bash
# Organize images in dataset/train/ and dataset/test/
python training/train_classifier.py
```

### 4. (Optional) Test Model
```bash
python tests/test_model.py
```

---

## 🎯 Which Demo For What Purpose?

| Purpose | Demo File | Why |
|---------|-----------|-----|
| **Hackathon Final Demo** | `vajraa_pro_camera.py` | Complete system, professional HUD |
| **Collision Avoidance** | `vajraa_enhanced.py` | Shows warnings & directions |
| **GPS Navigation** | `vajraa_navigator.py` | Waypoint focus |
| **Your Training** | `vajraa_autonomous.py` | Custom 13-class model |
| **Clean Presentation** | `vajraa_clean.py` | Minimal professional UI |
| **Path Planning** | `vajraa_complete.py` | Algorithm visualization |

---

## 📡 Backend API (For Mobile App)

### Start API Server
```bash
python src/backend/drone_backend.py
```

Access at: `http://localhost:8000`
API Docs: `http://localhost:8000/docs`

### REST Endpoints
- `POST /api/mission/waypoints` - Upload GPS waypoints
- `POST /api/mission/start` - Start autonomous mission
- `POST /api/mission/stop` - Stop mission
- `POST /api/emergency-stop` - Emergency stop
- `GET /api/status` - Get drone status
- `WS /ws/telemetry` - Real-time telemetry stream

---

## 🎓 Training Your Model

### Dataset Preparation
1. Organize images by class in `dataset/train/` and `dataset/test/`
2. Each class in its own folder
3. Recommended: 50-100+ images per class

### Train
```bash
python training/train_classifier.py
```

### Test
```bash
python tests/test_model.py
```

### Current Achievement
- ✅ 13-class classifier trained
- ✅ 100% accuracy on test set
- ✅ Model size: 3 MB
- ✅ Ready for deployment

---

## 🛡️ Safety Features

1. **Emergency Stop** - Collision risk > 90% triggers immediate stop
2. **Distance Warnings** - Color-coded danger zones (RED/ORANGE/GREEN)
3. **Avoidance Guidance** - Directional arrows (MOVE LEFT/RIGHT/UP)
4. **Battery Monitoring** - Displayed in flight data panel
5. **GPS Tracking** - Real-time position and waypoint progress
6. **Flight Modes** - AUTO (autonomous) and MANUAL (pilot control)

---

## 🏆 Smart India Hackathon 2025

### What to Demo

**1. Start with `vajraa_pro_camera.py`** (Main demo)
- Professional military-style interface
- Show AUTO/MANUAL mode toggle
- Demonstrate GPS waypoint navigation
- Point camera at objects → show real-time detection

**2. Then show `vajraa_autonomous.py`** (Your achievement)
- "We trained a custom model with 100% accuracy"
- Show 13 specific obstacle classes
- Demonstrate specific avoidance strategies

### Talking Points
- ✅ Real-time multi-object detection
- ✅ Custom trained model (100% accuracy)
- ✅ GPS autonomous navigation
- ✅ Flight controller integration (AUTO/MANUAL)
- ✅ Professional drone camera HUD
- ✅ Collision avoidance with directional guidance
- ✅ Mobile app ready (REST API + WebSocket)

---

## 📊 System Performance

- **Detection FPS:** 20-30 FPS (YOLOv8n on webcam)
- **Model Accuracy:** 100% on test set (custom classifier)
- **Resolution:** 1280x720 (pro camera view)
- **Latency:** <100ms detection, <200ms end-to-end

---

## 🔧 Hardware Recommendations

### For Actual Drone Deployment
- **Onboard Computer:** NVIDIA Jetson Nano/Xavier or Raspberry Pi 4
- **Camera:** USB webcam or CSI camera (for Raspberry Pi)
- **Flight Controller:** Pixhawk 4 with MAVLink support
- **GPS module:** High-precision GPS
- **Communication:** WiFi or 4G LTE module

### For Demo/Development
- Laptop with webcam
- Windows/Linux/Mac
- Optional: NVIDIA GPU for faster training

---

## 🐛 Troubleshooting

### Issue: "Model not found"
**Solution:** The system uses pretrained YOLOv8n which auto-downloads. For custom model, ensure you've run training first.

### Issue: "Camera not opening"
**Solution:** Check webcam permissions, ensure no other app is using camera

### Issue: PyMAVLink warning
**Solution:** This is normal - system uses simulation mode automatically

### Issue: Slow detection
**Solution:** Reduce confidence threshold or use smaller input size in config.py

---

## 📜 Project Credits

**Built for:** Smart India Hackathon 2025  
**System:** VAJRAA - Vision AI Joint Real-time Autonomous Aviation  
**Components:** YOLOv8, GPS Navigation, Flight Control, Collision Avoidance  

---

## ⚠️ Safety Warning

**Always test in simulation first!** Real drone flights should only be conducted:
- In controlled environments
- With proper safety measures
- In compliance with local regulations
- With experienced operators present
- Away from people and property

---

**Thank you for using VAJRAA! Good luck with your hackathon! 🏆🚁**
