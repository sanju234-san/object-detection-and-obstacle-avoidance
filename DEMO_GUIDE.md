# VAJRAA System - Demo Guide

## 🎯 Available Demos

You now have **4 complete demo options** - choose the one that fits your needs:

---

## 1. **VAJRAA Clean UI** ⭐ RECOMMENDED
**File:** `demo/vajraa_clean.py`

### Features:
- ✅ Clean, minimal, professional interface
- ✅ Multi-object detection with bounding boxes
- ✅ People counting
- ✅ Toggle-able panels (boxes, labels, stats)
- ✅ Compact bottom bar with controls
- ✅ Side panel with detection counts

### Best For:
- **Presentations and demos**
- **Professional look**
- **When UI clarity matters**

### Run:
```bash
python demo/vajraa_clean.py
```

### Controls:
- `Q` - Quit
- `B` - Toggle Boxes
- `L` - Toggle Labels
- `S` - Toggle Stats Panel
- `P` - Toggle Path
- `Z` - Toggle Danger Zones

---

## 2. **VAJRAA Navigator** ⭐ FULL SYSTEM
**File:** `demo/vajraa_navigator.py`

### Features:
- ✅ Everything from Clean UI
- ✅ **GPS Navigation Panel** with waypoint tracking
- ✅ **Real waypoints** with coordinates
- ✅ **Progress bar** showing mission completion
- ✅ **Flight data panel** (FPS, altitude, speed, objects)
- ✅ Waypoint advancement

### Best For:
- **Smart India Hackathon demo**
- **Showing complete autonomous system**
- **GPS navigation demonstration**

### Run:
```bash
python demo/vajraa_navigator.py
```

### Controls:
- `Q` - Quit
- `N` - Next Waypoint
- `R` - Reset Navigation
- `B` - Toggle Boxes
- `S` - Toggle Stats
- `V` - Toggle Nav Panel

### Pre-loaded Waypoints:
1. **Home:** 28.6139°N, 77.2090°E @ 50m (New Delhi)
2. **WP1:** 28.6239°N, 77.2190°E @ 60m (~1.4km NE)
3. **WP2:** 28.6339°N, 77.2290°E @ 70m (~1.4km NE)

---

## 3. **VAJRAA Complete** 
**File:** `demo/vajraa_complete.py`

### Features:
- ✅ Multi-object detection
- ✅ Path planning visualization
- ✅ Obstacle danger zones (red circles)
- ✅ Drone position and target markers
- ✅ Planned avoidance path (green line)

### Best For:
- **Path planning visualization**
- **Showing avoidance algorithms**
- **Technical demonstrations**

### Run:
```bash
python demo/vajraa_complete.py
```

---

## 4. **VAJRAA Autonomous**
**File:** `demo/vajraa_autonomous.py`

### Features:
- ✅ Uses YOUR custom 13-class trained model
- ✅ Specific avoidance strategies per obstacle
- ✅ Altitude change visualization
- ✅ Flight telemetry
- ✅ Action alerts (CLIMB, TURN, AVOID)

### Best For:
- **Using your trained model**
- **Custom obstacle classes**
- **Specific avoidance behaviors**

### Run:
```bash
python demo/vajraa_autonomous.py
```

### Note:
Requires your trained model at `models/yolov8n_classifier.pt`

---

## 🏆 Recommended for Smart India Hackathon

### **Option 1: VAJRAA Navigator** (Best Choice)
Shows complete system with GPS navigation + detection

```bash
python demo/vajraa_navigator.py
```

**Why:**
- Professional UI
- Shows GPS waypoint navigation
- Real-time detection
- Clean and impressive

### **Option 2: VAJRAA Clean**
For simpler detection-only demo

```bash
python demo/vajraa_clean.py
```

---

## 📊 Comparison

| Feature | Clean | Navigator | Complete | Autonomous |
|---------|-------|-----------|----------|------------|
| Detection Boxes | ✅ | ✅ | ✅ | ❌* |
| Clean UI | ✅ | ✅ | ⚠️ | ⚠️ |
| GPS Navigation | ❌ | ✅ | ❌ | ❌ |
| Path Planning | Basic | Basic | Advanced | ❌ |
| People Counting | ✅ | ✅ | ✅ | ❌ |
| Waypoint Tracking | ❌ | ✅ | ❌ | ❌ |
| Custom Model | ❌ | ❌ | ❌ | ✅ |
| Avoidance Actions | ❌ | ❌ | Medium | ✅ |

*Autonomous uses classification, not detection (one object at a time)

---

## 🎮 Common Controls

All demos support:
- `Q` - Quit
- `S` - Save screenshot (some demos)

---

## 💡 Quick Test

Want to test all features quickly?

```bash
# Clean UI (30 seconds)
python demo/vajraa_clean.py

# Press Q after testing, then run:

# Navigator with GPS (full demo)
python demo/vajraa_navigator.py
```

---

## 🚀 For Presentation

### Setup:
1. **Before demo:** Test webcam and lighting
2. **Position camera:** Point at people/chairs/objects
3. **Start navigator:** `python demo/vajraa_navigator.py`

### During Demo:
1. Show automatic detection (people, furniture, vehicles)
2. Press `N` to advance through waypoints
3. Show progress bar moving
4. Toggle panels with `B`, `S`, `V` to show features
5. Highlight real-time FPS and object counts

### Talking Points:
- "Real-time detection at X FPS"
- "GPS waypoint navigation with coordinates"
- "Detects and counts people and obstacles"
- "Professional UI for drone operations"
- "Ready for autonomous missions"

---

## ⚙️ System Requirements

- **Webcam:** Required
- **Python:** 3.8+
- **Dependencies:** ultralytics, opencv-python, numpy
- **Model:** Auto-downloads YOLOv8n (~6MB)

---

## 🎯 Best Practices

1. **Good lighting** - Improves detection accuracy
2. **Clear background** - Reduces false detections
3. **Multiple objects** - Shows counting capability
4. **Move camera** - Demonstrates real-time processing
5. **Toggle features** - Shows interactivity

---

**Created for Smart India Hackathon 2025**
**VAJRAA - Vision AI Joint Real-time Autonomous Aviation**

Good luck! 🏆
