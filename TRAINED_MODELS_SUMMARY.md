# VAJRAA - Trained Models Summary

## 📦 Your Trained Models

### 1. **Custom 13-Class Obstacle Classifier**
**Location:** `models/yolov8n_classifier.pt`

**Training Details:**
- **Model Type:** YOLOv8n Classification
- **Classes:** 13 obstacle types
- **Test Accuracy:** 100% on test dataset

**13 Classes:**
1. chair
2. door
3. fence
4. garbage_bin
5. obstacle
6. plant
7. pothole
8. stairs
9. table
10. vehicle
11. **tree** (aerial)
12. **forest** (aerial)
13. **mountains** (aerial)

**Category Breakdown:**
- **Ground Obstacles (10):** chair, door, fence, garbage_bin, obstacle, plant, pothole, stairs, table, vehicle
- **Aerial Obstacles (3):** tree, forest, mountains

**Training Results:**
- Trained for multiple epochs
- Achieved 100% accuracy on test set
- Ready for deployment

**Usage:**
```python
from ultralytics import YOLO
model = YOLO('models/yolov8n_classifier.pt')
results = model.predict(image)
```

**Used in:**
- `demo/vajraa_autonomous.py` - Full autonomous system with custom avoidance

---

### 2. **Training Runs Available**

**Run 1: `runs/classify/drone_obstacles`**
- Initial training run
- Best weights: `runs/classify/drone_obstacles/weights/best.pt`

**Run 2: `runs/classify/drone_obstacles2`**
- Second training iteration
- Best weights: `runs/classify/drone_obstacles2/weights/best.pt`
- Results CSV available: `runs/classify/drone_obstacles2/results.csv`

---

## 🎯 Pre-trained YOLOv8 Model (Used in Demos)

**Model:** YOLOv8n Detection (auto-downloaded)
**Location:** Auto-downloaded when running demos
**Classes:** 80 COCO classes (person, car, chair, bottle, etc.)
**Type:** Object Detection (bounding boxes)

**Used in:**
- `demo/vajraa_clean.py`
- `demo/vajraa_complete.py`
- `demo/vajraa_enhanced.py`
- `demo/vajraa_navigator.py`
- `demo/vajraa_pro_camera.py` ⭐ **CURRENT**

---

## 📁 Model Organization

### `trained_models/` folder
Created to store all your trained models in one place:
- Contains copies of your best trained models
- Organized for easy access

### `models/` folder
Active models used by the system:
- `yolov8n_classifier.pt` - Your custom 13-class model

### `runs/classify/` folder
Training outputs and checkpoints:
- Each training run creates a new folder
- Contains `weights/best.pt` and `weights/last.pt`
- Results and metrics stored here

---

## 🔄 Which Model Does What?

| Demo File | Model Used | Type | Classes |
|-----------|------------|------|---------|
| vajraa_pro_camera.py ⭐ | YOLOv8n (pretrained) | Detection | 80 COCO |
| vajraa_enhanced.py | YOLOv8n (pretrained) | Detection | 80 COCO |
| vajraa_navigator.py | YOLOv8n (pretrained) | Detection | 80 COCO |
| vajraa_complete.py | YOLOv8n (pretrained) | Detection | 80 COCO |
| vajraa_clean.py | YOLOv8n (pretrained) | Detection | 80 COCO |
| vajraa_autonomous.py | **Your custom** | Classifier | 13 obstacles |

---

## 🎯 Model Comparison

### Custom Classifier (13-Class)
**Pros:**
- ✅ Trained specifically on YOUR obstacles
- ✅ 100% accuracy on your test data
- ✅ Includes aerial obstacles (tree, forest, mountains)
- ✅ Specific avoidance strategies per obstacle

**Cons:**
- ❌ Classifies ONE object per frame
- ❌ No bounding boxes
- ❌ Can't detect multiple objects simultaneously

**Best for:**
- Single focused object detection
- Specific obstacle avoidance
- When you need aerial obstacle detection

### Pretrained YOLOv8n Detection
**Pros:**
- ✅ Detects MULTIPLE objects per frame
- ✅ Bounding boxes around each object
- ✅ 80 different object types
- ✅ Works well on common objects (person, car, chair)

**Cons:**
- ❌ Not trained on your specific data
- ❌ No aerial obstacles (tree, forest, mountains)
- ❌ May have some misidentifications

**Best for:**
- Real-time multi-object detection
- General obstacle avoidance
- Professional drone camera view

---

## 🚀 Recommended for Hackathon

**For Demo/Presentation:**
Use **`vajraa_pro_camera.py`** with YOLOv8n pretrained model
- Professional military-style HUD
- Multi-object detection with boxes
- AUTO/MANUAL mode
- GPS navigation
- Flight controller integration

**For Custom Obstacle Testing:**
Use **`vajraa_autonomous.py`** with your custom classifier
- Shows your training work
- 100% accuracy achievement
- Aerial obstacle detection
- Custom avoidance strategies

**Best Approach:** Demo both!
1. Start with `vajraa_pro_camera.py` - Show professional system
2. Then show `vajraa_autonomous.py` - Highlight your custom training

---

## 📝 Training Your Model Further

To improve or retrain your custom model:

```bash
# Add more images to dataset/train/ and dataset/test/
# Organize by class folders

# Then run training
python training/train_classifier.py
```

**Current dataset status:**
- ✅ Ground obstacles: Well-trained
- ⚠️ Aerial obstacles: Need more images (see AERIAL_DATASET_GUIDE.md)

---

## 🎓 Key Achievement

**You successfully trained a custom YOLOv8 classification model with:**
- 13 specialized obstacle classes
- 100% test accuracy
- Both ground and aerial obstacle detection
- Ready for autonomous drone deployment

**This demonstrates:**
- Machine learning model training
- Dataset preparation and organization
- Model validation and testing
- Real-world application development

Perfect for your Smart India Hackathon presentation! 🏆

---

**Created:** December 2025
**Project:** VAJRAA Autonomous Drone Navigation System
