# Trained Models Directory

This directory contains all trained obstacle detection models for drone navigation.

---

## 📁 Available Models

### 1. **obstacle_classifier_v3.pt** (LATEST - RECOMMENDED)
- **Type**: YOLOv8n Classification Model
- **Classes**: 14 obstacle types
- **Trained**: December 2025
- **Training Epochs**: 50
- **Dataset**: Custom drone obstacles dataset

**Detects**:
- 🌳 tree
- 🌿 plant
- 🌲 forest
- 🚗 vehicle
- 🗑️ garbage_bin
- ⛰️ mountains
- ⚠️ obstacle (generic)
- 🪑 chair
- 🪜 stairs
- 🕳️ pothole
- 🚪 door
- 🚧 fence
- 🪑 table

**Usage**: Automatically loaded by detector as default model

**Performance**: Best accuracy on tree, plant, and forest detection

---

### 2. **obstacle_classifier_v2.pt**
- **Type**: YOLOv8n Classification Model
- **Status**: Previous version
- **Use**: Backup model

---

### 3. **obstacle_classifier_v1.pt**
- **Type**: YOLOv8n Classification Model  
- **Status**: Initial training
- **Use**: Archive/comparison

---

### 4. **yolov8n_classifier.pt**
- **Type**: Base YOLOv8n classifier
- **Use**: Generic classification (not obstacle-specific)

---

### 5. **best.pt** (Deprecated)
- **Status**: Old naming, use obstacle_classifier_v3.pt instead
- **Note**: Will be replaced

---

## 🎯 Model Selection

The detector automatically uses models in this priority:
1. `obstacle_classifier_v3.pt` (Latest trained)
2. `obstacle_classifier_v2.pt` (Fallback)
3. `best.pt` (Legacy)
4. YOLOv8n standard (if no trained model found)

---

## 📊 Training Information

**Dataset Location**: `../dataset/`
**Training Scripts**: `../demo/train_custom_model.py`
**Training Runs**: `../runs/classify/`

---

## 🔄 Updating Models

To retrain and update:
```bash
cd demo
python train_custom_model.py
# After training completes:
copy ..\runs\classify\custom_obstacle_detector\weights\best.pt ..\trained_models\obstacle_classifier_v3.pt
```

---

## 📝 Model Naming Convention

- `obstacle_classifier_vX.pt` - Classification models (identify whole scene)
- `obstacle_detector_vX.pt` - Detection models (find individual objects with boxes)
- Version numbers increment with each training session

---

## 💡 Tips

- Use **v3** for best plant/tree detection
- Models are ~3-10 MB each
- Classification models classify entire image
- For object detection (multiple boxes), train a detection model instead

---

Last Updated: December 11, 2025
