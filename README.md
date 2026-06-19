# Hinge Bar Geometry Analyzer

A professional, local-first computer vision application powered by **YOLOv8-Pose** and **Streamlit** to detect parallel metal hinge bars on smart lock devices, extract their keypoints, and compute precise geometric metrics (perpendicular distance, bar heights, tilt angles, and relative ratios) under arbitrary camera perspectives.

---

## 🚀 Key Features

* **Custom YOLOv8-Pose Detection**: Leverages a local convolutional neural network for zero-cloud latency keypoint extraction.
* **Precision Edge Snapping**: Employs localized OpenCV Canny Edge processing to snap coordinates onto exact metallic boundaries.
* **Ratio-invariant Metrics**: Computes the perpendicular distance ($D$) to average bar height ($H$) ratio ($D/H$), which remains invariant regardless of the camera's perspective angle.
* **Built-in Offline Annotator**: Features an interactive OpenCV mouse-click labeler (`local_labeler.py`) to bypass third-party cloud annotation platforms (like Roboflow).
* **Millimeter Calibration**: Supports physical metric calibration (converts pixels to millimeters) based on known hardware measurements.

---

## 📂 Project Directory Structure

```text
BarDetection/
│
├── app.py                # Main Streamlit web application dashboard (UI & Frontend)
├── detector.py           # Local YOLOv8-Pose inference runner (Backend Engine)
├── geometry.py           # Geometric engine (Perpendicular math, angles, edge snapping)
├── visualizer.py         # Visual rendering helper (Draws vector overlays, labels, lines)
│
├── local_labeler.py      # Offline mouse callback tool to annotate raw training images
├── train.py              # YOLOv8-Pose custom transfer learning training script
│
├── requirements.txt      # Python package dependencies
├── best.pt               # Trained local model weights file (copied from runs/)
│
├── raw_images/           # Place raw lock photos here for annotation
└── dataset/              # Folder created by local_labeler containing train/val splits
```

---

## ⚙️ Installation & Setup

1. **Clone or navigate** to the project directory:
   ```bash
   cd BarDetection
   ```

2. **Install dependencies** (recommended in a Python virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

---

## 🛠️ Step-by-Step Workflow

### 1. Annotate Raw Images Locally
To custom train the model to recognize your specific hardware setup:
* Copy 20–50 photos of your lock assembly from various angles into the `raw_images/` folder.
* Launch the local interactive annotator:
  ```bash
  python local_labeler.py
  ```
* **Instructions for each image window:**
  * Click the 4 endpoints in sequence:
    1. **Click 1:** Top end of Left Bar
    2. **Click 2:** Bottom end of Left Bar
    3. **Click 3:** Top end of Right Bar
    4. **Click 4:** Bottom end of Right Bar
  * Press **`r`** to reset clicks on the current image.
  * Press **`s`** to skip an image.
  * Press **`q`** to quit the labeling application.
  * Once all 4 keypoints are clicked, press **any other key** (e.g., Space or Enter) to save and load the next image.

### 2. Train the Model
Train the neural network locally on your newly labeled dataset:
```bash
python train.py
```
* The script trains a YOLOv8-Pose model for 100 epochs.
* Once training completes, find the best weights file at `runs/pose/train/weights/best.pt`.
* Copy `best.pt` into the main `BarDetection` directory.

### 3. Launch the Web Interface
Run the Streamlit application to begin analyzing images:
```bash
python -m streamlit run app.py
```
* Upload any smart lock image.
* Enable **Local Edge Snapping** in the sidebar to clean up point placements.
* Toggle **Convert Pixels to Millimeters** to enter the physical dimensions of the bar and receive physical measurements instantly.
