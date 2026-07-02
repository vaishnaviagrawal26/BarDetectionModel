import streamlit as st
import os
import pandas as pd
import json
import numpy as np
from PIL import Image
import io

from detector import DetectionEngine, YOLO_AVAILABLE
from geometry import analyze_geometry, snap_points_to_edges
from visualizer import draw_annotations

# Set page config for wide layout and custom title
st.set_page_config(
    page_title="Precision Hinge Bar Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Dark Theme CSS Injection
st.markdown("""
<style>
    /* Dark Theme Core Styles */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* Header Gradient styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    
    /* Metric Cards */
    .metrics-container {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 1.25rem;
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #4f46e5;
    }
    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 0.4rem;
        color: #ffffff;
    }
    .metric-ratio-val {
        color: #f43f5e; /* Highlight ratio with rose color */
    }
    .metric-unit {
        font-size: 0.95rem;
        color: #64748b;
        margin-left: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<div class="main-header">Hinge Bar Geometry Analyzer</div>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ System Configuration")

script_dir = os.path.dirname(os.path.abspath(__file__))
user_home = os.path.expanduser("~")
model_candidates = [
    os.path.join(script_dir, "best.pt"),
    os.path.join(script_dir, "runs", "pose", "runs", "pose", "train", "weights", "best.pt"),
    os.path.join(user_home, "runs", "pose", "runs", "pose", "train", "best.pt"),
]

default_model_path = None
for candidate in model_candidates:
    if os.path.exists(candidate):
        default_model_path = candidate
        break

if default_model_path is None:
    default_model_path = os.path.join(script_dir, "best.pt")


yolo_model_path = st.sidebar.text_input(
    "YOLO Model Path (.pt)",
    value=default_model_path
)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

if not YOLO_AVAILABLE:
    st.sidebar.warning("⚠️ `ultralytics` package not detected. Please install it to run local inference.")

# Accuracy Snapping
st.sidebar.markdown("### 🎯 Accuracy snapping")
enable_snapping = st.sidebar.checkbox("Enable Local Edge Snapping", value=True)
snap_window = st.sidebar.slider("Snapping Window (px)", min_value=5, max_value=50, value=25)

# Calibration Configuration
st.sidebar.markdown("### 📏 Calibration Scale")
use_calibration = st.sidebar.checkbox("Convert Pixels to Millimeters", value=False)
use_lock_reference = st.sidebar.checkbox("Use fixed lock width as reference scale", value=True)
lock_reference_width_cm = st.sidebar.number_input(
    "Fixed Lock Width (cm)",
    min_value=1.0,
    value=12.0,
    step=0.5
)

if use_calibration:
    physical_height = st.sidebar.number_input(
        "Physical Height of Hinge Bars (mm)",
        min_value=1.0,
        value=150.0,
        step=1.0
    )
    st.sidebar.info("The average height of the detected bars in pixels will be calibrated to this physical value.")

if use_lock_reference:
    st.sidebar.info("The detected lock width is treated as a fixed 12 cm reference for distance conversion.")

# Upload file
uploaded_file = st.file_uploader(
    "Upload a Lock Image for Analysis",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # Read the image
    image_bytes = uploaded_file.read()
    image = Image.open(io.BytesIO(image_bytes))

    try:
        # Verify model file
        if not os.path.exists(yolo_model_path):
            st.error(f"Could not find local model file at `{yolo_model_path}`. Please verify the filename in the sidebar.")
            st.stop()

        # Save uploaded file temporarily
        temp_path = "temp_uploaded_img.jpg"
        image.save(temp_path)

        # ── Detection (two-stage, lock bbox optional) ─────────────────
        with st.status("🔍 Analyzing image...", expanded=False) as det_status:
            engine = DetectionEngine()
            detection = engine.detect_with_crop_refinement(
                temp_path, yolo_model_path, conf_threshold
            )
            if detection["lock_found"]:
                bbox = detection["smart_lock_bbox"]
                det_status.update(
                    label=f"✅ Lock located → bar keypoints extracted from cropped region",
                    state="complete"
                )
            else:
                det_status.update(
                    label="⚠️ Lock bbox not found — bar keypoints extracted from full image",
                    state="complete"
                )

        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        # Apply local edge snapping if enabled
        if enable_snapping:
            import numpy as np
            image_np = np.array(image)
            snapped = snap_points_to_edges([
                detection["left_bar_top"],
                detection["left_bar_bottom"],
                detection["right_bar_top"],
                detection["right_bar_bottom"]
            ], image_np, search_window=snap_window)

            detection["left_bar_top"]    = snapped[0]
            detection["left_bar_bottom"] = snapped[1]
            detection["right_bar_top"]   = snapped[2]
            detection["right_bar_bottom"] = snapped[3]

        # Geometry Engine calculations
        geometry = analyze_geometry(
            detection["left_bar_top"],
            detection["left_bar_bottom"],
            detection["right_bar_top"],
            detection["right_bar_bottom"]
        )

        # Handle calibration scaling or lock reference scaling
        pixel_to_unit = 1.0
        unit_label = "px"
        lock_width_px = None
        # print(detection)
        # exit(0)
        if detection.get("lock_top_left") is not None and detection.get("lock_top_right") is not None:
            p_tl = np.array(detection["lock_top_left"], dtype=np.float64)
            p_tr = np.array(detection["lock_top_right"], dtype=np.float64)
            p_bl = np.array(detection["lock_bottom_left"], dtype=np.float64)
            p_br = np.array(detection["lock_bottom_right"], dtype=np.float64)
            top_width = np.linalg.norm(p_tr - p_tl)
            bottom_width = np.linalg.norm(p_br - p_bl)
            lock_width_px = float((top_width + bottom_width) / 2.0)
            geometry["lock_width_px"] = lock_width_px
        elif detection["smart_lock_bbox"] is not None:
            lock_xmin, lock_ymin, lock_xmax, lock_ymax = detection["smart_lock_bbox"]
            lock_width_px = abs(lock_xmax - lock_xmin)
            geometry["lock_width_px"] = float(lock_width_px)

        if use_lock_reference and lock_width_px is not None and lock_width_px > 0:
            pixel_to_unit = lock_reference_width_cm / lock_width_px
            unit_label = "cm"
        elif use_calibration:
            avg_height_pixels = geometry["avg_height"]
            if avg_height_pixels > 0:
                pixel_to_unit = physical_height / avg_height_pixels
                unit_label = "mm"

        # Generate clean visual overlay (blue bbox for lock, bars, keypoints)
        annotated_image = draw_annotations(image, detection, geometry)

        # Display main layout side-by-side
        col_img, col_metrics = st.columns([7, 5])

        with col_img:
            st.markdown("### 🖼️ Annotated Vector Overlay")
            st.image(annotated_image, use_container_width=True)

        with col_metrics:
            st.markdown("### 📊 Calculated Metrics")

            # Map metrics to selected units
            d_val    = geometry["perp_distance"] * pixel_to_unit
            hl_val   = geometry["left_height"]   * pixel_to_unit
            hr_val   = geometry["right_height"]  * pixel_to_unit
            havg_val = geometry["avg_height"]    * pixel_to_unit
            lock_width_val = None
            lock_ratio = None
            lock_ratio_inverse = None
            lock_display = "N/A"
            lock_ratio_str = "N/A"
            lock_ratio_inverse_str = "N/A"

            if lock_width_px is not None and lock_width_px > 0 and geometry["perp_distance"] > 0:
                lock_width_val = lock_width_px * pixel_to_unit
                lock_ratio = lock_width_val / d_val if d_val > 0 else 0.0
                lock_ratio_inverse = d_val / lock_width_val if lock_width_val > 0 else 0.0
                lock_display = f"{lock_width_val:.2f} {unit_label}"
                lock_ratio_str = f"{lock_ratio:.4f}"
                lock_ratio_inverse_str = f"{lock_ratio_inverse:.4f}"

            st.markdown(f"""
            <div class="metrics-container">
                <div class="metric-card">
                    <div class="metric-label">Perpendicular Distance (D)</div>
                    <div class="metric-value">{d_val:.2f}<span class="metric-unit">{unit_label}</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Lock Width</div>
                    <div class="metric-value">{lock_display}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Lock Width / D</div>
                    <div class="metric-value metric-ratio-val">{lock_ratio_str}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">D / Lock Width</div>
                    <div class="metric-value metric-ratio-val">{lock_ratio_inverse_str}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Average Height (H)</div>
                    <div class="metric-value">{havg_val:.2f}<span class="metric-unit">{unit_label}</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Bar Tilt Angle</div>
                    <div class="metric-value">{geometry['avg_angle']:.2f}°</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error during detection or measurement: {e}")

else:
    # Beautiful empty state dashboard
    st.markdown("""
    <div style="background-color: #111827; border: 1px dashed #1f2937; border-radius: 12px; padding: 4rem 2rem; text-align: center; margin-top: 1.5rem;">
        <span style="font-size: 3.5rem;">📷</span>
        <h3 style="color: #ffffff; margin-top: 1.25rem; font-weight: 700;">Ready for Image Input</h3>
        <p style="color: #94a3b8; max-width: 500px; margin: 0.5rem auto 0 auto; font-size: 0.95rem; line-height: 1.5;">
            Upload or drag-and-drop a photograph of your smart lock hinge bars. The custom local YOLOv8 model will analyze the image and output geometric calculations instantly.
        </p>
    </div>
    """, unsafe_allow_html=True)
