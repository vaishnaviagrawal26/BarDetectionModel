import streamlit as st
import os
import numpy as np
from PIL import Image
import io

from detector import DetectionEngine, YOLO_AVAILABLE
from geometry import analyze_full_geometry, snap_points_to_edges, WHITE_BOX_WIDTH_CM, NORMAL_RATIO_THRESHOLD
from visualizer import draw_annotations

# Set page config for wide layout and custom title
st.set_page_config(
    page_title="Lock Tamper Detector — 8-Point Analysis",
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
    .metric-unit {
        font-size: 0.95rem;
        color: #64748b;
        margin-left: 0.25rem;
    }

    /* Tamper Status Badges */
    .status-banner {
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
        text-align: center;
        font-weight: 700;
        font-size: 1.3rem;
        letter-spacing: 0.05em;
    }
    .status-normal {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15), rgba(34, 197, 94, 0.05));
        border: 2px solid rgba(34, 197, 94, 0.6);
        color: #22c55e;
    }
    .status-tampered {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(239, 68, 68, 0.05));
        border: 2px solid rgba(239, 68, 68, 0.7);
        color: #ef4444;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.3); }
        50% { box-shadow: 0 0 20px 5px rgba(239, 68, 68, 0.15); }
    }

    /* Full-width status card */
    .status-card-full {
        grid-column: 1 / -1;
    }

    /* Ratio highlight colours */
    .ratio-normal { color: #22c55e; }
    .ratio-tampered { color: #ef4444; }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<div class="main-header">🔒 Lock Tamper Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">8-point keypoint analysis · White box calibration (12 cm) · Ratio-based tamper detection</div>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.markdown("### ⚙️ System Configuration")

yolo_model_path = st.sidebar.text_input(
    "YOLO Model Path (.pt)",
    value="best.pt"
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
st.sidebar.markdown("### 🎯 Accuracy Snapping")
enable_snapping = st.sidebar.checkbox("Enable Local Edge Snapping", value=True)
snap_window = st.sidebar.slider("Snapping Window (px)", min_value=5, max_value=50, value=25)

# Tamper threshold override
st.sidebar.markdown("### 🚨 Tamper Detection")
tamper_threshold = st.sidebar.number_input(
    "Tamper Ratio Threshold",
    min_value=1.0,
    max_value=20.0,
    value=float(NORMAL_RATIO_THRESHOLD),
    step=0.1,
    help="Ratio = WhiteBoxWidth / BarDistance. If ratio < this value, lock is flagged as TAMPERED."
)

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

        # ── Detection (two-stage: crop → detect 8 keypoints → uncrop) ──
        with st.status("🔍 Analyzing image…", expanded=False) as det_status:
            engine = DetectionEngine()
            detection = engine.detect_with_crop_refinement(
                temp_path, yolo_model_path, conf_threshold
            )
            if detection["lock_found"]:
                det_status.update(
                    label="✅ Lock located → 8 keypoints extracted from cropped region",
                    state="complete"
                )
            else:
                det_status.update(
                    label="⚠️ Lock bbox not found — 8 keypoints extracted from full image",
                    state="complete"
                )

        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        # Apply local edge snapping if enabled (all 8 keypoints)
        if enable_snapping:
            image_np = np.array(image)
            snapped = snap_points_to_edges([
                detection["left_bar_top"],
                detection["left_bar_bottom"],
                detection["right_bar_top"],
                detection["right_bar_bottom"],
                detection["wbox_tl"],
                detection["wbox_tr"],
                detection["wbox_bl"],
                detection["wbox_br"],
            ], image_np, search_window=snap_window)

            detection["left_bar_top"]    = snapped[0]
            detection["left_bar_bottom"] = snapped[1]
            detection["right_bar_top"]   = snapped[2]
            detection["right_bar_bottom"] = snapped[3]
            detection["wbox_tl"]         = snapped[4]
            detection["wbox_tr"]         = snapped[5]
            detection["wbox_bl"]         = snapped[6]
            detection["wbox_br"]         = snapped[7]

        # ── Full Geometry Analysis (8-point, tamper ratio) ────────────
        geometry = analyze_full_geometry(
            detection["left_bar_top"],
            detection["left_bar_bottom"],
            detection["right_bar_top"],
            detection["right_bar_bottom"],
            detection["wbox_tl"],
            detection["wbox_tr"],
            detection["wbox_bl"],
            detection["wbox_br"],
        )

        # Override tamper decision with user-configurable threshold
        geometry["is_tampered"] = geometry["tamper_ratio"] < tamper_threshold
        geometry["tamper_status"] = "TAMPERED" if geometry["is_tampered"] else "NORMAL"

        # ── Visual Overlay (full uncropped image) ─────────────────────
        annotated_image = draw_annotations(image, detection, geometry)

        # ── Tamper Status Banner ──────────────────────────────────────
        if geometry["is_tampered"]:
            st.markdown(
                '<div class="status-banner status-tampered">'
                '🚨 LOCK TAMPERED — Bars have been pushed apart! Ratio below threshold.'
                '</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="status-banner status-normal">'
                '✅ LOCK NORMAL — Bar distance within expected range.'
                '</div>',
                unsafe_allow_html=True
            )

        # ── Display: side-by-side layout ──────────────────────────────
        col_img, col_metrics = st.columns([7, 5])

        with col_img:
            st.markdown("### 🖼️ Annotated Analysis (Uncropped)")
            st.image(annotated_image, use_container_width=True)

        with col_metrics:
            st.markdown("### 📊 Tamper Detection Metrics")

            ratio_class = "ratio-tampered" if geometry["is_tampered"] else "ratio-normal"
            status_emoji = "🚨" if geometry["is_tampered"] else "✅"

            st.markdown(f"""
            <div class="metrics-container">
                <div class="metric-card status-card-full">
                    <div class="metric-label">Tamper Ratio (W / D)</div>
                    <div class="metric-value {ratio_class}">{geometry['tamper_ratio']:.3f}<span class="metric-unit">expected ≈ {tamper_threshold}</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">White Box Width (W)</div>
                    <div class="metric-value">{geometry['wbox_width_px']:.1f}<span class="metric-unit">px</span> · {WHITE_BOX_WIDTH_CM}<span class="metric-unit">cm</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Bar Distance (D)</div>
                    <div class="metric-value">{geometry['bar_distance_px']:.1f}<span class="metric-unit">px</span> · {geometry['bar_distance_cm']:.2f}<span class="metric-unit">cm</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Left Bar Height</div>
                    <div class="metric-value">{geometry['bar_metrics']['left_height']:.1f}<span class="metric-unit">px</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Right Bar Height</div>
                    <div class="metric-value">{geometry['bar_metrics']['right_height']:.1f}<span class="metric-unit">px</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Bar Tilt Angle</div>
                    <div class="metric-value">{geometry['bar_metrics']['avg_angle']:.2f}°</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Status {status_emoji}</div>
                    <div class="metric-value {ratio_class}">{geometry['tamper_status']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Expandable keypoint confidence details
            with st.expander("🔑 Keypoint Confidence Details"):
                kpt_labels = [
                    "Left Bar Top", "Left Bar Bottom",
                    "Right Bar Top", "Right Bar Bottom",
                    "White Box TL", "White Box TR",
                    "White Box BL", "White Box BR"
                ]
                confs = detection["keypoint_confidences"]
                for i, (label, conf) in enumerate(zip(kpt_labels, confs)):
                    bar_color = "#22c55e" if conf >= 0.5 else ("#eab308" if conf >= 0.3 else "#ef4444")
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;padding:4px 0;">'
                        f'<span style="color:#94a3b8;">{label}</span>'
                        f'<span style="color:{bar_color};font-weight:700;">{conf:.3f}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

    except Exception as e:
        st.error(f"Error during detection or measurement: {e}")

else:
    # Beautiful empty state dashboard
    st.markdown("""
    <div style="background-color: #111827; border: 1px dashed #1f2937; border-radius: 12px; padding: 4rem 2rem; text-align: center; margin-top: 1.5rem;">
        <span style="font-size: 3.5rem;">📷</span>
        <h3 style="color: #ffffff; margin-top: 1.25rem; font-weight: 700;">Ready for Lock Image</h3>
        <p style="color: #94a3b8; max-width: 550px; margin: 0.5rem auto 0 auto; font-size: 0.95rem; line-height: 1.6;">
            Upload a photograph of your smart lock assembly. The system will detect <strong>8 keypoints</strong>
            (2 per bar + 4 white box corners), calculate the <strong>width-to-distance ratio</strong>,
            and determine whether the lock has been <strong>tampered with</strong>.
        </p>
        <div style="margin-top: 1.5rem; display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap;">
            <div style="text-align: center;">
                <span style="font-size: 1.5rem;">📐</span>
                <p style="color: #64748b; font-size: 0.8rem; margin-top: 0.25rem;">8-Point Detection</p>
            </div>
            <div style="text-align: center;">
                <span style="font-size: 1.5rem;">📏</span>
                <p style="color: #64748b; font-size: 0.8rem; margin-top: 0.25rem;">12 cm Calibration</p>
            </div>
            <div style="text-align: center;">
                <span style="font-size: 1.5rem;">🚨</span>
                <p style="color: #64748b; font-size: 0.8rem; margin-top: 0.25rem;">Tamper Detection</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
