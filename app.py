import streamlit as st
import cv2
import numpy as np
import os
import math
try:
    from ultralytics import YOLO
except ImportError:
    st.error("Please install ultralytics: pip install ultralytics")

st.set_page_config(page_title="Hinge Bar Geometry Analyzer", layout="wide")

st.markdown("""
<style>
    .metric-card {
        background-color: #1E2130;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-title {
        color: #A0AEC0;
        font-size: 0.8rem;
        font-weight: bold;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .metric-value {
        color: #FFFFFF;
        font-size: 1.8rem;
        font-weight: bold;
    }
    .metric-unit {
        color: #A0AEC0;
        font-size: 1rem;
    }
    .highlight-red { color: #FF4B4B; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("⚙️ System Configuration")
# default_model = "best.pt"
default_model = "runs/detect/bar_detector-3/weights/best.pt"
model_path = st.sidebar.text_input("YOLO Model Path (.pt)", default_model)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.01)

st.sidebar.markdown("### 📏 Calibration Scale")
convert_to_cm = st.sidebar.checkbox("Convert Pixels to Centimeters", value=True)

st.title("Hinge Bar Geometry Analyzer")
st.markdown("Upload a Lock Image for Analysis")

uploaded_file = st.file_uploader("Drag and drop file here", type=['png', 'jpg', 'jpeg'])

def run_inference(image, model_path, conf):
    model = YOLO(model_path)
    results = model(image, conf=conf)[0]
    
    lock_data = None
    bar_data = []
    
    is_obb = hasattr(results, 'obb') and results.obb is not None
    
    if is_obb:
        if results.obb.cls is not None:
            for i in range(len(results.obb.cls)):
                cls_id = int(results.obb.cls[i])
                pts = results.obb.xyxyxyxy[i].cpu().numpy().astype(int)
                if cls_id == 0:
                    lock_data = pts
                elif cls_id == 1:
                    bar_data.append(pts)
        bar_data = sorted(bar_data, key=lambda pts: np.mean(pts[:, 0]))
    else:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            coords = box.xyxy[0].cpu().numpy().astype(int)
            if cls_id == 0:
                lock_data = coords
            elif cls_id == 1:
                bar_data.append(coords)
        bar_data = sorted(bar_data, key=lambda b: b[0])
            
    return lock_data, bar_data, is_obb

def render_metric_card(title, value, unit="", highlight=False):
    val_class = "highlight-red" if highlight else ""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div>
            <span class="metric-value {val_class}">{value}</span>
            <span class="metric-unit">{unit}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
    else:
        with st.spinner("Analyzing image..."):
            lock_data, bar_data, is_obb = run_inference(img_rgb, model_path, conf_threshold)
            
        img_copy = img_rgb.copy()
        
        # 1. Draw Lock if detected
        lock_width_px = 0
        if lock_data is not None:
            if is_obb:
                cv2.polylines(img_copy, [lock_data], True, (255, 0, 0), 3)
                cv2.putText(img_copy, "Lock", (lock_data[0][0], lock_data[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                lock_width_px = np.max(lock_data[:, 0]) - np.min(lock_data[:, 0])
            else:
                cv2.rectangle(img_copy, (lock_data[0], lock_data[1]), (lock_data[2], lock_data[3]), (255, 0, 0), 3)
                cv2.putText(img_copy, "Lock", (lock_data[0], lock_data[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                lock_width_px = lock_data[2] - lock_data[0]
            st.success("✅ Lock detected successfully.")
        else:
            st.warning("⚠️ Lock not detected at this confidence level.")
        
        # 2. Draw all detected Bars
        bar_lines = []
        for i, bar in enumerate(bar_data):
            if is_obb:
                dists = [np.linalg.norm(bar[j] - bar[(j+1)%4]) for j in range(4)]
                idx = np.argmin(dists)
                pt1 = (bar[idx] + bar[(idx+1)%4]) // 2
                pt2 = (bar[(idx+2)%4] + bar[(idx+3)%4]) // 2
                bar_lines.append((pt1, pt2))
                cv2.line(img_copy, tuple(pt1), tuple(pt2), (0, 255, 0), 3)
                cv2.putText(img_copy, "Bar", (pt1[0], pt1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.rectangle(img_copy, (bar[0], bar[1]), (bar[2], bar[3]), (0, 255, 0), 3)
                cv2.putText(img_copy, "Bar", (bar[0], bar[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
        if len(bar_data) > 0:
            st.success(f"✅ {len(bar_data)} Bars detected.")
        else:
            st.warning("⚠️ No Bars detected at this confidence level.")
            
        # 3. Calculate Gap if we have at least 2 bars
        gap_px = 0
        pixels_per_cm = (lock_width_px / 12.0) if lock_width_px > 0 else 1
        
        if len(bar_data) >= 2:
            if is_obb:
                l1_p1, l1_p2 = bar_lines[0]
                l2_p1, l2_p2 = bar_lines[-1]
                mid_l = ( int((l1_p1[0]+l1_p2[0])//2), int((l1_p1[1]+l1_p2[1])//2) )
                mid_r = ( int((l2_p1[0]+l2_p2[0])//2), int((l2_p1[1]+l2_p2[1])//2) )
            else:
                l_bar = bar_data[0]
                r_bar = bar_data[-1]
                mid_l = ((l_bar[0] + l_bar[2]) // 2, (l_bar[1] + l_bar[3]) // 2)
                mid_r = ((r_bar[0] + r_bar[2]) // 2, (r_bar[1] + r_bar[3]) // 2)
            
            cv2.line(img_copy, mid_l, mid_r, (255, 0, 0), 4) # Blue gap line
            gap_px = math.sqrt((mid_l[0] - mid_r[0])**2 + (mid_l[1] - mid_r[1])**2)
            
            if lock_width_px > 0:
                gap_cm = gap_px / pixels_per_cm
                cv2.putText(img_copy, f"{gap_cm:.2f} cm", ((mid_l[0]+mid_r[0])//2 - 20, mid_l[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
            else:
                cv2.putText(img_copy, f"{gap_px:.1f} px", ((mid_l[0]+mid_r[0])//2 - 20, mid_l[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        else:
            if len(bar_data) < 2:
                st.info("ℹ️ Need at least 2 bars to draw the gap line and calculate distance.")
                
        # Layout for overlay and metrics
        col1, col2 = st.columns([1.5, 1])
        with col1:
            st.markdown("### 🖼️ Real Model Output Overlay")
            st.image(img_copy, use_container_width=True)
            
        with col2:
            st.markdown("### 📊 Calculated Metrics")
            
            unit = "cm" if convert_to_cm and lock_width_px > 0 else "px"
            display_gap = (gap_px / pixels_per_cm) if (convert_to_cm and lock_width_px > 0) else gap_px
            display_lock = 12.0 if (convert_to_cm and lock_width_px > 0) else lock_width_px
            
            c1, c2 = st.columns(2)
            with c1: render_metric_card("Bar Gap Distance", f"{display_gap:.2f}", unit, highlight=(gap_px>0))
            with c2: render_metric_card("Lock Width", f"{display_lock:.1f}", unit)
            
            c3, c4 = st.columns(2)
            px_to_cm = pixels_per_cm if (convert_to_cm and lock_width_px>0) else 1
            if is_obb:
                l_width = np.linalg.norm(bar_lines[0][0] - bar_lines[0][1]) / px_to_cm if len(bar_data) > 0 else 0
                r_width = np.linalg.norm(bar_lines[-1][0] - bar_lines[-1][1]) / px_to_cm if len(bar_data) > 1 else 0
            else:
                l_width = (bar_data[0][2] - bar_data[0][0]) / px_to_cm if len(bar_data) > 0 else 0
                r_width = (bar_data[-1][2] - bar_data[-1][0]) / px_to_cm if len(bar_data) > 1 else 0
            
            with c3: render_metric_card("Left Bar Width", f"{l_width:.2f}", unit)
            with c4: render_metric_card("Right Bar Width", f"{r_width:.2f}", unit)
            
            ratio = lock_width_px / gap_px if gap_px > 0 else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Ratio (Lock Width / Bar Gap)</div>
                <div><span class="metric-value">1 : {ratio:.2f}</span></div>
            </div>
            """, unsafe_allow_html=True)
