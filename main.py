import time
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import json
import math
from scipy.spatial import distance
import hashlib
from functools import lru_cache
import pandas as pd

# Assume predict_image is defined in utils.roboflow_api
from utils.roboflow_api import predict_image

# SpeedEstimator class
class SpeedEstimator:
    def __init__(self, pixels_per_meter=10, fps=30, speed_limit=40):
        self.prev_centroids = {}
        self.prev_timestamps = {}
        self.pixels_per_meter = pixels_per_meter
        self.fps = max(fps, 1)  # Prevent division by zero
        self.speed_limit = speed_limit
        self.object_counter = 0
        self.current_id = "Bike_1"  # Force single bike ID

    def get_nearest_id(self, x, y, threshold=50):
        if not self.prev_centroids:  # If no previous centroids, use the current ID
            return self.current_id
        min_dist = float("inf")
        matched_id = None
        for oid, (px, py) in self.prev_centroids.items():
            d = distance.euclidean((x, y), (px, py))
            if d < min_dist and d < threshold:
                min_dist = d
                matched_id = oid
        return matched_id if matched_id else self.current_id  # Return current ID if no match

    def update(self, detections, timestamp):
        if not detections or "predictions" not in detections:
            return []
        speeds = []
        new_centroids = {}
        new_timestamps = {}
        for det in detections.get("predictions", []):
            if det["class"] != "bike":
                continue
            x, y = det["x"], det["y"]
            centroid = (x, y)
            object_id = self.get_nearest_id(x, y)
            if object_id == self.current_id and object_id in self.prev_centroids:
                prev_x, prev_y = self.prev_centroids[object_id]
                prev_time = self.prev_timestamps[object_id]
                time_diff = timestamp - prev_time
                
                if time_diff > 0:  # Ensure non-zero time difference
                    dx = x - prev_x
                    dy = y - prev_y
                    pixel_distance = math.sqrt(dx**2 + dy**2)
                    meters = pixel_distance / self.pixels_per_meter
                    speed_mps = meters / time_diff
                    speed_kmph = speed_mps * 3.6
                    speeds.append({
                        "id": object_id,
                        "speed": round(speed_kmph, 2),
                        "x": int(x),
                        "y": int(y),
                        "violation": speed_kmph > self.speed_limit
                    })
            new_centroids[object_id] = centroid
            new_timestamps[object_id] = timestamp
        self.prev_centroids = new_centroids
        self.prev_timestamps = new_timestamps
        return speeds

# Utility functions
def draw_detections(img, detections, speeds=None, speed_limit=None):
    if not detections or not detections.get('predictions'):
        return img
    for det in detections['predictions']:
        x = int(det['x'] - det['width'] / 2)
        y = int(det['y'] - det['height'] / 2)
        w = int(det['width'])
        h = int(det['height'])
        label = det['class']
        conf = det['confidence']
        if "without_helmet" in label or "no_helmet" in label:
            color = (0, 0, 255)
        elif "with_helmet" in label:
            color = (0, 255, 0)
        elif "license_plate" in label:
            color = (255, 255, 0)
        else:
            color = (255, 0, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label_text = f"{label} {conf:.2f}"
        label_size, base_line = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, y - label_size[1] - 10), (x + label_size[0], y - 10), color, -1)
        cv2.putText(img, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if speeds:
        for sp in speeds:
            sx, sy, s = sp["x"], sp["y"], sp["speed"]
            text = f"{s:.1f} km/h"
            color = (0, 255, 0) if not sp["violation"] else (0, 0, 255)
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (sx, sy + 10), (sx + text_size[0], sy + 10 + text_size[1]), (0, 0, 0), -1)
            cv2.putText(img, text, (sx, sy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img

def analyze_violations(detections, speeds=None):
    if not detections or not detections.get('predictions'):
        return {
            "helmet_violation": False,
            "helmet_count": 0,
            "triple_seat": False,
            "triple_seat_count": 0,
            "license_plate_detected": False,
            "speed_violations": 0
        }
    predictions = detections['predictions']
    persons = [d for d in predictions if d['class'] == 'person']
    with_helmet = [d for d in predictions if d['class'] == 'with_helmet']
    without_helmet = [d for d in predictions if d['class'] in ['no_helmet', 'without_helmet']]
    license_plates = [d for d in predictions if d['class'] == 'license_plate']
    bikes = [d for d in predictions if d['class'] == 'bike']
    helmet_violation = len(without_helmet) > 0
    helmet_count = len(without_helmet)
    triple_seat_count = 0
    for bike in bikes:
        bike_x, bike_y = bike['x'], bike['y']
        bike_w, bike_h = bike['width'], bike['height']
        nearby_persons = 0
        for person in persons:
            person_x, person_y = person['x'], person['y']
            if abs(bike_x - person_x) < bike_w * 1.5 and abs(bike_y - person_y) < bike_h * 1.5:
                nearby_persons += 1
        if nearby_persons >= 3:
            triple_seat_count += 1
    speed_violations = sum(1 for sp in speeds or [] if sp['violation'])
    return {
        "helmet_violation": helmet_violation,
        "helmet_count": helmet_count,
        "triple_seat": triple_seat_count > 0,
        "triple_seat_count": triple_seat_count,
        "license_plate_detected": len(license_plates) > 0,
        "speed_violations": speed_violations
    }

# Cache predictions based on frame hash
@lru_cache(maxsize=100)
def cached_predict_image(img_hash, img_bytes):
    return predict_image(img_bytes)

# Streamlit App
st.set_page_config(
    page_title="Smart Traffic Violation Detection",
    layout="wide",
    page_icon="🚦"
)

# Custom CSS
st.markdown("""
<style>
:root {
    --primary: #d91e18;
    --secondary: #0d8bf2;
    --success: #28a745;
    --warning: #ffc107;
    --danger: #dc3545;
}
.title-container {
    background: linear-gradient(135deg, #0d47a1, #1e88e5);
    border-radius: 15px;
    padding: 1.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
h1 {
    text-align: center;
    color: white;
    font-size: 2.8rem;
    font-weight: 700;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    margin-bottom: 0;
}
.tagline {
    text-align: center;
    color: rgba(255,255,255,0.85);
    font-size: 1.2rem;
    margin-top: 0.5rem;
}
.card {
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    background: white;
}
.violation-card {
    border-left: 5px solid;
    padding: 1rem;
    border-radius: 8px;
    margin-bottom: 1rem;
}
.violation-helmet {
    border-color: var(--danger);
    background-color: rgba(220,53,69,0.05);
}
.violation-seat {
    border-color: var(--warning);
    background-color: rgba(255,193,7,0.05);
}
.violation-plate {
    border-color: var(--secondary);
    background-color: rgba(13,139,242,0.05);
}
.violation-speed {
    border-color: #ff4500;
    background-color: rgba(255,69,0,0.05);
}
.stat-card {
    text-align: center;
    padding: 1.5rem;
    border-radius: 15px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.08);
}
.stat-value {
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0.5rem 0;
}
.stat-label {
    font-size: 1rem;
    color: #6c757d;
}
.progress-container {
    height: 8px;
    background-color: #e9ecef;
    border-radius: 4px;
    overflow: hidden;
    margin-top: 0.5rem;
}
.progress-bar {
    height: 100%;
    background-color: var(--primary);
}
.upload-box {
    border: 2px dashed #0d8bf2;
    border-radius: 15px;
    padding: 2.5rem;
    text-align: center;
    background-color: #f8f9fa;
    cursor: pointer;
    transition: all 0.3s;
}
.upload-box:hover {
    background-color: #e9f7fe;
    border-color: #0a6ebd;
}
.upload-icon {
    font-size: 3.5rem;
    color: #0d8bf2;
    margin-bottom: 1rem;
}
.processing-animation {
    display: flex;
    justify-content: center;
    margin: 2rem 0;
}
.processing-dot {
    width: 12px;
    height: 12px;
    background-color: var(--primary);
    border-radius: 50%;
    margin: 0 5px;
    animation: pulse 1.5s infinite;
}
.processing-dot:nth-child(2) {
    animation-delay: 0.5s;
}
.processing-dot:nth-child(3) {
    animation-delay: 1s;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.5); opacity: 0.7; }
}
.result-section {
    margin-top: 2rem;
    padding-top: 2rem;
    border-top: 1px solid #eaeaea;
}
.video-container {
    border-radius: 15px;
    overflow: hidden;
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}
.tab-content {
    padding: 1.5rem;
    border-radius: 0 0 15px 15px;
    background: white;
}
.card h3, .card p {
    color: #333 !important;
}
.upload-instruction {
    color: #555;
    font-size: 1rem;
    margin-top: -10px;
    margin-bottom: 15px;
}
.live-container {
    margin-top: 1rem;
    text-align: center;
}
.speed-card {
    margin-bottom: 1rem;
    border-left: 4px solid #ff4500;
    background: rgba(255, 69, 0, 0.05);
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
    <div class="title-container">
        <h1>🚦 Smart Traffic Violation Detection System</h1>
        <p class="tagline">AI-powered detection of traffic violations for safer roads</p>
    </div>
""", unsafe_allow_html=True)

# Project Overview
with st.expander("📘 Project Overview", expanded=True):
    st.write("""
    This advanced system detects common traffic violations using computer vision and deep learning. 
    Supports image, video uploads, and live CCTV streams for real-time analysis.
    """)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div style="text-align: center">
            <div style="font-size: 2.5rem; margin-bottom: 10px;">🪖</div>
            <h4>Helmet Detection</h4>
            <p>Identifies riders without helmets</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="text-align: center">
            <div style="font-size: 2.5rem; margin-bottom: 10px; color: #ff9800;">👥</div>
            <h4>Triple-seat Riding</h4>
            <p>Detects bikes with 3+ riders</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="text-align: center">
            <div style="font-size: 2.5rem; margin-bottom: 10px; color: #2196f3;">🔍</div>
            <h4>License Plates</h4>
            <p>Identifies vehicles with missing plates</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div style="text-align: center">
            <div style="font-size: 2.5rem; margin-bottom: 10px; color: #ff4500;">🚴</div>
            <h4>Speed Detection</h4>
            <p>Detects bikes exceeding speed limit</p>
        </div>
        """, unsafe_allow_html=True)

# Upload Tabs
tab1, tab2 = st.tabs(["🖼️ Image Analysis", "🎥 Video/Live Analysis"])

with tab1:
    st.subheader("Upload Traffic Image")
    st.markdown('<p class="upload-instruction">For best results, use clear daytime images with visible vehicles and riders.</p>', 
                unsafe_allow_html=True)
    image_file = st.file_uploader("Select an image file", 
                                  type=["jpg", "jpeg", "png"], 
                                  label_visibility="collapsed",
                                  key="image_upload")
    if not image_file:
        st.markdown("""
            <div class="upload-box">
                <p style="font-size: 1.2rem; margin-bottom: 15px;"><b>Drag and drop file here</b></p>
                <p>Limit 200MB per file - JPG, JPEG, PNG</p>
            </div>
        """, unsafe_allow_html=True)
    if image_file:
        with st.spinner("Processing image..."):
            try:
                file_bytes = image_file.read()
                img_hash = hashlib.md5(file_bytes).hexdigest()
                image_np = np.frombuffer(file_bytes, np.uint8)
                img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("Invalid image format")
                
                st.markdown("""
                    <div class="processing-animation">
                        <div class="processing-dot"></div>
                        <div class="processing-dot"></div>
                        <div class="processing-dot"></div>
                    </div>
                """, unsafe_allow_html=True)
                
                detections = cached_predict_image(img_hash, file_bytes)
                annotated_img = draw_detections(img.copy(), detections)
                violations = analyze_violations(detections)
                
                st.success("✅ Analysis complete")
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("### 🔍 Detection Results")
                    st.image(annotated_img[:, :, ::-1], 
                            caption="Annotated Image", 
                            use_container_width=True)
                
                with col2:
                    st.markdown("### 📊 Violation Summary")
                    helmet_class = "violation-card violation-helmet"
                    helmet_text = f"""
                        <div class="{helmet_class}">
                            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🪖 Helmet Status</div>
                            <div style="display: flex; justify-content: space-between;">
                                <span>Violations:</span>
                                <span style="font-weight: bold; color: #d91e18;">{violations.get('helmet_count', 0)}</span>
                            </div>
                            <div class="progress-container">
                                <div class="progress-bar" style="width: {min(violations.get('helmet_count', 0) * 20, 100)}%;"></div>
                            </div>
                        </div>
                    """
                    st.markdown(helmet_text, unsafe_allow_html=True)
                    
                    seat_class = "violation-card violation-seat"
                    seat_text = f"""
                        <div class="{seat_class}">
                            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">👥 Seating Status</div>
                            <div style="display: flex; justify-content: space-between;">
                                <span>Triple-seat:</span>
                                <span style="font-weight: bold; color: #ff9800;">{violations.get('triple_seat_count', 0)}</span>
                            </div>
                            <div class="progress-container">
                                <div class="progress-bar" style="width: {min(violations.get('triple_seat_count', 0) * 50, 100)}%;"></div>
                            </div>
                        </div>
                    """
                    st.markdown(seat_text, unsafe_allow_html=True)
                    
                    plate_class = "violation-card violation-plate"
                    plate_status = "Detected" if violations["license_plate_detected"] else "Not Detected"
                    plate_color = "#28a745" if violations["license_plate_detected"] else "#dc3545"
                    plate_text = f"""
                        <div class="{plate_class}">
                            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🔍 License Plate</div>
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <span>Status:</span>
                                <span style="font-weight: bold; color: {plate_color};">{plate_status}</span>
                            </div>
                        </div>
                    """
                    st.markdown(plate_text, unsafe_allow_html=True)
                    
                    speed_class = "violation-card violation-speed"
                    speed_text = f"""
                        <div class="{speed_class}">
                            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🚴 Speed Violations</div>
                            <div style="display: flex; justify-content: space-between;">
                                <span>Violations:</span>
                                <span style="font-weight: bold; color: #ff4500;">N/A (Image)</span>
                            </div>
                        </div>
                    """
                    st.markdown(speed_text, unsafe_allow_html=True)
                    
                    st.markdown("""
                        <div class="stat-card">
                            <div style="font-size: 1.5rem;">📈 Detection Stats</div>
                            <div class="stat-value">{total_objects}</div>
                            <div class="stat-label">Objects Detected</div>
                            <div style="display: flex; justify-content: space-between; margin-top: 1.5rem;">
                                <div>
                                    <div class="stat-value" style="color: #28a745;">{bikes}</div>
                                    <div class="stat-label">Bikes</div>
                                </div>
                                <div>
                                    <div class="stat-value" style="color: #0d8bf2;">{persons}</div>
                                    <div class="stat-label">Persons</div>
                                </div>
                                <div>
                                    <div class="stat-value" style="color: #ff9800;">{plates}</div>
                                    <div class="stat-label">Plates</div>
                                </div>
                            </div>
                        </div>
                    """.format(
                        total_objects=len(detections.get('predictions', [])),
                        bikes=sum(1 for d in detections.get('predictions', []) if d['class'] == 'bike'),
                        persons=sum(1 for d in detections.get('predictions', []) if d['class'] == 'person'),
                        plates=sum(1 for d in detections.get('predictions', []) if d['class'] == 'license_plate')
                    ), unsafe_allow_html=True)
                
            except ValueError as ve:
                st.error(f"❌ Invalid input: {str(ve)}")
            except Exception as e:
                st.error(f"❌ Processing failed: {str(e)}")

with tab2:
    st.subheader("Upload Traffic Video or Live CCTV Stream")
    st.markdown('<p class="upload-instruction">For best results, use short videos (under 15 seconds) or a valid RTSP URL for CCTV.</p>', 
                unsafe_allow_html=True)
    
    # Configuration options
    speed_limit = st.number_input("Speed Limit (km/h)", 10, 100, 40, key="speed_limit")
    pixels_per_meter = st.slider("Pixels per Meter", 5, 50, 10, key="pixels_per_meter")
    frame_sample_rate = st.slider("Process every Nth frame", 1, 10, 5, key="frame_sample_rate")
    
    mode = st.radio("Select Mode", ["Upload Video", "Live CCTV Stream"], horizontal=True, key="mode_select")
    
    if mode == "Upload Video":
        video_file = st.file_uploader("Select a video file", 
                                      type=["mp4", "mov", "avi"], 
                                      label_visibility="collapsed",
                                      key="video_upload")
        
        if not video_file:
            st.markdown("""
                <div class="upload-box">
                    <p style="font-size: 1.2rem; margin-bottom: 15px;"><b>Drag and drop file here</b></p>
                    <p>Limit 200MB per file - MP4, MOV, AVI</p>
                </div>
            """, unsafe_allow_html=True)
        
        if video_file:
            with st.spinner("Processing video..."):
                try:
                    if len(video_file.getvalue()) > 200 * 1024 * 1024:
                        raise ValueError("Video file exceeds 200MB limit")
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
                        tfile.write(video_file.read())
                        tfile_path = tfile.name
                    
                    st.markdown("### 📹 Original Video")
                    st.video(tfile_path)
                    
                    st.markdown("""
                        <div style="text-align: center; margin: 2rem 0;">
                            <div style="font-size: 2rem; margin-bottom: 1rem;">🔍 Analyzing Video</div>
                            <div class="processing-animation">
                                <div class="processing-dot"></div>
                                <div class="processing-dot"></div>
                                <div class="processing-dot"></div>
                            </div>
                            <div style="margin-top: 1rem; color: #6c757d;">Processing frames... This may take a moment</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    cap = cv2.VideoCapture(tfile_path)
                    if not cap.isOpened():
                        raise RuntimeError("Failed to open input video")
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if fps <= 0:
                        fps = 30  # Fallback if FPS is invalid
                    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    
                    speed_estimator = SpeedEstimator(pixels_per_meter=pixels_per_meter, fps=fps, speed_limit=speed_limit)
                    violation_stats = {"helmet": 0, "triple_seat": 0, "no_plate": 0, "speed": 0}
                    timeline_data = {"helmet": [], "triple_seat": [], "no_plate": [], "speed": []}
                    speed_sums = {}
                    speed_counts = {}
                    processed_frames = 0
                    total_frames = 0
                    written_frames = 0
                    progress_bar = st.progress(0)
                    
                    # Try libx264 codec first, fallback to mp4v, then MJPG
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # libx264
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as output_file:
                        output_path = output_file.name
                    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
                    if not out.isOpened():
                        st.warning("libx264 codec failed, trying mp4v codec")
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
                        if not out.isOpened():
                            st.warning("mp4v codec failed, trying MJPG codec")
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as output_file:
                                output_path = output_file.name
                            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
                            if not out.isOpened():
                                raise RuntimeError("Failed to initialize video writer with libx264, mp4v, or MJPG codec")
                    
                    # Debug file status
                    st.write(f"Output video path: {output_path}")
                    if os.access(output_path, os.R_OK):
                        st.write("Output file is readable")
                    else:
                        st.error("Output file is not readable")
                    
                    # Initialize last detections and speeds for unprocessed frames
                    last_detections = {"predictions": []}
                    last_speeds = []
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        total_frames += 1
                        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # Get timestamp in seconds
                        
                        # Process every Nth frame for detections
                        if total_frames % frame_sample_rate == 0:
                            _, buffer = cv2.imencode('.jpg', frame)
                            img_bytes = buffer.tobytes()
                            img_hash = hashlib.md5(img_bytes).hexdigest()
                            detections = cached_predict_image(img_hash, img_bytes)
                            speeds = speed_estimator.update(detections, timestamp)
                            violations = analyze_violations(detections, speeds)
                            last_detections = detections
                            last_speeds = speeds
                            processed_frames += 1
                            
                            if violations["helmet_violation"]:
                                violation_stats["helmet"] += 1
                            if violations["triple_seat"]:
                                violation_stats["triple_seat"] += 1
                            if not violations["license_plate_detected"]:
                                violation_stats["no_plate"] += 1
                            if violations["speed_violations"]:
                                violation_stats["speed"] += 1
                            current_time = int(timestamp // 3) * 3  # Align to 3-second intervals
                            if current_time >= len(timeline_data["helmet"]) or not timeline_data["helmet"]:
                                timeline_data["helmet"].append(violations["helmet_count"])
                                timeline_data["triple_seat"].append(violations["triple_seat_count"])
                                timeline_data["no_plate"].append(1 if not violations["license_plate_detected"] else 0)
                                timeline_data["speed"].append(violations["speed_violations"])
                            for sp in speeds or []:
                                oid = sp["id"]
                                speed_sums[oid] = speed_sums.get(oid, 0) + sp["speed"]
                                speed_counts[oid] = speed_counts.get(oid, 0) + 1
                        
                        # Write every frame to output, using last detections for unprocessed frames
                        annotated_frame = draw_detections(frame.copy(), last_detections, last_speeds, speed_limit)
                        out.write(annotated_frame)
                        written_frames += 1
                        
                        if total_frames % 10 == 0:
                            progress_bar.progress(min(total_frames / max(total_frame_count, 1), 1.0))
                    
                    cap.release()
                    out.release()
                    
                    # Verify output video
                    if not os.path.exists(output_path):
                        raise RuntimeError(f"Output video file does not exist: {output_path}")
                    file_size = os.path.getsize(output_path)
                    if file_size < 1000:
                        raise RuntimeError(f"Output video is too small (size: {file_size} bytes)")
                    st.write(f"Output video size: {file_size / 1024 / 1024:.2f} MB")
                    
                    cap_out = cv2.VideoCapture(output_path)
                    if not cap_out.isOpened():
                        raise RuntimeError("Output video is unreadable")
                    output_frame_count = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT))
                    output_fps = cap_out.get(cv2.CAP_PROP_FPS) or fps
                    cap_out.release()
                    
                    # Debug information
                    st.markdown(f"""
                        <div class="stat-card">
                            <div style="font-size: 1.2rem;">🛠️ Debug Information</div>
                            <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                                <div>
                                    <div class="stat-value">{total_frames}</div>
                                    <div class="stat-label">Frames Read</div>
                                </div>
                                <div>
                                    <div class="stat-value">{written_frames}</div>
                                    <div class="stat-label">Frames Written</div>
                                </div>
                                <div>
                                    <div class="stat-value">{output_frame_count}</div>
                                    <div class="stat-label">Output Frames</div>
                                </div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Check for frame count mismatch
                    if output_frame_count != total_frame_count:
                        st.warning(f"Frame count mismatch: Input has {total_frame_count} frames, output has {output_frame_count} frames.")
                    
                    # Display duration check
                    input_duration = total_frame_count / fps
                    output_duration = output_frame_count / output_fps
                    st.markdown(f"""
                        <div class="stat-card">
                            <div style="font-size: 1.2rem;">⏱️ Duration Check</div>
                            <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                                <div>
                                    <div class="stat-value">{input_duration:.2f}s</div>
                                    <div class="stat-label">Input Duration</div>
                                </div>
                                <div>
                                    <div class="stat-value">{output_duration:.2f}s</div>
                                    <div class="stat-label">Output Duration</div>
                                </div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    progress_bar.progress(1.0)
                    st.success("✅ Video analysis complete!")
                    
                    # Display output video
                    try:
                        time.sleep(1)  # Ensure file is fully written
                        if os.access(output_path, os.R_OK):
                            st.write("Output video is readable")
                            with open(output_path, "rb") as file:
                                video_bytes = file.read()
                            st.markdown("### 📹 Processed Video with Detections")
                            st.video(video_bytes, format="video/mp4")
                            st.download_button("Download Processed Video", video_bytes, file_name="processed_video.mp4", mime="video/mp4")
                        else:
                            st.error(f"Output video is not readable: {output_path}")
                    except Exception as e:
                        st.error(f"❌ Failed to display or download video: {str(e)}")
                    
                    st.markdown("### 📊 Video Analysis Summary")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown(f"""
                            <div class="stat-card">
                                <div style="font-size: 1.5rem; color: #d91e18;">🪖</div>
                                <div class="stat-value">{violation_stats["helmet"]}</div>
                                <div class="stat-label">Helmet Violations</div>
                                <div style="margin-top: 1rem; font-size: 0.9rem;">
                                    Detected in {violation_stats["helmet"]} of {processed_frames} frames
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"""
                            <div class="stat-card">
                                <div style="font-size: 1.5rem; color: #ff9800;">👥</div>
                                <div class="stat-value">{violation_stats["triple_seat"]}</div>
                                <div class="stat-label">Triple-seat Cases</div>
                                <div style="margin-top: 1rem; font-size: 0.9rem;">
                                    Detected in {violation_stats["triple_seat"]} of {processed_frames} frames
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"""
                            <div class="stat-card">
                                <div style="font-size: 1.5rem; color: #2196f3;">🔍</div>
                                <div class="stat-value">{violation_stats["no_plate"]}</div>
                                <div class="stat-label">Missing Plates</div>
                                <div style="margin-top: 1rem; font-size: 0.9rem;">
                                    Detected in {violation_stats["no_plate"]} of {processed_frames} frames
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    with col4:
                        st.markdown(f"""
                            <div class="stat-card">
                                <div style="font-size: 1.5rem; color: #ff4500;">🚴</div>
                                <div class="stat-value">{violation_stats["speed"]}</div>
                                <div class="stat-label">Speed Violations</div>
                                <div style="margin-top: 1rem; font-size: 0.9rem;">
                                    Detected in {violation_stats["speed"]} of {processed_frames} frames
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    # Enhanced Average Speeds Section
                    if speed_sums:
                        st.markdown("### 🚴 Average Speeds")
                        st.markdown("**What it denotes**: Average speed (km/h) of each bike over detected frames, calculated from centroid movement. Higher values may indicate speed violations if above the set limit.")
                        speed_data = [
                            {"Bike ID": oid, "Average Speed (km/h)": round(speed_sums[oid] / speed_counts[oid], 1), "Frames": speed_counts[oid]}
                            for oid in speed_sums if oid in speed_counts and speed_counts[oid] > 0
                        ]
                        speed_df = pd.DataFrame(speed_data)
                        speed_df = speed_df.sort_values("Average Speed (km/h)", ascending=False).head(5)
                        st.dataframe(speed_df, use_container_width=True)
                        if len(speed_data) > 5:
                            with st.expander("Show All Bikes"):
                                st.dataframe(pd.DataFrame(speed_data), use_container_width=True)
                    else:
                        st.markdown("### 🚴 Average Speeds")
                        st.markdown("<div class='stat-card'><div class='stat-value'>-</div><div class='stat-label'>No speed data available</div></div>", unsafe_allow_html=True)
                    
                    # Violation Timeline Section
                    st.markdown("### 📅 Violation Timeline")
                    st.markdown("**What it denotes**: Number of violations (Helmet, Triple-seat, Missing Plate, Speed) detected in each 3-second interval over time.")
                    max_length = max(len(timeline_data["helmet"]), len(timeline_data["triple_seat"]), 
                                   len(timeline_data["no_plate"]), len(timeline_data["speed"]))
                    labels = [f"{i*3}s" for i in range(max_length)]
                    timeline_df = pd.DataFrame({
                        "Time (s)": labels,
                        "Helmet Violations": timeline_data["helmet"] + [0] * (max_length - len(timeline_data["helmet"])),
                        "Triple-seat Violations": timeline_data["triple_seat"] + [0] * (max_length - len(timeline_data["triple_seat"])),
                        "Missing Plate Violations": timeline_data["no_plate"] + [0] * (max_length - len(timeline_data["no_plate"])),
                        "Speed Violations": timeline_data["speed"] + [0] * (max_length - len(timeline_data["speed"]))
                    })
                    try:
                        st.line_chart(timeline_df.set_index("Time (s)"))
                    except Exception as e:
                        st.error(f"❌ Failed to render timeline chart: {str(e)}")
                        st.markdown("### Fallback: Violation Timeline Data")
                        st.dataframe(timeline_df, use_container_width=True)
                    
                    # Analysis Details
                    st.markdown(f"""
                        <div class="stat-card" style="margin-top: 1.5rem;">
                            <div style="font-size: 1.2rem;">📊 Analysis Details</div>
                            <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                                <div>
                                    <div class="stat-value">{processed_frames}</div>
                                    <div class="stat-label">Frames Processed</div>
                                </div>
                                <div>
                                    <div class="stat-value">{total_frame_count}</div>
                                    <div class="stat-label">Total Frames</div>
                                </div>
                                <div>
                                    <div class="stat-value">{fps:.1f}</div>
                                    <div class="stat-label">FPS</div>
                                </div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if st.button("Clean Up Temporary Files"):
                        if os.path.exists(tfile_path):
                            os.remove(tfile_path)
                        if os.path.exists(output_path):
                            os.remove(output_path)
                        st.success("Temporary files cleaned up")
                
                except ValueError as ve:
                    st.error(f"❌ Invalid input: {str(ve)}")
                except RuntimeError as re:
                    st.error(f"❌ Video processing error: {str(re)}")
                except Exception as e:
                    st.error(f"❌ Processing failed: {str(e)}")
                finally:
                    if 'cap' in locals():
                        cap.release()
                    if 'out' in locals():
                        out.release()

    elif mode == "Live CCTV Stream":
        rtsp_url = st.text_input("Enter RTSP URL (e.g., rtsp://username:password@ip:port/stream)", 
                                "rtsp://admin:password@192.168.1.100:554/stream", key="rtsp_url")
        if st.button("Start Live Stream", key="start_live"):
            st.markdown('<div class="live-container">Starting live stream... Press "Stop Live Stream" to end.</div>', unsafe_allow_html=True)
            cap = cv2.VideoCapture(rtsp_url)
            if not cap.isOpened():
                st.error(f"❌ Could not open RTSP stream at {rtsp_url}. Check URL and network.")
                st.stop()
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            speed_estimator = SpeedEstimator(pixels_per_meter=pixels_per_meter, fps=fps, speed_limit=speed_limit)
            violation_stats = {"helmet": 0, "triple_seat": 0, "no_plate": 0, "speed": 0}
            timeline_data = {"helmet": [], "triple_seat": [], "no_plate": [], "speed": []}
            speed_sums = {}
            speed_counts = {}
            processed_frames = 0
            start_time = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    st.error("❌ Failed to capture frame from stream.")
                    break
                
                timestamp = time.time() - start_time
                if processed_frames % frame_sample_rate == 0:
                    _, buffer = cv2.imencode('.jpg', frame)
                    img_bytes = buffer.tobytes()
                    img_hash = hashlib.md5(img_bytes).hexdigest()
                    detections = cached_predict_image(img_hash, img_bytes)
                    speeds = speed_estimator.update(detections, timestamp)
                    violations = analyze_violations(detections, speeds)
                    annotated_frame = draw_detections(frame.copy(), detections, speeds, speed_limit)
                    processed_frames += 1
                    
                    if violations["helmet_violation"]:
                        violation_stats["helmet"] += 1
                    if violations["triple_seat"]:
                        violation_stats["triple_seat"] += 1
                    if not violations["license_plate_detected"]:
                        violation_stats["no_plate"] += 1
                    if violations["speed_violations"]:
                        violation_stats["speed"] += 1
                    current_time = int(timestamp // 3)  # Time in 3-second intervals
                    if current_time >= len(timeline_data["helmet"]) or not timeline_data["helmet"]:
                        timeline_data["helmet"].append(violations["helmet_count"])
                        timeline_data["triple_seat"].append(violations["triple_seat_count"])
                        timeline_data["no_plate"].append(1 if not violations["license_plate_detected"] else 0)
                        timeline_data["speed"].append(violations["speed_violations"])
                    for sp in speeds or []:
                        oid = sp["id"]
                        speed_sums[oid] = speed_sums.get(oid, 0) + sp["speed"]
                        speed_counts[oid] = speed_counts.get(oid, 0) + 1
                    
                    st.image(annotated_frame[:, :, ::-1], channels="BGR", caption="Live CCTV Feed", use_column_width=True)
                
                if st.button("Stop Live Stream", key="stop_live"):
                    break
            
            cap.release()
            
            st.markdown("### 📊 Live Analysis Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f"""
                    <div class="stat-card">
                        <div style="font-size: 1.5rem; color: #d91e18;">🪖</div>
                        <div class="stat-value">{violation_stats["helmet"]}</div>
                        <div class="stat-label">Helmet Violations</div>
                    </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                    <div class="stat-card">
                        <div style="font-size: 1.5rem; color: #ff9800;">👥</div>
                        <div class="stat-value">{violation_stats["triple_seat"]}</div>
                        <div class="stat-label">Triple-seat Cases</div>
                    </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                    <div class="stat-card">
                        <div style="font-size: 1.5rem; color: #2196f3;">🔍</div>
                        <div class="stat-value">{violation_stats["no_plate"]}</div>
                        <div class="stat-label">Missing Plates</div>
                    </div>
                """, unsafe_allow_html=True)
            with col4:
                st.markdown(f"""
                    <div class="stat-card">
                        <div style="font-size: 1.5rem; color: #ff4500;">🚴</div>
                        <div class="stat-value">{violation_stats["speed"]}</div>
                        <div class="stat-label">Speed Violations</div>
                    </div>
                """, unsafe_allow_html=True)
            
            if speed_sums:
                st.markdown("### 🚴 Average Speeds")
                st.markdown("**What it denotes**: Average speed (km/h) of each bike over detected frames, calculated from centroid movement. Higher values may indicate speed violations if above the set limit.")
                speed_data = [
                    {"Bike ID": oid, "Average Speed (km/h)": round(speed_sums[oid] / speed_counts[oid], 1), "Frames": speed_counts[oid]}
                    for oid in speed_sums if oid in speed_counts and speed_counts[oid] > 0
                ]
                speed_df = pd.DataFrame(speed_data)
                speed_df = speed_df.sort_values("Average Speed (km/h)", ascending=False).head(5)
                st.dataframe(speed_df, use_container_width=True)
                if len(speed_data) > 5:
                    with st.expander("Show All Bikes"):
                        st.dataframe(pd.DataFrame(speed_data), use_container_width=True)
            else:
                st.markdown("### 🚴 Average Speeds")
                st.markdown("No speed data available.")
            
            st.markdown("### 📅 Violation Timeline")
            st.markdown("**What it denotes**: Number of violations (Helmet, Triple-seat, Missing Plate, Speed) detected in each 3-second interval over time.")
            max_length = max(len(timeline_data["helmet"]), len(timeline_data["triple_seat"]), 
                           len(timeline_data["no_plate"]), len(timeline_data["speed"]))
            labels = [f"{i*3}s" for i in range(max_length)]
            timeline_df = pd.DataFrame({
                "Time (s)": labels,
                "Helmet Violations": timeline_data["helmet"] + [0] * (max_length - len(timeline_data["helmet"])),
                "Triple-seat Violations": timeline_data["triple_seat"] + [0] * (max_length - len(timeline_data["triple_seat"])),
                "Missing Plate Violations": timeline_data["no_plate"] + [0] * (max_length - len(timeline_data["no_plate"])),
                "Speed Violations": timeline_data["speed"] + [0] * (max_length - len(timeline_data["speed"]))
            })
            try:
                st.line_chart(timeline_df.set_index("Time (s)"))
            except Exception as e:
                st.error(f"❌ Failed to render timeline chart: {str(e)}")
                st.markdown("### Fallback: Violation Timeline Data")
                st.dataframe(timeline_df, use_container_width=True)
            
            # Analysis Details
            st.markdown(f"""
                <div class="stat-card" style="margin-top: 1.5rem;">
                    <div style="font-size: 1.2rem;">📊 Analysis Details</div>
                    <div style="display: flex; justify-content: space-between; margin-top: 1rem;">
                        <div>
                            <div class="stat-value">{processed_frames}</div>
                            <div class="stat-label">Frames Processed</div>
                        </div>
                        <div>
                            <div class="stat-value">N/A</div>
                            <div class="stat-label">Total Frames</div>
                        </div>
                        <div>
                            <div class="stat-value">{fps:.1f}</div>
                            <div class="stat-label">FPS</div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #6c757d; padding: 1.5rem 0;">
        Smart Traffic Violation Detection System • Powered by Roboflow AI • v2.4
    </div>
""", unsafe_allow_html=True)