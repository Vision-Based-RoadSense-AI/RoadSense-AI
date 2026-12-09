# =============================================================
# app.py — RoadSense AI  |  Streamlit Dashboard
# =============================================================
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import time
import numpy as np
import pandas as pd
import streamlit as st
from collections import deque
from PIL import Image

from config import DEFAULT_CAMERA_INDEX, RISK_HISTORY_LEN
from modules.camera_manager import CameraManager
from modules.pipeline       import Pipeline

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="RoadSense AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
body { background-color: #0e1117; }
.main-title  { font-size:2.4rem; font-weight:800; color:#00d4ff;
               text-align:center; margin-bottom:0; }
.sub-title   { font-size:1rem; color:#aaa; text-align:center;
               margin-top:0; margin-bottom:1.5rem; }
.metric-card { background:#1e2130; border-radius:10px; padding:14px 18px;
               margin:6px 0; border-left:4px solid #00d4ff; }
.action-brake   { background:#ff2222; color:#fff; font-size:1.4rem;
                  font-weight:800; border-radius:10px; padding:14px;
                  text-align:center; }
.action-slow    { background:#ff8800; color:#fff; font-size:1.4rem;
                  font-weight:800; border-radius:10px; padding:14px;
                  text-align:center; }
.action-change  { background:#ffcc00; color:#000; font-size:1.4rem;
                  font-weight:800; border-radius:10px; padding:14px;
                  text-align:center; }
.action-maintain{ background:#0088ff; color:#fff; font-size:1.4rem;
                  font-weight:800; border-radius:10px; padding:14px;
                  text-align:center; }
.action-proceed { background:#00aa44; color:#fff; font-size:1.4rem;
                  font-weight:800; border-radius:10px; padding:14px;
                  text-align:center; }
.alert-critical { background:#ff0000; color:#fff; font-size:1rem;
                  font-weight:700; border-radius:8px; padding:10px;
                  text-align:center; animation:blink 1s infinite; }
@keyframes blink { 0%{opacity:1} 50%{opacity:0.4} 100%{opacity:1} }
.status-running { color:#00ff88; font-weight:700; }
.status-stopped { color:#ff4444; font-weight:700; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────
def _init_state():
    defaults = {
        "camera_running": False,
        "video_running":  False,
        "pipeline":       None,
        "camera_mgr":     None,
        "risk_history":   deque(maxlen=RISK_HISTORY_LEN),
        "frame_count":    0,
        "total_objects":  0,
        "counts":         {"Pedestrian":0,"Vehicle":0,"Cyclist":0,"Pothole":0},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

def get_pipeline() -> Pipeline:
    if st.session_state["pipeline"] is None:
        with st.spinner("Loading AI model…"):
            st.session_state["pipeline"] = Pipeline()
    return st.session_state["pipeline"]

# ── Helpers ───────────────────────────────────────────────────
ACTION_CSS = {
    "Brake Immediately": "action-brake",
    "Slow Down":         "action-slow",
    "Change Lane":       "action-change",
    "Maintain Lane":     "action-maintain",
    "Proceed":           "action-proceed",
}

RISK_EMOJI = {
    "Very Low":"🟢","Low":"🟡","Medium":"🟠","High":"🔴","Critical":"🚨"
}

def _action_html(action):
    css = ACTION_CSS.get(action, "action-proceed")
    return f'<div class="{css}">⚡ {action.upper()}</div>'

def _risk_color(score):
    if score >= 81: return "#ff0000"
    if score >= 61: return "#ff6600"
    if score >= 41: return "#ffcc00"
    if score >= 21: return "#88cc00"
    return "#00cc44"

def frame_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚗 RoadSense AI")
    st.markdown("---")

    # Input source
    source = st.radio("📥 Input Source", ["Live Camera", "Upload Video"], index=0)

    st.markdown("---")

    # Camera selector
    if source == "Live Camera":
        st.markdown("### 📷 Camera Settings")
        cam_idx = st.selectbox("Camera Index", [0, 1, 2, 3],
                               index=DEFAULT_CAMERA_INDEX,
                               help="0 = built-in webcam, 1/2 = USB camera")

        col1, col2 = st.columns(2)
        start_cam = col1.button("▶ Start", use_container_width=True)
        stop_cam  = col2.button("⏹ Stop",  use_container_width=True)

        # Status indicator
        if st.session_state["camera_running"]:
            st.markdown('<p class="status-running">🟢 Camera Running</p>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<p class="status-stopped">🔴 Camera Stopped</p>',
                        unsafe_allow_html=True)

        if start_cam and not st.session_state["camera_running"]:
            mgr = CameraManager(camera_index=cam_idx)
            if mgr.open():
                st.session_state["camera_mgr"]     = mgr
                st.session_state["camera_running"] = True
                get_pipeline().reset()
                st.success("Camera started!")
            else:
                st.error(f"Camera {cam_idx} not available. "
                         "Check connection or try a different index.")

        if stop_cam and st.session_state["camera_running"]:
            if st.session_state["camera_mgr"]:
                st.session_state["camera_mgr"].release()
            st.session_state["camera_running"] = False
            st.session_state["camera_mgr"]     = None
            st.info("Camera stopped.")

    # Video upload
    else:
        st.markdown("### 🎬 Video Upload")
        uploaded = st.file_uploader("Upload road video",
                                    type=["mp4","avi","mov","mkv"])
        process_video = st.button("▶ Process Video", use_container_width=True)

    st.markdown("---")

    # Device info
    import torch
    device_str = "🟢 CUDA (GPU)" if torch.cuda.is_available() else "🟡 CPU"
    st.markdown(f"**Device:** {device_str}")
    st.markdown("---")
    st.markdown("**Hazard Classes**")
    st.markdown("🟢 Pedestrian &nbsp; 🔵 Vehicle")
    st.markdown("🟠 Cyclist &nbsp;&nbsp;&nbsp;&nbsp; 🔴 Pothole")
    st.markdown("---")
    st.caption("⚠️ Decision support only. Driver retains full control.")

# ── Main layout ───────────────────────────────────────────────
st.markdown('<h1 class="main-title">🚗 RoadSense AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Vision-Based Multi-Hazard Risk Assessment & Driving Decision Support</p>',
            unsafe_allow_html=True)

# Top stats row
stat1, stat2, stat3, stat4, stat5, stat6 = st.columns(6)
fps_ph    = stat1.empty()
obj_ph    = stat2.empty()
ped_ph    = stat3.empty()
veh_ph    = stat4.empty()
cyc_ph    = stat5.empty()
pot_ph    = stat6.empty()

# Main columns
vid_col, info_col = st.columns([3, 2])

with vid_col:
    st.markdown("### 📹 Live Feed")
    video_ph = st.empty()

with info_col:
    st.markdown("### 🎯 Primary Hazard")
    hazard_ph = st.empty()
    st.markdown("### ⚡ Recommended Action")
    action_ph = st.empty()
    st.markdown("### ⚠️ Alert")
    alert_ph  = st.empty()

# Hazard table
st.markdown("### 📋 Detected Hazards")
table_ph = st.empty()

# Risk history chart
st.markdown("### 📈 Risk Score History")
chart_ph = st.empty()

# ── Stat updater ──────────────────────────────────────────────
def update_stats(fps, scored):
    counts = {"Pedestrian":0,"Vehicle":0,"Cyclist":0,"Pothole":0}
    for d in scored:
        cn = d.get("class_name","")
        if cn in counts:
            counts[cn] += 1
    fps_ph.metric("FPS",          f"{fps:.1f}")
    obj_ph.metric("Objects",      len(scored))
    ped_ph.metric("Pedestrians",  counts["Pedestrian"])
    veh_ph.metric("Vehicles",     counts["Vehicle"])
    cyc_ph.metric("Cyclists",     counts["Cyclist"])
    pot_ph.metric("Potholes",     counts["Pothole"])

def update_hazard_panel(result):
    ph = result.get("primary_hazard")
    score = result.get("risk_score", 0)
    level = result.get("risk_level", "Very Low")
    action = result.get("action", "Proceed")

    if ph:
        cls  = ph.get("class_name","")
        tid  = ph.get("track_id",-1)
        dist = ph.get("distance","")
        mot  = ph.get("motion","")
        pos  = ph.get("position","")
        sev  = ph.get("severity","-")
        emoji = RISK_EMOJI.get(level,"")
        color = _risk_color(score)
        hazard_ph.markdown(f"""
<div class="metric-card">
<b style="font-size:1.2rem">{emoji} {cls} #{tid}</b><br>
<span style="color:{color};font-size:1.8rem;font-weight:800">{score}/100</span>
&nbsp;<span style="color:{color}">{level}</span><br>
📏 {dist} &nbsp; 🏃 {mot} &nbsp; 📍 {pos}
{"&nbsp; 🕳️ Severity: "+sev if sev != "-" else ""}
</div>""", unsafe_allow_html=True)
    else:
        hazard_ph.markdown('<div class="metric-card">✅ No hazard detected</div>',
                           unsafe_allow_html=True)

    action_ph.markdown(_action_html(action), unsafe_allow_html=True)

    if level == "Critical":
        alert_ph.markdown(f"""
<div class="alert-critical">
🚨 CRITICAL HAZARD — {ph.get("class_name","") if ph else ""} detected!<br>
Risk: {score}/100 &nbsp;|&nbsp; Action: {action.upper()}
</div>""", unsafe_allow_html=True)
    elif level == "High":
        alert_ph.warning(f"⚠️ HIGH RISK — {ph.get('class_name','') if ph else ''} | Risk: {score}/100")
    else:
        alert_ph.empty()

def update_table(scored):
    if not scored:
        table_ph.info("No objects detected.")
        return
    rows = []
    for d in scored:
        rows.append({
            "ID":         d.get("track_id",-1),
            "Hazard":     d.get("class_name",""),
            "Conf":       round(d.get("confidence",0),2),
            "Distance":   d.get("distance",""),
            "Motion":     d.get("motion",""),
            "Severity":   d.get("severity","-"),
            "Position":   d.get("position",""),
            "Risk Score": d.get("risk_score",0),
            "Level":      d.get("risk_level",""),
        })
    df = pd.DataFrame(rows)
    table_ph.dataframe(df, use_container_width=True, hide_index=True)

def update_chart():
    hist = list(st.session_state["risk_history"])
    if len(hist) < 2:
        return
    df = pd.DataFrame({"Risk Score": hist})
    chart_ph.line_chart(df, use_container_width=True)

# ── Live Camera Loop ──────────────────────────────────────────
if source == "Live Camera" and st.session_state["camera_running"]:
    pipe = get_pipeline()
    mgr  = st.session_state["camera_mgr"]

    STOP_FLAG = st.empty()
    stop_btn  = STOP_FLAG.button("⏹ Stop Camera (inline)", key="inline_stop")

    while st.session_state["camera_running"] and not stop_btn:
        ok, frame = mgr.read_frame()
        if not ok:
            st.error("Camera disconnected or frame read failed.")
            st.session_state["camera_running"] = False
            break

        annotated, scored, result, fps = pipe.process_frame(frame)

        # Display
        video_ph.image(frame_to_rgb(annotated), channels="RGB",
                       use_container_width=True)

        # Update panels
        update_stats(fps, scored)
        update_hazard_panel(result)
        update_table(scored)

        # Risk history
        st.session_state["risk_history"].append(result["risk_score"])
        update_chart()

        time.sleep(0.01)   # yield to Streamlit

    if stop_btn:
        if mgr:
            mgr.release()
        st.session_state["camera_running"] = False
        st.session_state["camera_mgr"]     = None
        STOP_FLAG.empty()
        st.info("Camera stopped.")

# ── Video Upload Processing ───────────────────────────────────
elif source == "Upload Video":
    if "uploaded" in dir() and uploaded and "process_video" in dir() and process_video:
        import tempfile
        pipe = get_pipeline()
        pipe.reset()

        # Save to temp file
        suffix = "." + uploaded.name.split(".")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            st.error("Could not open the uploaded video file.")
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress = st.progress(0, text="Processing video…")
            frame_idx = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, scored, result, fps = pipe.process_frame(frame)
                video_ph.image(frame_to_rgb(annotated), channels="RGB",
                               use_container_width=True)
                update_stats(fps, scored)
                update_hazard_panel(result)
                update_table(scored)
                st.session_state["risk_history"].append(result["risk_score"])
                update_chart()
                frame_idx += 1
                if total_frames > 0:
                    progress.progress(min(frame_idx/total_frames, 1.0),
                                      text=f"Frame {frame_idx}/{total_frames}")

            cap.release()
            os.unlink(tmp_path)
            progress.empty()
            st.success("✅ Video processing complete.")

# ── Idle state ────────────────────────────────────────────────
else:
    video_ph.markdown("""
<div style="background:#1e2130;border-radius:12px;padding:60px;
            text-align:center;color:#666;font-size:1.1rem;">
📷 Select <b>Live Camera</b> and click <b>Start</b><br>
or upload a road video to begin analysis.
</div>""", unsafe_allow_html=True)
    fps_ph.metric("FPS","—")
    obj_ph.metric("Objects","—")
    ped_ph.metric("Pedestrians","—")
    veh_ph.metric("Vehicles","—")
    cyc_ph.metric("Cyclists","—")
    pot_ph.metric("Potholes","—")
    hazard_ph.markdown('<div class="metric-card">Waiting for input…</div>',
                       unsafe_allow_html=True)
    action_ph.markdown(_action_html("Proceed"), unsafe_allow_html=True)
