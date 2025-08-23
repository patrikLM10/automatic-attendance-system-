# com2.py - Enhanced UI Version
import streamlit as st
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import os
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import re
import io
import random
import matplotlib.pyplot as plt
import textwrap
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------
# Config & Styling
# ---------------------------
DB_FILE = "attendance_temp.db"
BASE_DIR = r"C:\Users\jpall\OneDrive\Desktop\attendance\All_Teams_2"  # change if needed
OUTPUT_DIR = "attendance_exports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
        color: white;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    
    .student-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border: 1px solid #e9ecef;
    }
    
    .present-student {
        border-left: 4px solid #28a745;
        background: #d4edda;
    }
    
    .absent-student {
        border-left: 4px solid #dc3545;
        background: #f8d7da;
    }
    
    .stats-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    
    .upload-section {
        border: 2px dashed #667eea;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        background: #f8f9ff;
        margin: 1rem 0;
    }
    
    .face-detection-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin: 0.5rem;
    }
    
    .success-badge {
        background: #28a745;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    
    .unknown-badge {
        background: #dc3545;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    
    .sidebar-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# SQLite Setup (robust)
# ---------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS attendance_temp (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team TEXT,
            image_name TEXT,
            timestamp TEXT,
            status TEXT,
            present_students TEXT,
            absent_students TEXT,
            attendance TEXT
        )
    """)
    conn.commit()
    # Ensure columns exist if older DB
    c.execute("PRAGMA table_info(attendance_temp)")
    existing_cols = [row[1] for row in c.fetchall()]
    for col in ("present_students", "absent_students", "attendance"):
        if col not in existing_cols:
            c.execute(f"ALTER TABLE attendance_temp ADD COLUMN {col} TEXT")
    conn.commit()
    conn.close()

def build_attendance_summary(present_students, absent_students):
    parts = []
    parts.append("Present: " + ", ".join(present_students) if present_students else "Present: ")
    parts.append("Absent: " + ", ".join(absent_students) if absent_students else "Absent: ")
    return "; ".join(parts)

def save_temp_data(team, image_name, present_students, absent_students):
    attendance_summary = build_attendance_summary(present_students, absent_students)
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        """INSERT INTO attendance_temp 
           (team, image_name, timestamp, status, present_students, absent_students, attendance) 
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            team,
            image_name,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pending",
            ",".join(present_students),
            ",".join(absent_students),
            attendance_summary,
        ),
    )
    conn.commit()
    conn.close()

# Initialize DB
init_db()

# ---------------------------
# Load YOLO Face Detector
# ---------------------------
@st.cache_resource
def load_yolo_model():
    model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
    return YOLO(model_path)

yolo_model = load_yolo_model()

# ---------------------------
# Load ResNet50
# ---------------------------
@st.cache_resource
def load_resnet50():
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet50.fc = torch.nn.Identity()
    resnet50.eval()
    return resnet50

resnet50 = load_resnet50()

# ---------------------------
# Transformations
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------
# Helper Functions
# ---------------------------
def get_embedding(pil_img):
    img = pil_img.convert("RGB")
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        embedding = resnet50(img_tensor).squeeze().numpy()
    return embedding

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@st.cache_data(show_spinner=False)
def build_team_database(base_dir, team_name):
    db = {}
    team_path = os.path.join(base_dir, team_name)
    if not os.path.exists(team_path):
        return db
    for img_name in sorted(os.listdir(team_path)):
        img_path = os.path.join(team_path, img_name)
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            player_id = os.path.splitext(img_name)[0]
            try:
                pil_img = Image.open(img_path)
                emb = get_embedding(pil_img)
                db[player_id] = {"embedding": emb, "path": img_path}
            except Exception as e:
                continue
    return db

def recognize_face(cropped_face, team_db, threshold=0.7):
    if not team_db:
        return None, -1.0
    query_emb = get_embedding(cropped_face)
    best_id = None
    best_score = -1.0
    for player_id, data in team_db.items():
        score = cosine_similarity(query_emb, data["embedding"])
        if score > best_score:
            best_score = score
            best_id = player_id
    if best_score >= threshold:
        return best_id, best_score
    return None, best_score

def safe_filename(s: str) -> str:
    s = re.sub(r'[^A-Za-z0-9_\-\.]', '_', s)
    return s

def export_minimal_present_absent(present_students, absent_students, team):
    max_len = max(len(present_students), len(absent_students))
    rows = []
    for i in range(max_len):
        p = present_students[i] if i < len(present_students) else ""
        a = absent_students[i] if i < len(absent_students) else ""
        rows.append({"Present": p, "Absent": a})
    df = pd.DataFrame(rows)

    csv_bytes = df.to_csv(index=False).encode("utf-8")

    try:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance")
        xlsx_bytes = buf.getvalue()
        return csv_bytes, xlsx_bytes, None
    except Exception as e:
        return csv_bytes, None, str(e)

def generate_synthetic_attendance(team, students, days=20):
    records = []
    for i in range(days):
        date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        for s in students:
            present = random.random() < 0.75
            records.append({
                "team": team,
                "student": s,
                "date": date,
                "status": "Present" if present else "Absent"
            })
    return pd.DataFrame(records)

# ---------------------------
# Enhanced Streamlit App
# ---------------------------
st.set_page_config(
    page_title="Smart Attendance System", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🎓"
)

# Custom header
st.markdown("""
<div class="main-header">
    <h1>🎓 Smart Face Attendance System</h1>
    <p style="margin: 0; font-size: 1.1rem;">AI-Powered • Real-time Detection • Analytics Dashboard</p>
</div>
""", unsafe_allow_html=True)

# Sidebar with enhanced styling
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; color: white; margin-bottom: 1rem;">
    <h3 style="margin: 0;">🏫 Team Selection</h3>
</div>
""", unsafe_allow_html=True)

# Base dataset path
base_dir = BASE_DIR

if os.path.exists(base_dir):
    team_list = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    if not team_list:
        st.sidebar.error("❌ No team folders found in base directory.")
        team_db = {}
        selected_team = None
    else:
        selected_team = st.sidebar.selectbox(
            "Choose a team/class:", 
            sorted(team_list),
            help="Select the team or class for attendance tracking"
        )
        
        # Team info in sidebar
        if selected_team:
            with st.sidebar:
                with st.spinner("🔄 Loading team database..."):
                    team_db = build_team_database(base_dir, selected_team)
                
                st.markdown(f"""
                <div class="sidebar-section">
                    <h4>📊 Team Info</h4>
                    <p><strong>Selected:</strong> {selected_team}</p>
                    <p><strong>Students:</strong> {len(team_db)} registered</p>
                </div>
                """, unsafe_allow_html=True)
else:
    st.error(f"❌ Base folder `{base_dir}` not found. Please check the path configuration.")
    team_db = {}
    selected_team = None

# Main content area
if team_db and selected_team:
    # Upload section with enhanced styling
    st.markdown("""
    <div class="upload-section">
        <h3>📸 Upload Group Photo</h3>
        <p>Upload a clear group photo for automatic face detection and attendance marking</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an image file", 
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        # Create tabs for better organization
        tab1, tab2, tab3 = st.tabs(["📷 Photo Analysis", "📋 Attendance Summary", "📊 Quick Stats"])
        
        with tab1:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("#### 🖼️ Uploaded Group Photo")
                st.image(image, use_column_width=True, caption=f"Photo: {uploaded_file.name}")
            
            with col2:
                st.markdown("#### ⚙️ Processing Status")
                status_container = st.container()
                
                with status_container:
                    with st.spinner("🔍 Detecting faces..."):
                        output = yolo_model(image)
                        results = Detections.from_ultralytics(output[0])
                    
                    st.success(f"✅ Detected {len(results.xyxy)} faces")
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()

            # Face recognition results
            present_students = []
            all_students = sorted(list(team_db.keys()))
            
            st.markdown("#### 👥 Face Recognition Results")
            
            if len(results.xyxy) > 0:
                # Create a grid layout for face cards
                cols = st.columns(min(4, len(results.xyxy)))
                
                for idx, bbox in enumerate(results.xyxy):
                    progress_bar.progress((idx + 1) / len(results.xyxy))
                    status_text.text(f"Processing face {idx + 1}/{len(results.xyxy)}")
                    
                    x1, y1, x2, y2 = map(int, bbox)
                    face_crop = image.crop((x1, y1, x2, y2))

                    match_id, score = recognize_face(face_crop, team_db, threshold=0.7)
                    
                    col = cols[idx % len(cols)]
                    with col:
                        st.markdown('<div class="face-detection-card">', unsafe_allow_html=True)
                        st.image(face_crop, width=150)
                        
                        if match_id:
                            present_students.append(match_id)
                            st.markdown(f'<div class="success-badge">✅ {match_id}</div>', unsafe_allow_html=True)
                            st.caption(f"Confidence: {score:.1%}")
                        else:
                            st.markdown('<div class="unknown-badge">❌ Unknown</div>', unsafe_allow_html=True)
                            st.caption(f"Best match: {score:.1%}")
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                
                progress_bar.empty()
                status_text.empty()
            else:
                st.warning("⚠️ No faces detected in the uploaded image. Please try with a clearer photo.")

        # Deduplicate and calculate attendance
        present_students = sorted(list(dict.fromkeys(present_students)))
        absent_students = sorted(list(set(all_students) - set(present_students)))
        
        # Save to database
        save_temp_data(selected_team, uploaded_file.name, present_students, absent_students)
        
        with tab2:
            st.markdown("#### 📋 Attendance Summary")
            
            # Metrics row with custom styling
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h2 style="color: #28a745; margin: 0;">{len(present_students)}</h2>
                    <p style="margin: 0; color: #6c757d;">Present</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h2 style="color: #dc3545; margin: 0;">{len(absent_students)}</h2>
                    <p style="margin: 0; color: #6c757d;">Absent</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                total_students = len(all_students)
                attendance_rate = (len(present_students) / total_students * 100) if total_students > 0 else 0
                st.markdown(f"""
                <div class="metric-card">
                    <h2 style="color: #667eea; margin: 0;">{attendance_rate:.1f}%</h2>
                    <p style="margin: 0; color: #6c757d;">Attendance Rate</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <h2 style="color: #6f42c1; margin: 0;">{total_students}</h2>
                    <p style="margin: 0; color: #6c757d;">Total Students</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Detailed attendance lists
            col_present, col_absent = st.columns(2)
            
            with col_present:
                st.markdown("#### ✅ Present Students")
                if present_students:
                    for student in present_students:
                        st.markdown(f"""
                        <div class="student-card present-student">
                            <strong>{student}</strong>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No students marked as present")
            
            with col_absent:
                st.markdown("#### ❌ Absent Students")
                if absent_students:
                    for student in absent_students:
                        st.markdown(f"""
                        <div class="student-card absent-student">
                            <strong>{student}</strong>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.success("All students are present!")
            
            # Export section
            st.markdown("#### 📥 Export Options")
            
            csv_bytes, xlsx_bytes, err = export_minimal_present_absent(present_students, absent_students, selected_team)
            
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_team = safe_filename(selected_team or "team")
            csv_name = f"attendance_{safe_team}_{ts}.csv"
            xlsx_name = f"attendance_{safe_team}_{ts}.xlsx"
            
            col1, col2, col3 = st.columns([1, 1, 2])
            
            with col1:
                st.download_button(
                    label="📄 Download CSV",
                    data=csv_bytes,
                    file_name=csv_name,
                    mime="text/csv",
                    type="primary"
                )
            
            with col2:
                if xlsx_bytes:
                    st.download_button(
                        label="📊 Download Excel",
                        data=xlsx_bytes,
                        file_name=xlsx_name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="secondary"
                    )
                else:
                    st.warning("Excel export not available")
            
            with col3:
                st.info("💾 Data automatically saved to database for recovery")
        
        with tab3:
            st.markdown("#### 📊 Quick Statistics")
            
            # Pie chart for attendance
            if total_students > 0:
                fig = go.Figure(data=[go.Pie(
                    labels=['Present', 'Absent'], 
                    values=[len(present_students), len(absent_students)],
                    hole=0.4,
                    marker_colors=['#28a745', '#dc3545']
                )])
                
                fig.update_layout(
                    title=f"Attendance Distribution - {selected_team}",
                    font_size=14,
                    showlegend=True
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Recent activity (you can replace with real data from DB)
            st.markdown("#### 📈 Recent Activity")
            st.info("Feature coming soon: Historical attendance trends and analytics")

# Analytics Section (Enhanced)
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #28a745 0%, #20c997 100%); border-radius: 10px; color: white; margin-bottom: 1rem;">
    <h4 style="margin: 0;">📊 Analytics</h4>
</div>
""", unsafe_allow_html=True)

show_analytics = st.sidebar.checkbox("Show Advanced Analytics", help="Display attendance trends and insights")

if show_analytics and selected_team and team_db:
    st.markdown("---")
    st.markdown("""
    <div class="stats-container">
        <h2>📊 Advanced Analytics Dashboard</h2>
        <p>Comprehensive attendance insights and trends for better decision making</p>
    </div>
    """, unsafe_allow_html=True)

    all_students = sorted(list(team_db.keys()))
    if not all_students:
        st.info("No students found for analytics.")
    else:
        # Generate synthetic history for demo
        df_synth = generate_synthetic_attendance(selected_team, all_students, days=30)

        # Compute attendance percentage
        attendance_pct = (
            df_synth.groupby("student")["status"]
            .apply(lambda x: (x == "Present").mean() * 100)
            .reset_index(name="Attendance %")
        )
        attendance_pct = attendance_pct.sort_values("Attendance %", ascending=False).reset_index(drop=True)

        # Create tabs for different analytics views
        analytics_tab1, analytics_tab2, analytics_tab3 = st.tabs(["📊 Student Performance", "📈 Trends", "⚠️ Alerts"])
        
        with analytics_tab1:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Interactive plotly chart
                fig = px.bar(
                    attendance_pct, 
                    x='student', 
                    y='Attendance %',
                    title=f'Student Attendance Percentage - {selected_team}',
                    color='Attendance %',
                    color_continuous_scale='RdYlGn'
                )
                
                fig.add_hline(y=75, line_dash="dash", line_color="red", 
                             annotation_text="75% Threshold")
                
                fig.update_layout(
                    xaxis_tickangle=-45,
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### 📋 Performance Summary")
                
                avg_attendance = attendance_pct["Attendance %"].mean()
                st.metric("Average Attendance", f"{avg_attendance:.1f}%")
                
                excellent = len(attendance_pct[attendance_pct["Attendance %"] >= 90])
                good = len(attendance_pct[(attendance_pct["Attendance %"] >= 75) & (attendance_pct["Attendance %"] < 90)])
                needs_attention = len(attendance_pct[attendance_pct["Attendance %"] < 75])
                
                st.metric("Excellent (≥90%)", excellent, delta=None)
                st.metric("Good (75-89%)", good, delta=None)
                st.metric("Needs Attention (<75%)", needs_attention, delta=None)
        
        with analytics_tab2:
            st.info("📈 Trend analysis will be available with more historical data")
        
        with analytics_tab3:
            st.markdown("#### ⚠️ Attention Required")
            low_att = attendance_pct[attendance_pct["Attendance %"] < 75]
            
            if not low_att.empty:
                for _, row in low_att.iterrows():
                    st.markdown(f"""
                    <div class="student-card absent-student">
                        <strong>{row['student']}</strong> - {row['Attendance %']:.1f}% attendance
                        <br><small>Requires immediate attention</small>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("✅ All students maintaining good attendance!")

# Database viewer in sidebar
if st.sidebar.checkbox("🗄️ View Database Records", help="Show recent attendance records"):
    st.markdown("---")
    st.markdown("#### 🗄️ Recent Database Records")
    
    conn = sqlite3.connect(DB_FILE)
    try:
        df_all = pd.read_sql_query(
            "SELECT id, team, image_name, timestamp, attendance FROM attendance_temp ORDER BY timestamp DESC LIMIT 10", 
            conn
        )
        
        if not df_all.empty:
            st.dataframe(df_all, use_container_width=True)
        else:
            st.info("No records found in database")
    finally:
        conn.close()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d; padding: 2rem;">
    <p>Smart Attendance System | Powered by AI Face Recognition</p>
    <p><small>Built with Streamlit • YOLO • ResNet50</small></p>
</div>
""", unsafe_allow_html=True)