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

# ---------------------------
# Load YOLO Face Detector (cached)
# ---------------------------
@st.cache_resource
def load_yolo_model():
    model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
    return YOLO(model_path)

yolo_model = load_yolo_model()

# ---------------------------
# Load ResNet50 (for embeddings)
# ---------------------------
@st.cache_resource
def load_resnet50():
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet50.fc = torch.nn.Identity()  # remove classifier
    resnet50.eval()
    return resnet50

resnet50 = load_resnet50()

# ---------------------------
# Transformations for embeddings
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

def build_team_database(base_dir, team_name):
    """Build embeddings only for a selected team/class."""
    db = {}
    team_path = os.path.join(base_dir, team_name)
    if not os.path.exists(team_path):
        st.error(f"❌ The folder `{team_path}` does not exist.")
        return db
    
    db[team_name] = {}
    for img_name in os.listdir(team_path):
        img_path = os.path.join(team_path, img_name)
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            person_id = os.path.splitext(img_name)[0]
            db[team_name][person_id] = {
                "embedding": get_embedding(Image.open(img_path)),
                "path": img_path
            }
    return db

def recognize_face(cropped_face, db, threshold=0.7):
    """Compare cropped face with database and return best match."""
    query_emb = get_embedding(cropped_face)
    best_match, best_score, best_team = None, -1, None
    
    for team_name, players in db.items():
        for player_id, data in players.items():
            score = cosine_similarity(query_emb, data["embedding"])
            if score > best_score:
                best_score = score
                best_match = player_id
                best_team = team_name
    
    if best_score >= threshold:
        return best_match, best_team, best_score
    else:
        return None, None, best_score

# ---------------------------
# Streamlit App
# ---------------------------
st.title("🎓 Automatic Attendance System (YOLO + ResNet50)")

# Base dataset path
base_dir = r"C:\Users\jpall\OneDrive\Desktop\attendance\All_Teams_2"  # ✅ change if needed

# Sidebar: Dropdown to select team/class
st.sidebar.header("Select Team/Class")
if os.path.exists(base_dir):
    team_list = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    selected_team = st.sidebar.selectbox("Choose a team/class:", team_list)

    # Build database only for the chosen team
    face_db = build_team_database(base_dir, selected_team)
else:
    st.error(f"❌ Base folder `{base_dir}` not found.")
    face_db = {}

# ---------------------------
# Upload group photo and run recognition
# ---------------------------
if face_db:
    uploaded_file = st.file_uploader("Upload a group photo", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        # Run YOLO face detection
        output = yolo_model(image)
        results = Detections.from_ultralytics(output[0])
        
        st.subheader("Group Photo with Detected Faces")
        st.image(image, caption="Uploaded Group Photo", use_container_width=True)

        # Attendance record
        attendance = []

        st.subheader("Detected & Recognized Faces")
        for i, (x1, y1, x2, y2) in enumerate(results.xyxy):
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            face_crop = image.crop((x1, y1, x2, y2))

            # Recognize face
            match_id, match_team, score = recognize_face(face_crop, face_db)

            if match_id:
                attendance.append((match_id, match_team))
                caption = f"✅ {match_id} ({match_team}) | Score={score:.2f}"
            else:
                caption = f"❌ Unknown | Score={score:.2f}"

            st.image(face_crop, caption=caption, width=150)

        # Show attendance summary
        st.subheader("📋 Attendance Marked")
        if attendance:
            for name, team in attendance:
                st.success(f"{name} ({team}) is Present")
        else:
            st.warning("No known faces recognized.")

