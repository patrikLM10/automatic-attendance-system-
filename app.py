import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os

# ---------------------------
# Load Pretrained ResNet50
# ---------------------------
# Use new weights syntax to avoid deprecation warnings
resnet50 = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet50.fc = torch.nn.Identity()  # Remove classification layer
resnet50.eval()

# Transformation for images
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
def get_embedding(img_path_or_pil):
    """Extract embedding from an image (path or PIL Image)."""
    if isinstance(img_path_or_pil, str):
        img = Image.open(img_path_or_pil).convert("RGB")
    else:
        img = img_path_or_pil.convert("RGB")  # If already a PIL image
    
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        embedding = resnet50(img_tensor).squeeze().numpy()
    return embedding

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def build_database(base_dir):
    """Build face embeddings database from folder structure."""
    db = {}
    if not os.path.exists(base_dir):
        st.error(f"❌ The folder `{base_dir}` does not exist. Please check the path.")
        return db
    
    for team_name in os.listdir(base_dir):
        team_path = os.path.join(base_dir, team_name)
        if os.path.isdir(team_path):
            db[team_name] = {}
            for img_name in os.listdir(team_path):
                img_path = os.path.join(team_path, img_name)
                if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                    player_id = os.path.splitext(img_name)[0]  # use filename as ID
                    db[team_name][player_id] = {
                        "embedding": get_embedding(img_path),
                        "path": img_path
                    }
    return db

def search_player(query_img, team_name, db):
    """Search for closest player match in a given team."""
    if team_name not in db:
        return None, -1, None
    
    query_emb = get_embedding(query_img)
    best_match, best_score, best_path = None, -1, None

    for player_id, data in db[team_name].items():
        score = cosine_similarity(query_emb, data["embedding"])
        if score > best_score:
            best_score = score
            best_match = player_id
            best_path = data["path"]

    return best_match, best_score, best_path

# ---------------------------
# Streamlit App
# ---------------------------
st.title("Face recognition")

# Build database (once)
st.sidebar.header("Database Setup")
base_dir = r"C:\Users\jpall\OneDrive\Desktop\attendance\All_Teams_2"  # ✅ fixed path
st.sidebar.write(f"Using image database from: `{base_dir}`")
face_db = build_database(base_dir)

if face_db:  # Only continue if database is built
    # Select team
    team_list = list(face_db.keys())
    selected_team = st.selectbox("Select a team to search in:", team_list)

    # Upload query image
    query_file = st.file_uploader("Upload a query face image", type=["jpg", "png", "jpeg"])

    if query_file is not None and selected_team:
        query_img = Image.open(query_file).convert("RGB")

        # Perform search
        best_match, best_score, best_path = search_player(query_img, selected_team, face_db)

        # Display results
        st.subheader("Query Image")
        st.image(query_img, caption="Uploaded Query Image", use_container_width=True)

        st.subheader("Best Match Found")
        if best_match:
            matched_img = Image.open(best_path).convert("RGB")
            st.image(matched_img, caption=f"Best Match: {best_match} (Score={best_score:.4f})", use_container_width=True)
        else:
            st.warning("No match found in the selected team.")
