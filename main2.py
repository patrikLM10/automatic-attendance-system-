import streamlit as st
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections
from PIL import Image

# -------------------- Load Model Once --------------------
@st.cache_resource
def load_model():
    model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
    return YOLO(model_path)

model = load_model()

# -------------------- Streamlit App --------------------
def main():
    st.title("Face Detection & Cropping with YOLOv8")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Open image
        image = Image.open(uploaded_file).convert("RGB")

        # Show input/original image
        st.subheader("Uploaded Image")
        st.image(image, caption="Original Uploaded Image", use_column_width=True)

        # Run inference
        output = model(image)
        results = Detections.from_ultralytics(output[0])

        st.subheader("Detected Faces")

        faces = []
        for i, (x1, y1, x2, y2) in enumerate(results.xyxy):
            # convert coords to int
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            # crop face
            face = image.crop((x1, y1, x2, y2))
            faces.append(face)

            # show each cropped face in Streamlit
            st.image(face, caption=f"Face {i+1}", width=150)

        st.success(f"✅ {len(faces)} faces cropped and displayed.")

if __name__ == "__main__":
    main()
