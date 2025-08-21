# load libraries
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections
from PIL import Image
import matplotlib.pyplot as plt

# download model
model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")

# load model
model = YOLO(model_path)

# inference
image_path = "C:/Users/jpall/OneDrive/Desktop/attendance/NASA_Astronaut_Group_15.jpg"
image = Image.open(image_path)
output = model(image)
results = Detections.from_ultralytics(output[0])
print(results)

# --- Crop faces ---
faces = []
for i, (x1, y1, x2, y2) in enumerate(results.xyxy):
    # convert coords to int
    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

    # crop face from original image
    face = image.crop((x1, y1, x2, y2))
    faces.append(face)

    # save each cropped face
    face.save(f"face_{i + 1}.jpg")

print(f"✅ {len(faces)} faces cropped and saved.")

# --- Display cropped faces inline ---
plt.figure(figsize=(12, 6))
for i, face in enumerate(faces[:10]):  # show first 10 faces
    plt.subplot(2, 5, i + 1)
    plt.imshow(face)
    plt.axis("off")
plt.show()