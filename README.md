# 📸 Face Recognition & Identification System

This project provides a powerful and easy-to-use framework for facial recognition, built with modern computer vision tools. It consists of two main components: a tool for detecting and cropping faces to build a dataset, and a Streamlit web application to identify individuals by comparing their faces against the registered dataset.

This system serves as the core technology for applications like an automated attendance system, security verification, or person identification.

![Showcase of the app](https://i.imgur.com/8aLg6gD.gif)
*(Replace this with a screenshot or GIF of your own application!)*

---

## ✨ Core Features

* **Face Detection**: Uses a pre-trained **YOLOv8** model to accurately detect human faces in any image.
* **Dataset Creation**: Includes helper scripts (`main.py`, `main2.py`) to automatically crop detected faces and prepare them for your database.
* **Embedding-Based Recognition**: Employs a **ResNet50** model to convert faces into unique numerical embeddings (facial signatures).
* **High-Accuracy Matching**: Uses **Cosine Similarity** to compare face embeddings and find the closest match within the database.
* **Interactive Web UI**: A user-friendly interface built with **Streamlit** that allows you to:
    * Organize people into different groups or "teams."
    * Upload a query image.
    * Instantly see the best match and the confidence score.

---

## 🛠️ Technology Stack

* **Face Detection**: Ultralytics YOLOv8
* **Face Recognition**: PyTorch & Torchvision (ResNet50)
* **Web Framework**: Streamlit
* **Core Libraries**: OpenCV, Pillow, NumPy
* **Model Hosting**: Hugging Face Hub

---

## 🚀 Getting Started

Follow these instructions to get the project running on your local machine.

### Prerequisites

* Python 3.8+
* Git

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/patriklm10/automatic-attendance-system.git](https://github.com/patriklm10/automatic-attendance-system.git)
    cd automatic-attendance-system
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Create and install the required packages:**
    *First, create a `requirements.txt` file:*
    ```bash
    pip freeze > requirements.txt
    ```
    *Then, install from the file (this is for others who clone your repo):*
    ```bash
    pip install -r requirements.txt
    ```

---

## 📝 How to Use the System

This project is a two-stage process: first, you build your face database, and second, you run the app to recognize faces.

### Stage 1: Build Your Face Database

You need to populate the `All_Teams_2` folder with cropped images of faces. Each sub-folder represents a "team" or group.

* **Method A: Manual Cropping**
    * Manually crop images of individuals (showing only their face) and save them in the appropriate sub-folder (e.g., `All_Teams_2/barca/player_name.jpg`).

* **Method B: Automatic Cropping using `main.py`**
    1.  Place a group photo (like `NASA_Astronaut_Group_15.jpg`) inside the `nasa` folder.
    2.  Open `main.py` and change the `image_path` variable to point to your group photo.
    3.  Run the script: `python main.py`.
    4.  It will detect all faces and save them as `face_1.jpg`, `face_2.jpg`, etc., in the root directory.
    5.  **Manually move** these cropped faces into the correct sub-folders within `All_Teams_2`.

### Stage 2: Run the Recognition App

The `app.py` file is the main application for identifying people.

1.  **Launch the Streamlit App:**
    Run the following command in your terminal:
    ```bash
    streamlit run app.py
    ```

2.  **Use the Web Interface:**
    * Your web browser will open with the application.
    * Select a "team" from the dropdown menu.
    * Upload a query image of a person's face.
    * The application will display the query image and the best match it found in the selected team's folder, along with the similarity score.

---

## 📁 Project File Descriptions

* `app.py`: The main Streamlit application for face recognition. **This is the file you run.**
* `main.py`: A script to detect and crop all faces from a single image. Useful for building your dataset.
* `main2.py`: A simple Streamlit app to test the YOLOv8 face detector on an uploaded image.
* `All_Teams_2/`: The root directory for your image database. Each sub-folder is a different team.