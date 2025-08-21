# 📸 Facial Recognition Attendance System

A smart attendance system designed to automate the process of marking attendance by using facial recognition technology. This application is built with Python and leverages the power of computer vision to detect and identify individuals, logging their attendance in real-time.

![Attendance System Demo](https://via.placeholder.com/600x300.png?text=Add+a+GIF+or+Screenshot+of+your+app+here!)
*(Feel free to replace the image above with a screenshot or GIF of your project in action.)*

---

## ✨ Features

* **Automated Attendance**: Automatically detects and recognizes registered individuals.
* **Real-Time Processing**: Marks attendance instantly upon successful recognition.
* **Team-Based Structure**: Organizes individuals into different teams or groups (e.g., classes, departments).
* **Easy to Set Up**: Simple steps to add new individuals and get the system running.
* **CSV Export**: Saves attendance logs to a `.csv` file with names, dates, and times.

---

## 🛠️ Technology Stack

This project is built with the following technologies:

* **Backend**: Python
* **Computer Vision**: OpenCV, Ultralytics YOLOv8
* **Deep Learning**: PyTorch
* **Data Manipulation**: Pandas, NumPy
* **Web Framework (Optional)**: Streamlit

---

## 🚀 Getting Started

Follow these instructions to get the project running on your local machine.

### Prerequisites

You need to have Python 3.8+ installed on your system.

### Installation & Setup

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

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: You will need to create a `requirements.txt` file first by running `pip freeze > requirements.txt` in your activated virtual environment.)*

---

## Usage

1.  **Add Your Data:**
    * Navigate to the `All_Teams_2` directory.
    * Inside this folder, you will find sub-folders for different teams (`barca`, `chelse`, etc.).
    * Place the images of each individual inside their respective team folder.

2.  **Run the Application:**
    * Execute the main Python script from your terminal:
        ```bash
        python main.py
        ```

3.  **Marking Attendance:**
    * The application will launch and access your camera.
    * As individuals are recognized, their attendance will be logged in an `attendance.csv` file.

---

## 📁 Project Structure