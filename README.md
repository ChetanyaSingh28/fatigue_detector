# 🧠 Real-Time Cognitive Fatigue & Drowsiness Monitor

A lightweight, real-time computer vision application that monitors cognitive fatigue and drowsiness using a custom-trained **MobileNetV2** Convolutional Neural Network (CNN) and **OpenCV** facial isolation.

---

## 🚀 Features

* **Real-Time AI Inference:** Analyzes webcam video feeds instantly using TensorFlow/Keras to classify facial expressions into *Alert* or *Fatigued* states.
* **Two-Stage Detection Pipeline:** Uses OpenCV's Haar Cascade to strictly isolate and crop the user's face, eliminating background noise, room clutter, and clothing distractions before neural network evaluation.
* **Lightweight Architecture:** Built on MobileNetV2, allowing high-frame-rate performance even on standard laptop CPUs without needing high-end GPUs.
* **Live Visual Feedback:** Displays a dynamic on-screen bounding box around the detected face along with a color-coded status bar (Green for Alert, Red for Fatigued) and live confidence percentages.

---

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Deep Learning Framework:** TensorFlow / Keras (MobileNetV2)
* **Computer Vision:** OpenCV (`cv2`)
* **Array Computation:** NumPy

---

## 📂 Project Structure

```text
├── main.py                          # Main application script (webcam feed, face cropping, inference)
├── cognitive_fatigue_mobilenet.keras # Custom-trained MobileNetV2 deep learning model
├── requirements.txt                 # List of Python dependencies
├── .gitignore                       # Rules to ignore system caches and temporary files
└── README.md                        # Project documentation
```

---

## ⚙️ Installation & Setup

**1. Clone the repository:**
```bash
git clone https://github.com/ChetanyaSingh28/fatigue_detector.git
cd fatigue_detector
```

**2. Install required dependencies:**
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

Run the real-time detection script from your terminal:

```bash
python main.py
```

* Position yourself in front of your webcam so your face is clearly illuminated.
* A blue bounding box will lock onto your face, and the status banner at the top will update your fatigue probability in real time.
* **To exit the application:** Click inside the video window and press the **`q`** key on your keyboard.

---

## 🔬 How the Pipeline Works

1. **Frame Capture & Preprocessing:** The webcam grabs a raw BGR video frame and mirrors it horizontally for a natural user experience.
2. **Facial Isolation (Domain Matching):** OpenCV's `haarcascades` scans the frame and extracts only the coordinates of the largest detected face. This ensures the AI evaluates facial features (eyelids, mouth tension, head tilt) rather than background room lighting.
3. **Tensor Transformation:** The cropped face is resized to exactly `224x224` pixels, converted from BGR to RGB, rescaled to floating-point values between `0.0` and `1.0`, and expanded into a batch tensor.
4. **Model Prediction:** The processed face tensor is fed into the custom MobileNetV2 model, generating a probability score to classify cognitive alertness vs. fatigue.

---

## 🎯 Custom Calibration (Lighting & Angles)

Computer vision models can be sensitive to ambient room lighting and camera viewing angles. If your specific webcam setup causes the baseline confidence to drift, you can easily calibrate the sensitivity threshold in **Section 7** of `main.py`:

```python
# Default threshold is 0.50. 
# Lower this to 0.30 or 0.35 if harsh room lighting or a low camera angle causes false-positive fatigue alerts.
if prediction < 0.35:  
    status_text = "STATUS: FATIGUED / DROWSY"
```