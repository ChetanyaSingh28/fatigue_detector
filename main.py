import os
import cv2
import numpy as np
import tensorflow as tf

# 1. LOAD MODEL
MODEL_PATH = "cognitive_fatigue_mobilenet.keras"

if not os.path.exists(MODEL_PATH):
    print(f"\n[ERROR] Could not find '{MODEL_PATH}' in {os.getcwd()}")
    exit()

print(f"Loading deep learning model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# 2. INITIALIZE OPENCV BUILT-IN FACE DETECTOR
# This eliminates background noise (room, shirt, curtains) by cropping directly to the face
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 3. START WEBCAM FEED
cap = cv2.VideoCapture(0)

print(
    "\n>>> Cropped Face Deep Learning Monitor Active. Press 'q' to quit. <<<"
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120)
    )

    status_text = "STATUS: NO FACE DETECTED"
    color = (0, 255, 255)  # Yellow warning
    confidence = 0.0

    if len(faces) > 0:
        # Pick the largest detected face in case there are background false-positives
        largest_face = sorted(
            faces, key=lambda f: f[2] * f[3], reverse=True
        )[0]
        x, y, w, h = largest_face

        # Draw a visual box showing exactly what the AI is analyzing
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # 4. CROP STRICTLY TO THE FACE REGION
        # Add a slight padding around the face so chin/brow aren't cut off
        pad = int(w * 0.1)
        y1, y2 = max(0, y - pad), min(frame.shape[0], y + h + pad)
        x1, x2 = max(0, x - pad), min(frame.shape[1], x + w + pad)

        face_crop = frame[y1:y2, x1:x2]

        # 5. PREPROCESS ONLY THE CROPPED FACE FOR MOBILENETV2
        resized_face = cv2.resize(face_crop, (224, 224))
        rgb_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB)
        input_data = np.expand_dims(rgb_face / 255.0, axis=0)

        # 6. RUN INFERENCE ON THE CROPPED FACE
        prediction = model.predict(input_data, verbose=0)[0][0]

        # 7. CLASS MAPPING LOGIC
        # Note: If your Kaggle labels were mapped as 0=Active, 1=Fatigue, change "< 0.50" to "> 0.50"
        # 7. CALIBRATED CLASS MAPPING LOGIC
        # We shift the threshold from 0.50 to 0.30 to account for webcam lighting/angle
        if prediction < 0.30:  # <-- Adjusted threshold
            status_text = "STATUS: FATIGUED / DROWSY"
            confidence = (1.0 - prediction) * 100
            color = (0, 0, 255)  # Red
        else:
            status_text = "STATUS: ALERT / ENGAGED"
            confidence = prediction * 100
            color = (0, 255, 0)  # Green

    # 8. DISPLAY ONSCREEN OVERLAY
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (30, 30, 30), -1)
    cv2.putText(
        frame,
        f"{status_text} ({confidence:.1f}%)",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )

    cv2.imshow("Deep Learning Cognitive Fatigue Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()