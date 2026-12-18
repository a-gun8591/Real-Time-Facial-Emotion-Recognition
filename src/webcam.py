"""
===========================================================
DeepFER - Real-Time Emotion Recognition (VGG16)
Author: Kaustubh Valanjuwani
===========================================================
"""

# ==========================================================
# IMPORTS
# ==========================================================

import json
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.vgg16 import preprocess_input

from config import (
    MODEL_PATH,
    CLASS_NAMES_PATH,
    HAARCASCADE_PATH,
    IMAGE_SIZE
)

# ==========================================================
# CONFIGURATION
# ==========================================================

SMOOTHING_FRAMES = 10
FACE_MARGIN = 0.10

prediction_history = deque(maxlen=SMOOTHING_FRAMES)

# ==========================================================
# LOAD CLASS NAMES
# ==========================================================

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading DeepFER VGG16 Model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

print("Model Loaded Successfully!")

print("Input Shape :", model.input_shape)

# ==========================================================
# LOAD FACE DETECTOR
# ==========================================================

face_detector = cv2.CascadeClassifier(
    str(HAARCASCADE_PATH)
)

if face_detector.empty():

    raise FileNotFoundError(
        f"Cannot load Haar Cascade:\n{HAARCASCADE_PATH}"
    )

print("Face Detector Loaded Successfully!")

# ==========================================================
# START CAMERA
# ==========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    raise RuntimeError(
        "Cannot open webcam."
    )

print("\n==========================================")
print(" DeepFER - Real-Time Emotion Recognition ")
print("==========================================")
print("Press 'Q' to Exit")
print("==========================================\n")

previous_time = time.time()

# ==========================================================
# MAIN LOOP
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(60,60)

    )
        # ==========================================================
    # FACE DETECTION
    # ==========================================================

    if len(faces) > 0:

        # Select the largest detected face
        x, y, w, h = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        # Add margin around face
        margin_x = int(w * FACE_MARGIN)
        margin_y = int(h * FACE_MARGIN)

        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)

        x2 = min(frame.shape[1], x + w + margin_x)
        y2 = min(frame.shape[0], y + h + margin_y)

        face = frame[y1:y2, x1:x2]

        if face.size != 0:

            # ------------------------------------------
            # Preprocessing
            # ------------------------------------------

            face_rgb = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2RGB
            )

            face_rgb = cv2.resize(
                face_rgb,
                IMAGE_SIZE
            )

            face_array = face_rgb.astype(np.float32)

            face_array = np.expand_dims(
                face_array,
                axis=0
            )

            face_array = preprocess_input(
                face_array
            )

            # ------------------------------------------
            # Prediction
            # ------------------------------------------

            prediction = model.predict(
                face_array,
                verbose=0
            )[0]

            prediction_history.append(prediction)

            smooth_prediction = np.mean(
                prediction_history,
                axis=0
            )

            predicted_index = int(
                np.argmax(smooth_prediction)
            )

            emotion = CLASS_NAMES[predicted_index]

            confidence = (
                smooth_prediction[predicted_index]
                * 100
            )

            # ------------------------------------------
            # Top 3 Predictions
            # ------------------------------------------

            top3 = np.argsort(
                smooth_prediction
            )[::-1][:3]

            # ------------------------------------------
            # Draw Face Box
            # ------------------------------------------

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (0, 255, 0),

                2

            )

            # ------------------------------------------
            # Emotion Label
            # ------------------------------------------

            cv2.putText(

                frame,

                f"{emotion} ({confidence:.1f}%)",

                (x1, max(30, y1 - 10)),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                (0, 255, 0),

                2,

                cv2.LINE_AA

            )

            # ------------------------------------------
            # Prediction Panel
            # ------------------------------------------

            panel_y = 35

            cv2.putText(

                frame,

                "Top Predictions",

                (10, panel_y),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                (255, 255, 255),

                2,

                cv2.LINE_AA

            )

            panel_y += 30

            for rank, idx in enumerate(top3, start=1):

                cv2.putText(

                    frame,

                    f"{rank}. {CLASS_NAMES[idx]} : {smooth_prediction[idx]*100:.1f}%",

                    (10, panel_y),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.55,

                    (255, 255, 255),

                    2,

                    cv2.LINE_AA

                )

                panel_y += 28

    else:

        prediction_history.clear()

            # ==========================================================
    # FPS COUNTER
    # ==========================================================

    current_time = time.time()

    elapsed = max(current_time - previous_time, 0.001)

    fps = 1.0 / elapsed

    previous_time = current_time

    cv2.putText(

        frame,

        f"FPS : {fps:.1f}",

        (10, frame.shape[0] - 20),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 255, 255),

        2,

        cv2.LINE_AA

    )

    # ==========================================================
    # DISPLAY WINDOW
    # ==========================================================

    cv2.imshow(

        "DeepFER - Real-Time Emotion Recognition (VGG16)",

        frame

    )

    # ==========================================================
    # EXIT
    # ==========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == ord("Q"):

        break


# ==========================================================
# CLEANUP
# ==========================================================

cap.release()

cv2.destroyAllWindows()

print("\n" + "=" * 50)
print("DeepFER Closed Successfully.")
print("Thank you for using DeepFER!")
print("=" * 50)