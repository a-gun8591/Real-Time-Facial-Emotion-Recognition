"""
===========================================================
DeepFER - Image Emotion Prediction
Author: Kaustubh Valanjuwani
===========================================================
"""

# ==========================================================
# IMPORTS
# ==========================================================

import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input

from config import (
    MODEL_PATH,
    CLASS_NAMES_PATH,
    IMAGE_SIZE
)

# ==========================================================
# LOAD MODEL
# ==========================================================

print("\nLoading DeepFER VGG16 Model...")

try:

    model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False

    )

    print("Model Loaded Successfully!\n")

except Exception as e:

    print(f"\nFailed to load model.\n{e}")
    sys.exit()

# ==========================================================
# LOAD CLASS NAMES
# ==========================================================

if not CLASS_NAMES_PATH.exists():

    print("class_names.json not found.")
    sys.exit()

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:

    CLASS_NAMES = json.load(f)

# ==========================================================
# CHECK INPUT IMAGE
# ==========================================================

if len(sys.argv) != 2:

    print("\nUsage:")
    print("python src/predict.py <image_path>")
    sys.exit()

image_path = Path(sys.argv[1])

if not image_path.exists():

    print(f"\nImage not found:\n{image_path}")
    sys.exit()

# ==========================================================
# LOAD IMAGE
# ==========================================================

img = image.load_img(
    image_path,
    target_size=IMAGE_SIZE
)

img_array = image.img_to_array(img)

img_array = np.expand_dims(
    img_array,
    axis=0
)

img_array = preprocess_input(img_array)

# ==========================================================
# PREDICTION
# ==========================================================

start = time.time()

predictions = model.predict(
    img_array,
    verbose=0
)[0]

end = time.time()

predicted_index = np.argmax(predictions)

emotion = CLASS_NAMES[predicted_index]

confidence = predictions[predicted_index] * 100

# ==========================================================
# RESULTS
# ==========================================================

print("=" * 60)

print(f"Image              : {image_path.name}")

print(f"Predicted Emotion  : {emotion}")

print(f"Confidence         : {confidence:.2f}%")

print(f"Inference Time     : {(end-start)*1000:.2f} ms")

print("=" * 60)

print("\nTop 3 Predictions\n")

top3 = np.argsort(predictions)[::-1][:3]

for rank, idx in enumerate(top3, start=1):

    print(
        f"{rank}. "
        f"{CLASS_NAMES[idx]:<10}"
        f"{predictions[idx]*100:>8.2f}%"
    )

print("\nPrediction Completed Successfully.")