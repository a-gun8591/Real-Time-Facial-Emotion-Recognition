"""
===========================================================
DeepFER - Model Evaluation
Author: Kaustubh Valanjuwani

Description:
Evaluates the trained EfficientNetB0 model on the
FER test dataset and generates evaluation reports.
===========================================================
"""

# ==========================================================
# IMPORTS
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from config import (
    BEST_MODEL_PATH,
    OUTPUT_DIR
)

from data_loader import load_data


# ==========================================================
# LOAD TEST DATA
# ==========================================================

print("\nLoading Test Dataset...\n")

_, test_generator = load_data()


# ==========================================================
# LOAD MODEL
# ==========================================================

print("Loading Best Model...\n")

model = tf.keras.models.load_model(
    str(BEST_MODEL_PATH)
)


# ==========================================================
# EVALUATE MODEL
# ==========================================================

loss, accuracy = model.evaluate(
    test_generator,
    verbose=1
)

print("\n" + "=" * 45)
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy * 100:.2f}%")
print("=" * 45)


# ==========================================================
# PREDICTIONS
# ==========================================================

predictions = model.predict(
    test_generator,
    verbose=1
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

true_classes = test_generator.classes

class_names = list(
    test_generator.class_indices.keys()
)


# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================

report = classification_report(
    true_classes,
    predicted_classes,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT\n")
print(report)

with open(
    OUTPUT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ==========================================================
# CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    true_classes,
    predicted_classes
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================================
# FINISH
# ==========================================================

print("\nConfusion Matrix Saved!")

print("Classification Report Saved!")

print("\nDeepFER Evaluation Completed Successfully!")