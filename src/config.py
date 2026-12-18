"""
===========================================================
DeepFER - Configuration File
Author: Kaustubh Valanjuwani
===========================================================
"""

from pathlib import Path
import json

# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

MODEL_DIR = BASE_DIR / "models"

# Single .keras file exported from Colab (NOT a folder)
MODEL_PATH = MODEL_DIR / "final_model.keras"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"

OUTPUT_DIR = BASE_DIR / "outputs"

HAARCASCADE_PATH = (
    BASE_DIR
    / "haarcascade"
    / "haarcascade_frontalface_default.xml"
)

# ==========================================================
# MODEL FILES
# ==========================================================

BEST_MODEL_PATH = MODEL_PATH
FINAL_MODEL_PATH = MODEL_PATH

CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# ==========================================================
# CREATE DIRECTORIES
# ==========================================================

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# IMAGE SETTINGS
# ==========================================================

IMG_HEIGHT = 224
IMG_WIDTH = 224
CHANNELS = 3

IMAGE_SIZE = (IMG_HEIGHT, IMG_WIDTH)

# ==========================================================
# TRAINING SETTINGS
# ==========================================================

BATCH_SIZE = 32

STAGE1_EPOCHS = 20
STAGE2_EPOCHS = 15
STAGE3_EPOCHS = 10

LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
DEEP_FINE_TUNE_LR = 1e-6

NUM_CLASSES = 7

# ==========================================================
# LOAD CLASS NAMES
# ==========================================================

DEFAULT_CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

if CLASS_NAMES_PATH.exists():

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)

else:

    print("WARNING: class_names.json not found.")
    CLASS_NAMES = DEFAULT_CLASSES

# ==========================================================
# CONFIGURATION TEST
# ==========================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("DeepFER Configuration")
    print("=" * 60)

    print(f"Base Directory     : {BASE_DIR}")
    print(f"Training Folder    : {TRAIN_DIR}")
    print(f"Testing Folder     : {TEST_DIR}")

    print(f"\nModel Path         : {MODEL_PATH}")
    print(f"Class Names File   : {CLASS_NAMES_PATH}")

    print(f"\nImage Size         : {IMAGE_SIZE}")
    print(f"Batch Size         : {BATCH_SIZE}")
    print(f"Classes            : {CLASS_NAMES}")

    print("=" * 60)