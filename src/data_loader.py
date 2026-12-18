"""
===========================================================
DeepFER - Data Loader
Author: Kaustubh Valanjuwani

Description:
Loads and preprocesses the FER2013 dataset for
VGG16 Transfer Learning.
===========================================================
"""

import matplotlib.pyplot as plt
import numpy as np

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import preprocess_input

from config import (
    TRAIN_DIR,
    TEST_DIR,
    OUTPUT_DIR,
    IMAGE_SIZE,
    BATCH_SIZE
)

# ==========================================================
# LOAD DATASET
# ==========================================================

def load_data():

    train_datagen = ImageDataGenerator(

        preprocessing_function=preprocess_input,

        rotation_range=15,

        width_shift_range=0.10,

        height_shift_range=0.10,

        zoom_range=0.15,

        shear_range=0.10,

        horizontal_flip=True,

        fill_mode="nearest"

    )

    test_datagen = ImageDataGenerator(

        preprocessing_function=preprocess_input

    )

    train_generator = train_datagen.flow_from_directory(

        directory=str(TRAIN_DIR),

        target_size=IMAGE_SIZE,

        color_mode="rgb",

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=True,

        seed=42,

        interpolation="bilinear",

        dtype="float32"

    )

    test_generator = test_datagen.flow_from_directory(

        directory=str(TEST_DIR),

        target_size=IMAGE_SIZE,

        color_mode="rgb",

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=False,

        interpolation="bilinear",

        dtype="float32"

    )

    if train_generator.class_indices != test_generator.class_indices:

        raise ValueError(
            "Train and Test class mappings do not match."
        )

    return train_generator, test_generator


# ==========================================================
# DATASET INFORMATION
# ==========================================================

def dataset_info(train_generator, test_generator):

    print("\n" + "=" * 60)
    print("FER2013 DATASET INFORMATION")
    print("=" * 60)

    print(f"Training Images : {train_generator.samples}")
    print(f"Testing Images  : {test_generator.samples}")
    print(f"Number of Classes : {train_generator.num_classes}")
    print(f"Batch Size      : {train_generator.batch_size}")
    print(f"Image Size      : {train_generator.image_shape}")

    print("\nClass Mapping")
    print("-" * 25)

    for name, idx in train_generator.class_indices.items():

        print(f"{idx} : {name}")

    print("=" * 60)


# ==========================================================
# VISUALIZE SAMPLE IMAGES
# ==========================================================

def visualize_samples(train_generator):

    images, labels = next(train_generator)

    class_names = list(train_generator.class_indices.keys())

    plt.figure(figsize=(10, 10))

    for i in range(min(9, len(images))):

        img = images[i].copy()

        # Reverse VGG16 preprocessing

        img[..., 0] += 103.939
        img[..., 1] += 116.779
        img[..., 2] += 123.68

        img = img[..., ::-1]

        img = np.clip(img, 0, 255).astype("uint8")

        plt.subplot(3, 3, i + 1)

        plt.imshow(img)

        plt.title(class_names[np.argmax(labels[i])])

        plt.axis("off")

    plt.tight_layout()

    save_path = OUTPUT_DIR / "sample_images.png"

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nSample images saved to:\n{save_path}")


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    train_generator, test_generator = load_data()

    dataset_info(
        train_generator,
        test_generator
    )

    visualize_samples(
        train_generator
    )

    print("\nData Loader executed successfully.")