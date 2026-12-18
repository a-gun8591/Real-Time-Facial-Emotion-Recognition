"""
===========================================================
DeepFER - VGG16 Model
Author: Kaustubh Valanjuwani

Description:
VGG16 Transfer Learning model for FER2013
===========================================================
"""

from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling2D
)
from tensorflow.keras.models import Model

from config import (
    IMG_HEIGHT,
    IMG_WIDTH,
    CHANNELS,
    NUM_CLASSES
)


# ==========================================================
# BUILD MODEL
# ==========================================================

def build_model():

    # ------------------------------------------------------
    # Load ImageNet pretrained VGG16
    # ------------------------------------------------------

    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(
            shape=(
                IMG_HEIGHT,
                IMG_WIDTH,
                CHANNELS
            )
        )
    )

    # ------------------------------------------------------
    # Stage 1
    # Freeze all VGG16 layers
    # ------------------------------------------------------

    base_model.trainable = False

    # ------------------------------------------------------
    # Classification Head
    # ------------------------------------------------------

    x = base_model.output

    x = GlobalAveragePooling2D(name="gap")(x)

    x = BatchNormalization(name="bn1")(x)

    x = Dropout(
        0.50,
        name="dropout1"
    )(x)

    x = Dense(
        512,
        activation="relu",
        name="dense1"
    )(x)

    x = BatchNormalization(name="bn2")(x)

    x = Dropout(
        0.40,
        name="dropout2"
    )(x)

    x = Dense(
        256,
        activation="relu",
        name="dense2"
    )(x)

    x = BatchNormalization(name="bn3")(x)

    x = Dropout(
        0.30,
        name="dropout3"
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    model = Model(
        inputs=base_model.input,
        outputs=outputs,
        name="DeepFER_VGG16"
    )

    return model, base_model


# ==========================================================
# MODEL INFORMATION
# ==========================================================

def model_info(model, base_model):

    print("\n" + "=" * 60)
    print("MODEL INFORMATION")
    print("=" * 60)

    print(f"Model Name          : {model.name}")
    print(f"Input Shape         : {model.input_shape}")
    print(f"Output Shape        : {model.output_shape}")
    print(f"Total Layers        : {len(model.layers)}")
    print(f"Trainable Layers    : {sum(layer.trainable for layer in model.layers)}")
    print(f"Frozen VGG16 Layers : {len(base_model.layers)}")

    print("=" * 60)


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    model, base_model = build_model()

    model.summary()

    model_info(
        model,
        base_model
    )