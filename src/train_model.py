"""
train_model.py
---------------
Builds and trains the sequential CNN described in the project report:

    Conv2D(200, (3,3)) -> ReLU -> MaxPooling2D
    Conv2D(100, (3,3)) -> ReLU -> MaxPooling2D
    Flatten
    Dropout(0.5)
    Dense(64, activation='relu')
    Dense(num_classes, activation='softmax')

Optimizer : Adam
Loss      : Binary / Categorical Crossentropy
Split     : 75% train / 25% test
Epochs    : 20
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dropout,
    Dense,
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from data_preprocessing import load_dataset, IMG_SIZE

NUM_CLASSES = 2
EPOCHS = 20
BATCH_SIZE = 32
MODEL_OUT_PATH = os.path.join("models", "mask_detector.h5")


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=NUM_CLASSES):
    model = Sequential()

    # First convolution block
    model.add(Conv2D(200, (3, 3), activation="relu", input_shape=input_shape))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Second convolution block
    model.add(Conv2D(100, (3, 3), activation="relu"))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dropout(0.5))

    model.add(Dense(64, activation="relu"))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()
    return model


def plot_history(history, out_path="images/training_history.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train_accuracy")
    plt.plot(history.history["val_accuracy"], label="val_accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    print(f"[INFO] Saved training curves to '{out_path}'")


def main():
    print("[INFO] Loading and preprocessing dataset...")
    data, labels = load_dataset()

    if len(data) == 0:
        raise RuntimeError(
            "No images were loaded. Populate dataset/with_mask and "
            "dataset/without_mask with training images before running "
            "this script."
        )

    labels_categorical = to_categorical(labels, num_classes=NUM_CLASSES)

    # 75% train / 25% test split, as described in the report
    x_train, x_test, y_train, y_test = train_test_split(
        data, labels_categorical, test_size=0.25, random_state=42
    )

    print(f"[INFO] Train samples: {len(x_train)}, Test samples: {len(x_test)}")

    model = build_model()

    os.makedirs("models", exist_ok=True)
    checkpoint = ModelCheckpoint(
        MODEL_OUT_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_test, y_test),
        callbacks=[checkpoint, early_stop],
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"[RESULT] Test Loss: {loss:.4f}")
    print(f"[RESULT] Test Accuracy: {accuracy * 100:.2f}%")

    plot_history(history)

    model.save(MODEL_OUT_PATH)
    print(f"[INFO] Final model saved to '{MODEL_OUT_PATH}'")


if __name__ == "__main__":
    main()
