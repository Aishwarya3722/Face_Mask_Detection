"""
predict_image.py
-----------------
Runs the trained mask-detection model on a single static image and
displays the predicted label alongside the class probabilities, as
described in the "Image Prediction Process" section of the report.

Usage:
    python predict_image.py --image path/to/image.jpg
"""

import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from data_preprocessing import IMG_SIZE, LABEL_NAMES

MODEL_PATH = os.path.join("models", "mask_detector.h5")


def preprocess_image(image_path, img_size=IMG_SIZE):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (img_size, img_size))
    normalized = resized.astype("float32") / 255.0
    reshaped = np.reshape(normalized, (1, img_size, img_size, 1))

    return img, reshaped


def predict(image_path, model_path=MODEL_PATH):
    model = load_model(model_path)
    original_img, processed_img = preprocess_image(image_path)

    predictions = model.predict(processed_img)[0]
    predicted_class = int(np.argmax(predictions))
    predicted_label = LABEL_NAMES[predicted_class].replace("_", " ").title()

    print(f"[RESULT] Predicted label: {predicted_label}")
    for idx, prob in enumerate(predictions):
        label = LABEL_NAMES[idx].replace("_", " ").title()
        print(f"         {label}: {prob * 100:.2f}%")

    display_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    plt.imshow(display_img)
    plt.title(f"Prediction: {predicted_label}")
    plt.axis("off")
    plt.show()

    return predicted_label, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict mask usage in a single image")
    parser.add_argument(
        "--image", type=str, required=True, help="Path to the input image"
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_PATH, help="Path to the trained model file"
    )
    args = parser.parse_args()

    predict(args.image, args.model)
