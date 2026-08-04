"""
detect_mask_video.py
---------------------
Real-time face mask detection using the trained CNN model together
with OpenCV's Haar Cascade face detector, as described in the
"Process for Real-Time Face Mask Detection" section of the report.

- Captures frames from the default webcam.
- Converts each frame to grayscale and detects faces using Haar Cascade.
- For each detected face, extracts the ROI, resizes to 100x100,
  normalizes it and passes it through the trained model.
- Draws a green bounding box + "MASK" label if a mask is detected, or
  a red bounding box + "NO MASK" label otherwise.
- Press 'ESC' to quit.

Usage:
    python detect_mask_video.py
"""

import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

from data_preprocessing import IMG_SIZE

MODEL_PATH = os.path.join("models", "mask_detector.h5")

# 0 -> With Mask, 1 -> Without Mask (must match data_preprocessing.CATEGORIES)
LABELS_DICT = {0: "MASK", 1: "NO MASK"}
COLOR_DICT = {0: (0, 255, 0), 1: (0, 0, 255)}  # BGR: green / red


def run_detection(model_path=MODEL_PATH, camera_index=0):
    print(f"[INFO] Loading model from '{model_path}'...")
    model = load_model(model_path)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not access the webcam. Check camera_index.")

    print("[INFO] Starting video stream. Press 'ESC' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame, exiting.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]

            try:
                resized = cv2.resize(face_roi, (IMG_SIZE, IMG_SIZE))
            except cv2.error:
                continue

            normalized = resized.astype("float32") / 255.0
            reshaped = np.reshape(normalized, (1, IMG_SIZE, IMG_SIZE, 1))

            result = model.predict(reshaped, verbose=0)
            label = int(np.argmax(result, axis=1)[0])

            color = COLOR_DICT[label]
            text = LABELS_DICT[label]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(frame, (x, y - 40), (x + w, y), color, -1)
            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Face Mask Detection", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC key
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detection()
