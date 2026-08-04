"""
data_preprocessing.py
----------------------
Loads raw face images from the dataset directory, converts them to
grayscale, resizes them, normalizes pixel values and saves the
resulting arrays to disk so that train_model.py can consume them
directly without repeating this work on every run.

Expected dataset layout:

    dataset/
        with_mask/
            img1.jpg
            img2.jpg
            ...
        without_mask/
            img1.jpg
            img2.jpg
            ...

Label mapping:
    0 -> With Mask
    1 -> Without Mask
"""

import os
import cv2
import numpy as np
from sklearn.utils import shuffle

IMG_SIZE = 100  # images are resized to 100x100 as described in the report

CATEGORIES = {
    "with_mask": 0,
    "without_mask": 1,
}

LABEL_NAMES = {v: k for k, v in CATEGORIES.items()}


def load_dataset(dataset_dir="dataset", img_size=IMG_SIZE):
    """Reads every image in the dataset directory, converts it to
    grayscale, resizes it to (img_size, img_size) and normalizes the
    pixel values to the [0, 1] range.

    Returns:
        data (np.ndarray): shape (N, img_size, img_size, 1)
        labels (np.ndarray): shape (N,)
    """
    data = []
    labels = []

    for category, label in CATEGORIES.items():
        folder_path = os.path.join(dataset_dir, category)
        if not os.path.isdir(folder_path):
            print(f"[WARNING] Folder not found, skipping: {folder_path}")
            continue

        image_files = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        print(f"[INFO] Found {len(image_files)} images in '{category}'")

        for filename in image_files:
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)

            if img is None:
                print(f"[WARNING] Could not read image: {img_path}")
                continue

            try:
                # RGB -> Grayscale conversion
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                # Resize to a uniform shape
                resized = cv2.resize(gray, (img_size, img_size))
                data.append(resized)
                labels.append(label)
            except Exception as e:
                print(f"[ERROR] Failed processing {img_path}: {e}")

    data = np.array(data, dtype="float32") / 255.0  # normalize to [0, 1]
    data = np.reshape(data, (data.shape[0], img_size, img_size, 1))
    labels = np.array(labels)

    data, labels = shuffle(data, labels, random_state=42)

    return data, labels


def save_processed_data(data, labels, out_dir="dataset/processed"):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "data.npy"), data)
    np.save(os.path.join(out_dir, "labels.npy"), labels)
    print(f"[INFO] Saved processed data to '{out_dir}'")


if __name__ == "__main__":
    data, labels = load_dataset()
    print(f"[INFO] Total samples: {len(labels)}")
    print(f"[INFO] Data shape: {data.shape}")
    save_processed_data(data, labels)
