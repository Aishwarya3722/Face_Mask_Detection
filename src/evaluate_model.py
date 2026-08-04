"""
evaluate_model.py
------------------
Loads the trained model and the processed dataset, then computes and
plots a confusion matrix along with a classification report, matching
the evaluation approach described in the project report (Chapter 5).
"""

import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

from data_preprocessing import load_dataset, LABEL_NAMES

MODEL_PATH = os.path.join("models", "mask_detector.h5")


def main():
    print("[INFO] Loading dataset...")
    data, labels = load_dataset()

    labels_categorical = to_categorical(labels, num_classes=len(LABEL_NAMES))
    _, x_test, _, y_test = train_test_split(
        data, labels_categorical, test_size=0.25, random_state=42
    )

    print(f"[INFO] Loading model from '{MODEL_PATH}'...")
    model = load_model(MODEL_PATH)

    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    class_names = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]

    print("[INFO] Classification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Confusion Matrix - Face Mask Detection")

    os.makedirs("images", exist_ok=True)
    out_path = os.path.join("images", "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"[INFO] Saved confusion matrix to '{out_path}'")


if __name__ == "__main__":
    main()
