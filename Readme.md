# Face Mask Detection using Machine Learning

A real-time and static-image face mask detection system built with **TensorFlow/Keras**, **OpenCV**, and a custom **Convolutional Neural Network (CNN)**. The system detects faces in images or a live video stream and classifies them as **"Mask"** or **"No Mask"**, drawing a colored bounding box (green = mask, red = no mask) around each detected face.

This project was originally developed as a B.Tech project report ("A Proposed Design and Implementation of Machine Learning Based Face Mask Detection") and has been restructured here into a clean, runnable codebase.

## Features

- **Face detection** using OpenCV's Haar Cascade classifier
- **Mask classification** using a custom-trained CNN (TensorFlow/Keras)
- **Real-time detection** via webcam feed
- **Static image prediction** with confidence scores
- **Model evaluation** with confusion matrix and classification report
- Modular, reusable preprocessing and training pipeline

## Project Structure

```
face-mask-detection/
├── dataset/
│   ├── with_mask/          # Training images: faces wearing masks
│   └── without_mask/       # Training images: faces without masks
├── models/                 # Saved trained models (.h5)
├── images/                 # Generated plots (training curves, confusion matrix)
├── src/
│   ├── data_preprocessing.py   # Loads, grayscales, resizes, normalizes images
│   ├── train_model.py          # Builds and trains the CNN
│   ├── evaluate_model.py       # Confusion matrix & classification report
│   ├── predict_image.py        # Run prediction on a single image
│   └── detect_mask_video.py    # Real-time webcam mask detection
├── requirements.txt
├── LICENSE
└── README.md
```

## Model Architecture

The CNN follows a straightforward sequential architecture optimized for grayscale 100x100 face images:

| Layer               | Details                                  |
|---------------------|-------------------------------------------|
| Conv2D               | 200 filters, 3x3 kernel, ReLU activation |
| MaxPooling2D          | 2x2 pool size                            |
| Conv2D               | 100 filters, 3x3 kernel, ReLU activation |
| MaxPooling2D          | 2x2 pool size                            |
| Flatten               | —                                         |
| Dropout               | 0.5                                       |
| Dense                 | 64 units, ReLU activation                |
| Dense (output)        | 2 units, Softmax activation              |

- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Train/Test Split:** 75% / 25%
- **Epochs:** 20

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/face-mask-detection.git
cd face-mask-detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place your training images inside:

```
dataset/with_mask/       -> images of faces WITH a mask
dataset/without_mask/    -> images of faces WITHOUT a mask
```

You can use any public face-mask dataset, for example:
- [Face Mask Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- [Prajna Bhandary's Mask Dataset](https://github.com/prajnasb/observations)

### 5. Train the model

```bash
cd src
python train_model.py
```

This trains the CNN for 20 epochs and saves the best-performing model to `models/mask_detector.h5`. Training/validation accuracy and loss curves are saved to `images/training_history.png`.

### 6. Evaluate the model

```bash
python evaluate_model.py
```

Generates a classification report and a confusion matrix heatmap saved to `images/confusion_matrix.png`.

### 7. Predict on a single image

```bash
python predict_image.py --image path/to/your/image.jpg
```

### 8. Run real-time detection on webcam

```bash
python detect_mask_video.py
```

Press **ESC** to stop the video stream.

## Results

On the datasets used during development, the model achieved:

- **Dataset 1:** ~95.77% accuracy
- **Dataset 2** (multiple faces, varied mask colors/types): ~94.58% accuracy

> Note: Your own results will depend on the dataset you train with. Re-run `evaluate_model.py` after training to generate results specific to your data.

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV (Haar Cascade face detection)
- NumPy
- Scikit-learn
- Matplotlib / Seaborn

## Future Improvements

- Detect whether a mask is worn correctly (covering nose and mouth) vs. improperly
- Classify mask type (surgical, N95, cloth)
- Deploy as a web app or integrate with CCTV/IP camera streams
- Add an audible alert for non-compliance
- Package as a desktop or mobile application

## References

- R. M. Putra et al., "Face Mask Detection using Convolutional Neural Network," 2023 8th ICBIR
- A. Das, M. Wasif Ansari and R. Basak, "Covid-19 Face Mask Detection Using TensorFlow, Keras and OpenCV," 2020 IEEE INDICON
- R. P. Sidik and E. Contessa Djamal, "Face Mask Detection using Convolutional Neural Network," 2021 IC2IE
- [GeeksforGeeks — Face Mask Detection using TensorFlow](https://www.geeksforgeeks.org/facemask-detection-using-tensorflow-in-python/)

## License

This project is licensed under the [MIT License](LICENSE).

## Authors

Originally developed as a B.Tech project at VIT Bhopal University, School of Computing Science Engineering and Artificial Intelligence.
