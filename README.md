# 😊 Real-Time Facial Emotion Recognition

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)
![Keras](https://img.shields.io/badge/Keras-3-red)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Project Overview

A real-time facial emotion recognition system built with deep learning and transfer learning using the VGG16 architecture. It detects faces from a webcam or an image and classifies each face into one of seven emotions, with a confidence score for each prediction.

The model was trained on the FER2013 dataset and implemented with TensorFlow, Keras, and OpenCV.

## 🎯 Objectives

- Detect human faces in real time
- Predict facial emotions using deep learning
- Support both webcam and image prediction
- Display confidence scores for predictions
- Classify emotions into seven categories

## 😊 Supported Emotions

- 😠 Angry
- 🤢 Disgust
- 😨 Fear
- 😄 Happy
- 😐 Neutral
- 😢 Sad
- 😲 Surprise

## 🧠 Model Architecture

The model uses transfer learning with VGG16 pretrained on ImageNet, followed by a custom classification head:

```
VGG16 (ImageNet pretrained)
→ Global Average Pooling
→ Batch Normalization
→ Dense (512)
→ Dropout
→ Dense (256)
→ Dropout
→ Softmax output (7 classes)
```

Training happened in two stages:

1. **Stage 1:** The VGG16 feature extractor is frozen, and only the classification head is trained.
2. **Stage 2:** The higher convolutional layers are unfrozen and fine-tuned.

## 📊 Model Performance

| Metric | Value |
|---|---|
| Dataset | FER2013 |
| Backbone | VGG16 |
| Training stages | 2 |
| Validation accuracy | 64.1% |
| Classes | 7 |

### 📈 Training Accuracy & Loss

![Training curves](assets/training_curves.png)

Fine-tuning in Stage 2 improved performance noticeably, reaching a final validation accuracy of 64.1%.

### 📊 Confusion Matrix

![Confusion matrix](assets/confusion_matrix.png)

The model performs particularly well for 😄 **Happy** and 😲 **Surprise**. The most challenging emotions are 😨 **Fear** and 😢 **Sad**, because their facial features are similar to other emotions.

### 📋 Classification Report

The full per-class metrics are in [`assets/classification_report.txt`](assets/classification_report.txt).

## 🛠 Tech Stack

- Python 3.11
- TensorFlow 2.20
- Keras 3
- OpenCV
- NumPy
- Matplotlib
- Scikit-Learn
- Pillow

## 📂 Project Structure

```
Real-Time-Facial-Emotion-Recognition/
├── assets/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── haarcascade/
│   └── haarcascade_frontalface_default.xml
├── models/
│   └── class_names.json
├── notebooks/
│   └── EDA.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── webcam.py
├── test_images/
├── main.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository and move into the project folder:

```bash
git clone https://github.com/a-gun8591/Real-Time-Facial-Emotion-Recognition.git
cd Real-Time-Facial-Emotion-Recognition
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## 📥 Model File

The trained model `final_model.keras` is not included in the repository because it exceeds GitHub's 100 MB file size limit.

Download it from **[MODEL DOWNLOAD LINK]** and place it inside the `models/` folder before running the application:

```
models/final_model.keras
```

## ▶️ Run the Project

Run the real-time webcam application:

```bash
python main.py
```

Predict the emotion in an image:

```bash
python src/predict.py test_images/happy.jpg
```

## 🚀 Future Improvements

- Improve validation accuracy beyond 70%
- Deploy as a web app with Streamlit
- Integrate MediaPipe face detection
- Add mobile application support
- Optimize for edge devices
- Build an emotion analytics dashboard

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgements

- [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013)
- [VGG16](https://arxiv.org/abs/1409.1556), Simonyan and Zisserman, 2014
