# 😊 DeepFER - Real-Time Facial Emotion Recognition

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?style=for-the-badge&logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-3-red?style=for-the-badge&logo=keras)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</p>

---

# 📌 Project Overview

DeepFER is a **Real-Time Facial Emotion Recognition** system developed using **Deep Learning** and **Transfer Learning** with the **VGG16 architecture**.

The model detects human facial expressions from an image or webcam and classifies them into one of **seven emotions**.

The project was trained using the **FER2013 dataset** and implemented using **TensorFlow**, **Keras**, and **OpenCV**.

---

# 🎯 Objectives

- Detect human faces in real time.
- Predict facial emotions using Deep Learning.
- Support both webcam and image prediction.
- Display confidence score of predictions.
- Classify emotions into seven categories.

---

# 😊 Supported Emotions

- 😠 Angry
- 🤢 Disgust
- 😨 Fear
- 😄 Happy
- 😐 Neutral
- 😢 Sad
- 😲 Surprise

---

# 🧠 Model Architecture

The DeepFER model is based on **Transfer Learning** using **VGG16**.

Architecture:

- VGG16 (ImageNet Pretrained)
- Global Average Pooling
- Batch Normalization
- Dense (512)
- Dropout
- Dense (256)
- Dropout
- Softmax Output Layer

---

# 📊 Model Performance

| Metric | Value |
|---------|-------|
| Dataset | FER2013 |
| Backbone | VGG16 |
| Training Stages | 2 |
| Validation Accuracy | **64.1%** |
| Classes | 7 |

---

# 📈 Training Accuracy & Loss

<p align="center">
<img src="assets/training_curves.png" width="900">
</p>

The graph shows the model's training and validation accuracy and loss over two training stages.

- **Stage 1:** Frozen VGG16 feature extractor.
- **Stage 2:** Fine-tuning of higher convolutional layers.

Fine-tuning significantly improved model performance, achieving a final validation accuracy of **64.1%**.

---

# 📊 Confusion Matrix

<p align="center">
<img src="assets/confusion_matrix.png" width="750">
</p>

The confusion matrix demonstrates the classification performance across all seven emotion classes.

The model performs particularly well for:

- 😄 Happy
- 😲 Surprise

The most challenging emotions are:

- 😨 Fear
- 😢 Sad

because of their similar facial characteristics.

---

# 📋 Classification Report

The detailed classification report is available in:

```
assets/classification_report.txt
```

---

# 🛠️ Tech Stack

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-Learn
- Pillow

---

# 📂 Project Structure

```
DeepFER
│
├── assets
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── haarcascade
│   └── haarcascade_frontalface_default.xml
│
├── models
│   └── class_names.json
│
├── notebooks
│   └── EDA.ipynb
│
├── src
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── webcam.py
│
├── test_images
│
├── main.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/charlie00769/DeepFER-Facial-Emotion-Recognition.git
```

Move inside the project.

```bash
cd DeepFER-Facial-Emotion-Recognition
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it.

### Windows

```bash
.venv\Scripts\activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# 📥 Model File

The trained model **final_model.keras** is not included because it exceeds GitHub's file size limit (100 MB).

Place the downloaded model inside:

```
models/
```

before running the application.

---

# ▶️ Run the Project

Run the webcam application.

```bash
python main.py
```

Predict emotion from an image.

```bash
python src/predict.py test_images/happy.jpg
```

---

# 🚀 Future Improvements

- Improve accuracy beyond 70%.
- Deploy using Streamlit.
- Integrate MediaPipe Face Detection.
- Mobile application support.
- Edge AI optimization.
- Emotion analytics dashboard.

---

# 👨‍💻 Author

## Kaustubh Valanjuwani

**B.Tech Computer Science Engineering (AI & Data Science)**

GitHub

https://github.com/charlie00769

---

# ⭐ If you like this project

If you found this project helpful, please consider giving it a ⭐ on GitHub.

It really helps and motivates future development.

---

## 📜 License

This project is released under the **MIT License**.
