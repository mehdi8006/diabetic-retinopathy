# 👁️ Diabetic Retinopathy Detection Using Deep Learning

## 📌 Project Overview

This project aims to develop an Artificial Intelligence system for the automatic detection and classification of **Diabetic Retinopathy (DR)** using retinal fundus images.

The system uses a Deep Learning model based on **DenseNet121** to classify retinal images into five severity levels (Grade 0 to Grade 4).

A web application built with **Streamlit** allows users to upload retinal images and obtain predictions with corresponding grade scores.

## 🎯 Objectives

- Automatically classify diabetic retinopathy severity.
- Apply Deep Learning techniques to retinal fundus images.
- Use transfer learning with DenseNet121.
- Develop an interactive web application for image analysis.
- Present prediction results and grade distributions.

## 🧠 Model Architecture

The project uses **DenseNet121**, a convolutional neural network pretrained on ImageNet.

The architecture includes:

- DenseNet121 feature extractor.
- Global Average Pooling.
- Dropout (0.5).
- Fully connected output layer with 5 sigmoid units.
- Cumulative ordinal encoding for the five severity grades.

### Classification Levels

| Grade | Description |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative Diabetic Retinopathy |

## 🗂️ Dataset

The project uses retinal fundus images from the **APTOS 2019 Blindness Detection** dataset.

The dataset contains retinal images labeled according to diabetic retinopathy severity.

Dataset: [APTOS 2019 Blindness Detection – Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection)

## ⚙️ Technologies Used

- Python
- TensorFlow / Keras
- DenseNet121
- NumPy
- Pillow
- Streamlit
- Deep Learning
- Computer Vision

## 🖥️ Web Application

The Streamlit application provides:

- Retinal image upload.
- Image preview.
- Automatic image preprocessing.
- Diabetic retinopathy grade prediction.
- Grade distribution visualization.
- Prediction confidence display.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/mehdi8006/diabetic-retinopathy.git
cd diabetic-retinopathy
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## 🌐 Live Demo

Try the application online:

[Diabetic Retinopathy Detection – Streamlit App](https://e7slkendpx8xpy8rlaayuv.streamlit.app/)

## 📁 Project Structure

```text
diabetic-retinopathy/
│
├── app.py
├── model.h5
├── requirements.txt
├── runtime.txt
└── README.md
```

## 🔬 Future Improvements

- Improve model performance and generalization.
- Evaluate the model using Accuracy, Precision, Recall, F1-score and Quadratic Weighted Kappa.
- Improve image preprocessing and quality control.
- Explore explainable AI techniques such as Grad-CAM.
- Enhance the web application interface.
- Validate the model on independent clinical datasets.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only.

It is not a certified medical device and must not be used as a substitute for professional medical diagnosis or clinical examination.

## 👨‍💻 Author

**Mehdi Elmehdi**

Master's Student in Data Science & Artificial Intelligence

GitHub: [@mehdi8006](https://github.com/mehdi8006)

---

⭐ If you find this project interesting, feel free to star the repository!
