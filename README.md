# Real-Time Facial Emotion Recognition (CNN + OpenCV)

A deep learning-based Facial Emotion Recognition system built with TensorFlow/Keras and OpenCV. The model classifies human facial expressions into five distinct emotion categories—**Angry, Happy, Neutral, Sad, and Surprise**—using grayscale facial images (`48x48`) and supports real-time webcam inference in Google Colab.

---

## Table of Contents
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Dataset Structure](#dataset-structure)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
  - [1. Training the Model](#1-training-the-model)
  - [2. Real-Time Webcam Inference (Colab)](#2-real-time-webcam-inference-colab)
- [Project Files](#project-files)
- [Technologies Used](#technologies-used)

---

## Features
- **Custom Convolutional Neural Network (CNN):** Lightweight 3-block Conv2D architecture (`140,421` trainable parameters) optimized for fast inference.
- **Haar Cascade Face Detection:** Automatically locates faces in live webcam frames using OpenCV's `haarcascade_frontalface_default.xml`.
- **Confidence Scoring:** Displays both the predicted emotion label and model confidence percentage directly on the bounding box.
- **Google Colab Webcam Bridge:** Custom JavaScript-to-Python bridge (`eval_js`) enabling snapshot and live video frame capture inside Colab notebooks.

---

## Model Architecture

The model takes `48x48x1` normalized grayscale images as input and outputs probabilities across 5 emotion classes:

| Layer Type | Output Shape | Parameters | Details |
| :--- | :--- | :--- | :--- |
| **Input** | `(None, 48, 48, 1)` | 0 | Grayscale normalized (`1./255`) |
| **Conv2D + MaxPooling2D** | `(None, 23, 23, 64)` | 640 | 64 filters, `3x3` kernel, ReLU, `2x2` pool |
| **Conv2D + MaxPooling2D** | `(None, 10, 10, 64)` | 36,928 | 64 filters, `3x3` kernel, ReLU, `2x2` pool |
| **Conv2D + MaxPooling2D** | `(None, 4, 4, 64)` | 36,928 | 64 filters, `3x3` kernel, ReLU, `2x2` pool |
| **Flatten** | `(None, 1024)` | 0 | Feature vector flattening |
| **Dense (Hidden)** | `(None, 64)` | 65,600 | ReLU activation |
| **Dense (Output)** | `(None, 5)` | 325 | Softmax activation (`Angry`, `Happy`, `Neutral`, `Sad`, `Surprise`) |

- **Total Parameters:** `140,421` (`548.52 KB`)
- **Loss Function:** `categorical_crossentropy`
- **Optimizer:** `Adam (learning_rate=0.001)`

---

## Dataset Structure

The dataset consists of **24,282** grayscale facial images organized into five subdirectories:

```text
dataset/
├── angry/
├── happy/
├── neutral/
├── sad/
└── surprise/
