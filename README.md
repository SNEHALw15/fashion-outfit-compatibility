# 👗 Fashion Outfit Compatibility Prediction (Image-Only Model)

## 📌 Project Overview

This project focuses on predicting whether a fashion outfit is **compatible or incompatible** using a **deep learning image-based model**. The system learns visual compatibility between fashion items by extracting features from outfit images and classifying them into binary labels.

The goal is to assist in **automated outfit recommendation systems** by evaluating whether a combination of clothing items visually matches well.

---

## 🎯 Problem Statement

Given a set of fashion items forming an outfit, the model predicts:

- **1 → Compatible outfit**
- **0 → Incompatible outfit**

This is formulated as a **binary classification problem** based purely on visual (image) features.

---

## 📊 Dataset

We use the **Polyvore Outfits Dataset (Disjoint Split)**:

- Train / Validation / Test splits:
  - `train.json`
  - `valid.json`
  - `test.json`
- Negative samples included:
  - `train_with_negatives.json`
- Metadata:
  - `polyvore_item_metadata.json`
- Images folder:
  - Contains all fashion item images

Each outfit consists of multiple fashion items grouped together.

---

## 🧠 Model Architecture

The model is an **Image-Only Compatibility Network**:

### 🔹 Feature Extraction
- Backbone: **EfficientNet-B2 (pretrained on ImageNet)**
- Input: Fashion item images
- Output: Feature vector per image

### 🔹 Aggregation
- Features of all items in an outfit are aggregated using **mean pooling**

### 🔹 Classification Head
- Fully connected layers
- Output: Binary probability (compatible / incompatible)

---

## ⚙️ Workflow

1. Load outfit images from dataset
2. Extract features using EfficientNet-B2
3. Apply mean pooling across outfit items
4. Pass aggregated vector to classifier
5. Predict compatibility score

---

## 📈 Training Details

- Loss Function: **Binary Cross Entropy (BCE Loss)**
- Optimizer: **Adam Optimizer**
- Backbone: EfficientNet-B2 (frozen during training)
- Training Epochs: 10
- Batch Processing: Outfit-based batches

---

## 🧪 Evaluation

- Metric: **Accuracy**
- Final Test Accuracy: **71.35%**

The model shows good performance in capturing visual compatibility patterns between fashion items.

---

## 🛠️ Technologies Used

- Python 🐍
- PyTorch 🔥
- EfficientNet (Image Backbone)
- OpenCV
- NumPy
- JSON Processing

---


---

Key Features
✔ Image-only compatibility prediction
✔ EfficientNet-B2 feature extractor
✔ End-to-end deep learning pipeline
✔ Works on outfit-level data (not single images)
✔ Binary classification system


| Metric   | Value  |
| -------- | ------ |
| Accuracy | 71.35% |

