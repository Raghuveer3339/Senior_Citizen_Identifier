# 👴 Task 2 — Senior Citizen Identification System

> **Internship Task** | Machine Learning | Custom CNN from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Raghuveer3339/Senior_Citizen_Detection/blob/main/Task2_Senior_Citizen_UPDATED.ipynb)
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow)](https://tensorflow.org)
[![Dataset](https://img.shields.io/badge/Dataset-UTKFace-green)](https://www.kaggle.com/datasets/jangedoo/utkface-new)

---

## 📌 Problem Statement

Build a machine learning model for a **mall or local store** that:
- Detects **multiple persons** simultaneously in a video or webcam feed
- Predicts **age** and **gender** for each detected face
- Marks persons with age **> 60** as **Senior Citizens** 👴
- Logs **age, gender, senior status, and time of visit** to CSV and Excel files

---

## 🧠 Approach

### Pipeline

```
Video Frame / Photo
        │
        ▼
OpenCV Haar Cascade
(Multi-face detection)
        │
   ┌────┴────┐
   │  Face   │  × N faces per frame
   │  Crop   │
   └────┬────┘
        ▼
Custom CNN (3 Heads)
        │
   ┌────┼────────┐
   ▼    ▼        ▼
  Age  Gender  Senior
  Reg  Class   Class
        │
        ▼
  Age > 60? → 👴 Senior Citizen
        │
        ▼
  Log to CSV + Excel
  (age, gender, senior, time)
```

---

## 🏗️ Model Architecture

**Custom CNN — Built entirely from scratch. Zero pre-trained weights. Zero transfer learning.**

```
Input (128×128×3)
→ Conv Block 1: Conv2D(32)×2  + BatchNorm + MaxPool + Dropout(0.25)
→ Conv Block 2: Conv2D(64)×2  + BatchNorm + MaxPool + Dropout(0.25)
→ Conv Block 3: Conv2D(128)×2 + BatchNorm + MaxPool + Dropout(0.30)
→ Conv Block 4: Conv2D(256)×2 + BatchNorm + MaxPool + Dropout(0.30)
→ GlobalAveragePooling2D
→ Dense(512) + BatchNorm + Dropout(0.5)
→ HEAD 1: age_output    (linear) — Age regression [0–116 years]
→ HEAD 2: gender_output (sigmoid) — Male / Female
→ HEAD 3: senior_output (sigmoid) — Senior (age > 60) / Not Senior
```

---

## 📊 Dataset

**UTKFace** (University of Tennessee, Knoxville Face Dataset)
- **20,000+** face images with real age labels (0–116 years)
- Filename format: `[age]_[gender]_[race]_[timestamp].jpg`
- Labels extracted directly from filenames — no annotation file needed
- Download via Kaggle: `jangedoo/utkface-new`

| Label | Source | Values |
|---|---|---|
| Age | Filename part 0 | 0–116 years |
| Gender | Filename part 1 | 0=Male, 1=Female |
| Senior | Derived | Age > 60 → 1, else → 0 |

---

## 🔬 Training Details

| Parameter | Value |
|---|---|
| Input size | 128×128×3 |
| Train/Val split | 80/20 (stratified by senior label) |
| Batch size | 64 |
| Optimizer | Adam |
| Age loss | MAE (regression) |
| Gender/Senior loss | Binary Crossentropy |
| Callbacks | EarlyStopping · ReduceLROnPlateau · ModelCheckpoint |
| Augmentation | Rotation · Shift · Flip · Brightness · Zoom |

---

## 📋 Logging Output

Every detected face is logged with:

| Column | Description |
|---|---|
| `timestamp` | Date and time of detection |
| `age_predicted` | Predicted age in years |
| `gender` | Male / Female |
| `is_senior` | Yes / No |
| `frame_number` | Frame index in video |

**Saved as:**
- `detection_log.csv` — all detections
- `detection_log.xlsx` — 3 sheets: All Detections / Senior Citizens Only / Summary Stats

---

## 📈 Visual Outputs

| Output | Description |
|---|---|
| `training_curves.png` | Accuracy + loss curves for all 3 heads |
| `confusion_matrices.png` | Senior / Gender / Age group confusion matrices |
| `sample_predictions.png` | 12 validation samples with predictions |
| `sample_images.png` | UTKFace samples by age group |
| `video_results.png` | Annotated video frames |

---

## 📁 Project Structure

```
Senior_Citizen_Detection/
│
├── Task2_Senior_Citizen_UPDATED.ipynb   # Main Colab notebook
└── README.md
```

**Google Drive** (auto-created by notebook):
```
Internship_Datasets/Task2_Senior_Citizen_Detection/
├── Models/
│   └── senior_citizen_model.h5
├── Logs/
│   ├── detection_log.csv
│   └── detection_log.xlsx
└── Outputs/
    ├── training_curves.png
    ├── confusion_matrices.png
    ├── sample_predictions.png
    ├── sample_images.png
    └── video_results.png
```

---

## 🚀 How to Run

1. Click **Open in Colab** badge above
2. `Runtime → Change runtime type → T4 GPU`
3. Run **Step 1** → install dependencies
4. Run **Step 2b** → mount Google Drive
5. Run **Step 3** → upload `kaggle.json` + download UTKFace
6. Run all remaining cells top to bottom
7. **Step 13** → upload a video file to process
8. **Step 14** → OR upload a photo to test
9. **Step 15** → CSV + Excel log auto-saved to Drive

---

## 📦 Requirements

```
tensorflow>=2.21.0
opencv-python-headless
numpy
pandas
openpyxl
scikit-learn
matplotlib
seaborn
pillow
kaggle
```

---

## 👤 Author

**Raghuveer** | Internship Project — Task 2
Built with Python · TensorFlow · OpenCV · UTKFace
