# 👴 Senior Citizen Identification System

## Problem Statement

Build a machine learning model to detect multiple persons in a video or real-time webcam feed for a mall or local store. The model should:
- Detect **age** and **gender** for each person
- If a person's age is **more than 60**, mark them as a **Senior Citizen**
- Store the **age, gender, and time of visit** in an Excel/CSV file

---

## Model Architecture (Custom CNN — No Pre-Trained Weights)

Built entirely from scratch using TensorFlow/Keras:

```
Input (128×128×3)
    │
    ├── Conv Block 1: Conv2D(32) × 2 → BN → MaxPool → Dropout(0.25)
    ├── Conv Block 2: Conv2D(64) × 2 → BN → MaxPool → Dropout(0.25)
    ├── Conv Block 3: Conv2D(128) × 2 → BN → MaxPool → Dropout(0.30)
    ├── Conv Block 4: Conv2D(256) × 2 → BN → MaxPool → Dropout(0.30)
    │
    └── GlobalAveragePooling → Dense(512) → BN → Dropout(0.5)
              │
              ├── HEAD 1: Dense(128) → age_output    (sigmoid) → Predicted Age
              ├── HEAD 2: Dense(128) → gender_output (sigmoid) → Male / Female
              └── HEAD 3: Dense(128) → senior_output (sigmoid) → Senior / Not Senior
```

**Decision Logic:**
```python
if predicted_age > 60:
    mark as SENIOR CITIZEN  →  red bounding box
else:
    classify by gender only  →  blue (Male) / pink (Female) box
```

---

## Dataset

**UTKFace** (Large-scale Face Dataset with age, gender, ethnicity)
- 20,000+ face images
- Age labels encoded directly in filename: `[age]_[gender]_[race]_[timestamp].jpg`
- Example: `25_0_2_20170116.jpg` → Age=25, Gender=Male
- Downloaded via Kaggle: `jangedoo/utkface-new`

---

## Setup & Run

### Google Colab (Recommended)
1. Open `Senior_Citizen_Identification.ipynb` in Google Colab
2. Enable GPU: **Runtime → Change runtime type → T4 GPU**
3. Run all: **Runtime → Run all** (Ctrl+F9)
4. Upload `kaggle.json` when prompted
5. Upload a video or photo when prompted in Steps 13/14

### Get kaggle.json
Go to: **kaggle.com → Profile → Settings → API → Create New Token**

---

## Results

| Metric                  | Value         |
|-------------------------|---------------|
| Age MAE                 | ~8–12 years   |
| Gender Accuracy         | ~85%          |
| Senior Detection Acc.   | ~88%          |

*(Results after training on UTKFace samples)*

---

## Project Files

| File                                  | Description                                        |
|---------------------------------------|----------------------------------------------------|
| `Senior_Citizen_Identification.ipynb` | Main notebook — full pipeline end to end           |
| `senior_citizen_model.h5`             | Trained model weights                              |
| `training_curves.png`                 | Loss & accuracy plots                              |
| `confusion_matrices.png`              | Evaluation results + age scatter plot              |
| `sample_predictions.png`              | Sample predictions on validation set               |
| `sample_images.png`                   | Sample UTKFace images by age group                 |
| `photo_result.png`                    | Result from uploaded photo test                    |
| `video_results.png`                   | Annotated frames from video processing             |
| `detection_log.csv`                   | Full detection log (age, gender, time, senior)     |
| `detection_log.xlsx`                  | Excel log with 3 sheets (All / Seniors / Summary)  |
| `README.md`                           | This file                                          |

---

## Detection Output

Each detected person gets:
- **Bounding box** drawn around their face
- **Label** showing predicted age, gender, senior status
- **Color coding:**
  - 🔴 Red box → Senior Citizen (age > 60)
  - 🔵 Blue box → Male (non-senior)
  - 🩷 Pink box → Female (non-senior)

---

## Excel Log Format

The `detection_log.xlsx` has 3 sheets:

| Sheet | Contents |
|---|---|
| **All Detections** | Every person detected with timestamp, age, gender, senior status |
| **Senior Citizens Only** | Filtered view — only people aged > 60 |
| **Summary** | Total count, senior %, average age, male/female breakdown |

---

## Methodology

1. **Dataset**: UTKFace — real age labels in filenames, no annotation needed
2. **Preprocessing**: Resize to 128×128, normalize to [0,1]
3. **Augmentation**: Rotation, flips, brightness, zoom
4. **Multi-task Learning**: 3 output heads trained simultaneously
5. **Loss Weighting**: Senior head weighted 2× (most critical)
6. **Face Detection**: OpenCV Haar Cascade (detects multiple faces per frame)
7. **Logging**: Every detection stored with timestamp to CSV + Excel

---

## Tech Stack

- Python 3.10+
- TensorFlow / Keras
- OpenCV (face detection + video processing)
- NumPy, Pandas
- Matplotlib, Seaborn
- openpyxl (Excel export)
- Scikit-learn
- Google Colab (T4 GPU)
