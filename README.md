# 🗑️ YOLO Active Learning Trainer — Waste Detection v4.0

An interactive Streamlit app for continuously improving a YOLO waste-detection model through human-in-the-loop feedback, with MLflow experiment tracking and team collaboration support.

---

## ✨ Features

| Category | Feature |
|---|---|
| **Feedback Loop** | Upload images/video → review predictions → correct mistakes → save to training pool |
| **Smart Filtering** | Uncertain-prediction badge (confidence 0.35–0.70) for targeted review |
| **Hard Negatives** | Wrong predictions automatically saved as hard negatives (double-added to train set) |
| **Dataset Quality** | Duplicate detection & removal, label sanitization, class imbalance warnings |
| **Training** | AdamW + cosine LR, early stopping, label smoothing, EMA, backbone freezing, auto class weights |
| **MLflow** | Experiment tracking, model registry, per-trainer tagging, team experiment browser |
| **Versioning** | Every retrain snapshots the old model; one-click rollback |
| **Batch Mode** | Point at a labeled dataset folder → auto-evaluates all images → sorts correct/incorrect |
| **Video Mode** | Upload video → annotated output + frame-by-frame review |

---

## 📁 Project Structure

```
waste_yolo_trainer/
│
├── app.py                          # Entry point — page config + router
│
├── config/
│   ├── __init__.py
│   └── settings.py                 # ← ALL user config lives here
│
├── app/
│   ├── __init__.py
│   ├── state.py                    # Session-state initialisation
│   ├── model_loader.py             # Model loading (local or MLflow Production)
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── io.py                   # Labels, logs, versioning, dedup, dataset stats
│   │   ├── inference.py            # run_inference, IoU, video processing, batch eval
│   │   ├── drawing.py              # PIL box drawing helpers
│   │   ├── training.py             # retrain() pipeline with MLflow logging
│   │   └── mlflow_helpers.py       # All MLflow API calls
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── styles.py               # Global CSS injection
│   │   ├── header.py               # Top header bar
│   │   ├── sidebar.py              # Full sidebar (MLflow, switcher, retrain, stats)
│   │   └── canvas_editor.py        # HTML5 canvas bounding-box editor
│   │
│   └── pages/
│       ├── __init__.py
│       ├── upload.py               # Image / video / batch upload
│       ├── predict.py              # Runs inference, transitions to review
│       ├── review.py               # Show predictions, collect verdict
│       ├── edit.py                 # Canvas correction editor
│       ├── done.py                 # Treat / punishment result screen
│       ├── video_review.py         # Per-frame video review
│       ├── video_done.py           # Post-video summary
│       └── batch_report.py         # Batch processing results
│
├── requirements.txt
├── Makefile
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# or
make install
```

### 2. Configure

Open **`config/settings.py`** and set:

```python
MODEL_PATH   = r"path/to/your/best.pt"   # your starting YOLO model
FEEDBACK_DIR = r"path/to/feedback/dir"   # where images/labels will be saved
CLASS_NAMES  = ["metal", "paper", "plastic"]  # your classes
TRAINER_NAME = "Omar"                     # your name (shows in MLflow)
```

### 3. Run the app

```bash
streamlit run app.py
# or
make run
```

---

## 🔗 MLflow Setup (Team Collaboration)

### Start the server (run once on one machine)

```bash
make mlflow
# equivalent to:
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 --port 5000
```

### Connect teammates

Each team member sets in `config/settings.py`:

```python
MLFLOW_TRACKING_URI = "http://192.168.1.X:5000"  # host PC's LAN IP
TRAINER_NAME        = "YourName"                   # unique per person
```

Open the MLflow UI at `http://localhost:5000` (or the host IP) to browse all runs.

---

## 🔄 Active Learning Workflow

```
Upload image/video
       ↓
Model runs inference
       ↓
You review predictions
    ↙        ↘
CORRECT      WRONG
  ↓             ↓
+10 pts     Open canvas editor
Save to       Draw correct boxes
train set     -5 pts, save as
              hard negative
       ↓
Accumulate 50–200+ samples
       ↓
Sidebar → 🚀 Retrain Now
       ↓
New model auto-loaded
MLflow logs metrics + registers model
```

---

## 📂 Batch Dataset Mode

1. Go to **Upload → 📂 Batch Dataset**
2. Paste the path to a folder containing images + YOLO `.txt` label files
3. Supported layouts:
   - `dataset/images/` + `dataset/labels/`
   - `dataset/train/images/` + `dataset/train/labels/`
   - Flat folder (images and `.txt` side-by-side)
4. Click **🚀 Start Batch Processing**
5. Correct predictions → added to training pool automatically
6. Wrong predictions → saved as hard negatives + moved to `incorrect/`

---

## ⚙️ Training Parameters Reference

| Parameter | Description | Default |
|---|---|---|
| Epochs | Training iterations | 20 |
| Image size | Input resolution | 640 |
| Batch size | Samples per step | 4 |
| Optimizer | AdamW / Adam / SGD | AdamW |
| Initial LR | Starting learning rate | 0.001 |
| Cosine LR | Decay schedule | ✅ |
| Early stop patience | Epochs without improvement | 10 |
| Label smoothing | Regularisation | 0.05 |
| EMA | Exponential moving average | ✅ |
| Auto class weights | Balance imbalanced classes | ✅ |
| Freeze backbone | Layers to freeze (Auto = 10 if <50 samples) | Auto |

---

## 🏷️ MLflow Model Registry

After each retrain, the model is registered as `WasteDetector`. Stages:

- **None** — just registered
- **Staging** — candidate for production
- **Production** — active model (can be auto-loaded at startup)

To auto-load the Production model on startup:

```python
# config/settings.py
USE_MLFLOW_PRODUCTION_MODEL = True
```

---

## 📦 Feedback Data Layout

```
FEEDBACK_DIR/
├── images/
│   ├── train/      # training images (80% of feedback)
│   └── val/        # validation images (20%)
├── labels/
│   ├── train/      # YOLO .txt label files
│   └── val/
├── correct/        # batch mode: correctly predicted samples
├── incorrect/      # batch mode: wrong predictions (with GT labels)
├── versions/       # model snapshots before each retrain
├── retrained/      # YOLO training output (weights/best.pt here)
├── data.yaml       # auto-generated YOLO dataset config
├── feedback_log.json
└── map_history.json
```

---

## 🛠️ Requirements

- Python 3.10+
- CUDA GPU recommended for training (CPU works but is slow)
- Minimum ~10 labeled training images before first retrain
