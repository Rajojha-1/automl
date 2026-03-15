# AutoML Studio

A full-stack Automated Machine Learning web application.  
Upload a CSV dataset, pick a target column and task type, and let the pipeline train, tune, and evaluate multiple models automatically.

---

## Features

| Feature | Details |
|---|---|
| **Dataset upload** | CSV via drag-and-drop or file picker; column-type detection; preview |
| **Preprocessing** | Median imputation (numeric), mode imputation (categorical), OneHotEncoding, StandardScaler |
| **Feature selection** | SelectKBest with F-statistic (ANOVA for classification, F-score for regression) |
| **Model selection** | LogisticRegression / Ridge, RandomForest, GradientBoosting, **XGBoost**, **LightGBM** |
| **Hyperparameter tuning** | RandomizedSearchCV (configurable iterations) on top-3 CV candidates |
| **Task types** | Binary & multi-class classification · Regression |
| **Metrics** | Accuracy, Precision, Recall, F1, ROC-AUC · MAE, MSE, RMSE, R², MAPE |
| **Visualisations** | Model comparison · Feature importance · Confusion matrix · ROC curve · Predicted vs Actual |
| **Download** | Trained `pipeline.pkl` (joblib) · JSON results report |

---

## Project Structure

```
AutoML/
├── backend/
│   ├── main.py                  # FastAPI app + static file serving
│   ├── config.py                # Settings (paths, limits, defaults)
│   ├── requirements.txt
│   ├── pipeline/
│   │   ├── preprocessor.py      # DataPreprocessor
│   │   ├── feature_selector.py  # FeatureSelector
│   │   ├── model_selector.py    # ModelSelector (CV + tuning)
│   │   └── automl.py            # AutoMLPipeline (orchestrator)
│   ├── routers/
│   │   ├── upload.py            # POST /api/upload, GET /api/dataset/{id}/info
│   │   ├── training.py          # POST /api/train, GET /api/status/{id}
│   │   └── results.py           # GET /api/results/{id}, /api/download/{id}/model|report
│   └── utils/
│       └── helpers.py           # In-memory job store
└── frontend/
    ├── index.html
    ├── css/style.css
    └── js/app.js
```

---

## Quick Start

### 1. Install Python dependencies

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the server

```bash
# from the backend/ directory
python main.py
```

The server starts on **http://localhost:8000**.  
Open that URL in a browser — the frontend is served automatically.

> **Optional:** for hot-reload during development, use `uvicorn main:app --reload`.

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/upload` | Upload a CSV file; returns `dataset_id` and column metadata |
| `GET`  | `/api/dataset/{id}/info` | Retrieve dataset metadata |
| `POST` | `/api/train` | Start AutoML training job; returns `job_id` |
| `GET`  | `/api/status/{job_id}` | Poll job status and progress (0-100%) |
| `GET`  | `/api/results/{job_id}` | Get full results JSON |
| `GET`  | `/api/download/{job_id}/model` | Download trained pipeline (.pkl) |
| `GET`  | `/api/download/{job_id}/report` | Download results report (.json) |
| `GET`  | `/api/health` | Health check |
| `GET`  | `/api/docs` | Interactive Swagger UI |

### Train request body

```json
{
  "dataset_id": "<uuid from upload>",
  "target_column": "label",
  "task_type": "classification",   // or "regression"
  "cv_folds": 5,                   // 2–10
  "n_iter": 20,                    // 5–100 (RandomizedSearchCV iterations)
  "test_size": 0.2                 // 0.1–0.5
}
```

---

## Using the Downloaded Model

```python
import joblib
import pandas as pd

payload = joblib.load("automl_pipeline_<id>.pkl")

preprocessor     = payload["preprocessor"]
feature_selector = payload["feature_selector"]
model            = payload["model"]

# New data (same schema as training CSV, without target column)
df_new = pd.read_csv("new_data.csv")

X_prep = preprocessor.transform(df_new)
X_sel  = feature_selector.transform(X_prep)
preds  = model.predict(X_sel)
print(preds)
```

---

## Configuration

Edit `backend/config.py` to adjust defaults:

| Setting | Default | Description |
|---------|---------|-------------|
| `MAX_FILE_SIZE` | 100 MB | Maximum CSV upload size |
| `MAX_CATEGORICAL_CARDINALITY` | 50 | Columns with more unique string values are dropped |
| `MAX_FEATURES_KBEST` | 30 | Maximum features passed to model training |
| `CV_FOLDS` | 5 | Default cross-validation folds |
| `N_ITER` | 20 | Default RandomizedSearchCV iterations |
| `TEST_SIZE` | 0.2 | Default train/test split ratio |

---

## Requirements

- Python 3.10+
- See `backend/requirements.txt` for package versions

XGBoost and LightGBM are optional — the pipeline detects their availability at startup and skips them gracefully if not installed.
