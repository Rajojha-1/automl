import io
import os

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from config import settings

router = APIRouter()


@router.post("/predict/{job_id}")
async def generate_predictions(
    job_id: str,
    file: UploadFile = File(...),
    id_columns: str = Form(default=""),   # comma-separated column names to carry through to output
):
    """
    Upload a test CSV and generate predictions using the trained pipeline.

    - `job_id`    – the job whose model should be used
    - `file`      – test CSV (does NOT need a target column)
    - `id_columns`– comma-separated column names to keep in the submission
                    (e.g. "Id,PassengerId"). Leave empty to use row index.

    Returns JSON with a preview of predictions and saves submission.csv for download.
    """
    # ── Validate job id ────────────────────────────────────────────────────
    if any(c in job_id for c in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid job_id.")

    model_path = os.path.join(settings.MODELS_DIR, job_id, "pipeline.pkl")
    if not os.path.isfile(model_path):
        raise HTTPException(
            status_code=404,
            detail="Trained model not found. Please complete training first.",
        )

    # ── Validate file ──────────────────────────────────────────────────────
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum allowed size is "
                   f"{settings.MAX_FILE_SIZE // (1024 * 1024)} MB.",
        )

    # ── Parse CSV ──────────────────────────────────────────────────────────
    try:
        df_test = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df_test.empty:
        raise HTTPException(status_code=400, detail="The uploaded test CSV is empty.")

    # ── Load pipeline ──────────────────────────────────────────────────────
    try:
        payload = joblib.load(model_path)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load model: {exc}"
        ) from exc

    preprocessor     = payload["preprocessor"]
    feature_selector = payload["feature_selector"]
    model            = payload["model"]
    task_type        = payload.get("task_type", "classification")

    # ── Identify ID / carry-through columns ────────────────────────────────
    id_col_list = [c.strip() for c in id_columns.split(",") if c.strip()]
    # Only keep columns that actually exist in the test CSV
    id_col_list = [c for c in id_col_list if c in df_test.columns]

    # Build the feature matrix (drop any id columns so they don't confuse the model)
    df_features = df_test.drop(columns=id_col_list, errors="ignore")

    # ── Apply preprocessing + feature selection ────────────────────────────
    try:
        X = preprocessor.transform(df_features)
        X = feature_selector.transform(X)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Error transforming test data: {exc}. "
                   "Make sure the test CSV has the same feature columns as the training CSV.",
        ) from exc

    # ── Predict ────────────────────────────────────────────────────────────
    try:
        raw_preds = model.predict(X)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    # Decode labels back for classification
    if task_type == "classification" and preprocessor.label_encoder is not None:
        preds = preprocessor.inverse_transform_target(raw_preds)
    else:
        preds = raw_preds

    # ── Build submission DataFrame ─────────────────────────────────────────
    submission = pd.DataFrame()

    if id_col_list:
        for col in id_col_list:
            submission[col] = df_test[col].values
    else:
        submission["id"] = range(len(preds))

    submission["prediction"] = preds

    # ── Persist submission.csv ─────────────────────────────────────────────
    results_dir = os.path.join(settings.MODELS_DIR, job_id)
    os.makedirs(results_dir, exist_ok=True)
    submission_path = os.path.join(results_dir, "submission.csv")
    submission.to_csv(submission_path, index=False)

    # ── Return preview ─────────────────────────────────────────────────────
    preview_rows = submission.head(10).fillna("").astype(str).to_dict(orient="records")
    unique_preds = list(map(str, np.unique(preds[:1000]).tolist()))

    return JSONResponse(
        content={
            "n_rows": len(submission),
            "columns": list(submission.columns),
            "preview": preview_rows,
            "unique_predictions": unique_preds[:30],
            "task_type": task_type,
        },
        status_code=200,
    )


@router.get("/download/{job_id}/submission")
async def download_submission(job_id: str):
    """Download the generated submission.csv."""
    if any(c in job_id for c in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid job_id.")

    submission_path = os.path.join(settings.MODELS_DIR, job_id, "submission.csv")
    if not os.path.isfile(submission_path):
        raise HTTPException(
            status_code=404,
            detail="No submission file found. Generate predictions first.",
        )

    return FileResponse(
        path=submission_path,
        media_type="text/csv",
        filename=f"submission_{job_id[:8]}.csv",
    )
