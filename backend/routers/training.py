import json
import logging
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config import settings
from pipeline.automl import AutoMLPipeline
from utils.helpers import create_job, get_job, update_job

router = APIRouter()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    task_type: str = Field(..., pattern="^(classification|regression)$")
    cv_folds: int = Field(default=5, ge=2, le=10)
    n_iter: int = Field(default=20, ge=5, le=100)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)

    @field_validator("dataset_id")
    @classmethod
    def _no_traversal(cls, v: str) -> str:
        if any(c in v for c in ("/", "\\", "..")):
            raise ValueError("Invalid dataset_id.")
        return v


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/train")
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """Start an AutoML training job and return the job_id immediately."""
    dataset_path = os.path.join(settings.UPLOAD_DIR, f"{request.dataset_id}.csv")
    if not os.path.isfile(dataset_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")

    job_id = create_job(request.dataset_id, request.model_dump())
    background_tasks.add_task(_run_training, job_id, request)

    return JSONResponse(
        content={"job_id": job_id, "status": "pending", "message": "Training job started."},
        status_code=202,
    )


@router.get("/status/{job_id}")
async def get_status(job_id: str):
    """Poll job status and progress."""
    if "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return JSONResponse(
        {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "created_at": job["created_at"],
            "completed_at": job.get("completed_at"),
            "error": job.get("error"),
        }
    )


# ---------------------------------------------------------------------------
# Background training task (sync → runs in FastAPI's thread pool)
# ---------------------------------------------------------------------------

def _run_training(job_id: str, request: TrainRequest) -> None:
    try:
        update_job(job_id, status="running", progress=2, message="Loading dataset…")

        dataset_path = os.path.join(settings.UPLOAD_DIR, f"{request.dataset_id}.csv")
        df = pd.read_csv(dataset_path)

        if request.target_column not in df.columns:
            raise ValueError(
                f"Target column '{request.target_column}' not found in the dataset."
            )

        df = df.dropna(subset=[request.target_column])
        if len(df) < 10:
            raise ValueError(
                "Not enough data after removing rows with missing target values (minimum 10)."
            )

        def progress_callback(message: str, progress: int) -> None:
            update_job(job_id, message=message, progress=progress, status="running")

        pipeline = AutoMLPipeline(
            task_type=request.task_type,
            test_size=request.test_size,
            cv_folds=request.cv_folds,
            n_iter=request.n_iter,
        )

        results = pipeline.run(df, request.target_column, progress_callback)

        update_job(job_id, message="Saving model…", progress=95)
        model_path = pipeline.save(job_id)
        results["model_path"] = model_path

        # Persist results to disk
        results_dir = os.path.join(settings.MODELS_DIR, job_id)
        os.makedirs(results_dir, exist_ok=True)
        results_serialisable = _make_serialisable(results)
        with open(os.path.join(results_dir, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(results_serialisable, fh)

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Training completed successfully!",
            completed_at=datetime.utcnow().isoformat(),
            results=results_serialisable,
        )

    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed for job %s", job_id)
        update_job(
            job_id,
            status="failed",
            progress=0,
            message=f"Training failed: {exc}",
            error=str(exc),
            completed_at=datetime.utcnow().isoformat(),
        )


# ---------------------------------------------------------------------------
# Serialisation helper
# ---------------------------------------------------------------------------

def _make_serialisable(obj: Any) -> Any:
    """Recursively convert NumPy/pandas types to JSON-native Python types."""
    if isinstance(obj, dict):
        return {k: _make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serialisable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    return str(obj)
