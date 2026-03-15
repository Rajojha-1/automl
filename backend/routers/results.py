import json
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from config import settings
from utils.helpers import get_job

router = APIRouter()


@router.get("/results/{job_id}")
async def get_results(job_id: str):
    """Return the full AutoML results for a completed job."""
    _validate_id(job_id)
    job = _require_job(job_id)

    if job["status"] == "failed":
        raise HTTPException(
            status_code=500, detail=f"Job failed: {job.get('error', 'unknown error')}"
        )
    if job["status"] != "completed":
        raise HTTPException(
            status_code=409, detail=f"Job not completed yet (status: {job['status']})."
        )

    # Prefer in-memory results; fall back to file
    results = job.get("results")
    if not results:
        results_path = os.path.join(settings.MODELS_DIR, job_id, "results.json")
        if not os.path.isfile(results_path):
            raise HTTPException(status_code=404, detail="Results file not found.")
        with open(results_path, "r", encoding="utf-8") as fh:
            results = json.load(fh)

    return JSONResponse(content=results)


@router.get("/download/{job_id}/model")
async def download_model(job_id: str):
    """Download the serialised pipeline as a .pkl file."""
    _validate_id(job_id)
    job = _require_job(job_id)
    _require_completed(job)

    model_path = os.path.join(settings.MODELS_DIR, job_id, "pipeline.pkl")
    if not os.path.isfile(model_path):
        raise HTTPException(status_code=404, detail="Model file not found.")

    return FileResponse(
        path=model_path,
        media_type="application/octet-stream",
        filename=f"automl_pipeline_{job_id[:8]}.pkl",
    )


@router.get("/download/{job_id}/report")
async def download_report(job_id: str):
    """Download the results report as a JSON file."""
    _validate_id(job_id)
    job = _require_job(job_id)
    _require_completed(job)

    results_path = os.path.join(settings.MODELS_DIR, job_id, "results.json")
    if not os.path.isfile(results_path):
        raise HTTPException(status_code=404, detail="Report file not found.")

    return FileResponse(
        path=results_path,
        media_type="application/json",
        filename=f"automl_report_{job_id[:8]}.json",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_id(value: str) -> None:
    if any(c in value for c in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid ID.")


def _require_job(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


def _require_completed(job: dict) -> None:
    if job["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job not completed yet (status: {job['status']}).",
        )
