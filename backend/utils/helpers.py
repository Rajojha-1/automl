import uuid
from typing import Dict, Any
from datetime import datetime

# In-memory job store (sufficient for single-process development server)
jobs: Dict[str, Dict[str, Any]] = {}


def create_job(dataset_id: str, config: dict) -> str:
    """Create a new training job and return its ID."""
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "job_id": job_id,
        "dataset_id": dataset_id,
        "config": config,
        "status": "pending",
        "progress": 0,
        "message": "Job created, waiting to start…",
        "created_at": datetime.utcnow().isoformat(),
        "completed_at": None,
        "results": None,
        "error": None,
    }
    return job_id


def get_job(job_id: str) -> Dict[str, Any]:
    """Retrieve a job by ID."""
    return jobs.get(job_id)


def update_job(job_id: str, **kwargs) -> None:
    """Update fields of an existing job."""
    if job_id in jobs:
        jobs[job_id].update(kwargs)


def generate_id() -> str:
    return str(uuid.uuid4())
