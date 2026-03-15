import io
import json
import os
import uuid

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from config import settings

router = APIRouter()

_ALLOWED_CONTENT_TYPES = {"text/csv", "application/csv", "application/octet-stream", "text/plain"}


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Accept a CSV file upload.
    Returns dataset metadata (column info, preview rows) and a dataset_id
    that must be passed to /train.
    """
    # ---- Basic validation ----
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

    # ---- Parse ----
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty.")
    if len(df.columns) < 2:
        raise HTTPException(
            status_code=400, detail="Dataset must contain at least 2 columns."
        )

    # ---- Persist raw file ----
    dataset_id = str(uuid.uuid4())
    file_path = os.path.join(settings.UPLOAD_DIR, f"{dataset_id}.csv")
    with open(file_path, "wb") as fh:
        fh.write(content)

    # ---- Build column metadata ----
    columns_info = []
    for col in df.columns:
        n_missing = int(df[col].isnull().sum())
        n_unique = int(df[col].nunique())
        dtype_str = str(df[col].dtype)

        if df[col].dtype.kind in ("i", "f"):
            col_type = "numeric"
        elif n_unique <= 20:
            col_type = "categorical"
        else:
            col_type = "text"

        columns_info.append(
            {
                "name": col,
                "dtype": dtype_str,
                "type": col_type,
                "n_unique": n_unique,
                "n_missing": n_missing,
                "missing_pct": round(n_missing / max(len(df), 1) * 100, 2),
            }
        )

    meta = {
        "dataset_id": dataset_id,
        "filename": filename,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": columns_info,
        "preview": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }

    meta_path = os.path.join(settings.UPLOAD_DIR, f"{dataset_id}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    return JSONResponse(content=meta, status_code=201)


@router.get("/dataset/{dataset_id}/info")
async def get_dataset_info(dataset_id: str):
    """Return previously uploaded dataset metadata."""
    # Sanitise path component to prevent directory traversal
    if "/" in dataset_id or "\\" in dataset_id or ".." in dataset_id:
        raise HTTPException(status_code=400, detail="Invalid dataset_id.")

    meta_path = os.path.join(settings.UPLOAD_DIR, f"{dataset_id}_meta.json")
    if not os.path.isfile(meta_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")

    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    return JSONResponse(content=meta)
