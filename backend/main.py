import logging
import os
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure the backend package root is on sys.path when run directly
sys.path.insert(0, os.path.dirname(__file__))

from routers import predict, results, training, upload  # noqa: E402  (must come after sys.path insert)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AutoML",
    description="Automated Machine Learning Web Application",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# Allow the frontend dev server (and same-origin requests) to reach the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# API routers
# ---------------------------------------------------------------------------
app.include_router(upload.router, prefix="/api", tags=["Upload"])
app.include_router(training.router, prefix="/api", tags=["Training"])
app.include_router(results.router, prefix="/api", tags=["Results"])
app.include_router(predict.router, prefix="/api", tags=["Predict"])


@app.get("/api/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "message": "AutoML API is running"}


# ---------------------------------------------------------------------------
# Serve the frontend (single-page application)
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend")
)

if os.path.isdir(FRONTEND_DIR):
    # Mount the frontend AFTER all API routes.
    # StaticFiles with html=True serves index.html as the SPA fallback for
    # unknown paths, and never intercepts POST/PUT/DELETE — eliminating the
    # 405 "Method Not Allowed" conflict caused by a catch-all GET route.
    app.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIR, html=True),
        name="frontend",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
