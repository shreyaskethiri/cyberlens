"""
FastAPI Main Application.
Digital Video Forensics & CCTV Enhancement Platform (PS-09).
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from cctv_forensics.shared.config import settings
from cctv_forensics.database.session import init_db
from cctv_forensics.api.routes import (
    intake,
    streams,
    timeline,
    continuity,
    recipes,
    execution,
    verification,
    operations,
    integrated,
)

# Initialize database tables and triggers
init_db()

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Forensic-grade video enhancement platform implementing M1 (Ingestion & Normalization), "
        "M2 (Evidence Integrity & Cryptographic Chain of Custody), and M3 (Non-Destructive Processing Engine) "
        "complying with Section 63 of Bharatiya Sakshya Adhiniyam (BSA), 2023."
    ),
    version="1.0.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

# CORS: never combine wildcard origins with allow_credentials=True.
_cors_env = [origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_env,
    allow_credentials=bool(_cors_env),
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# Mount Routers
app.include_router(intake.router, prefix=settings.API_V1_STR)
app.include_router(streams.router, prefix=settings.API_V1_STR)
app.include_router(timeline.router, prefix=settings.API_V1_STR)
app.include_router(continuity.router, prefix=settings.API_V1_STR)
app.include_router(recipes.router, prefix=settings.API_V1_STR)
app.include_router(execution.router, prefix=settings.API_V1_STR)
app.include_router(verification.router, prefix=settings.API_V1_STR)
app.include_router(operations.router, prefix=settings.API_V1_STR)
app.include_router(integrated.router, prefix=settings.API_V1_STR)


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "HEALTHY",
        "service": settings.PROJECT_NAME,
        "pinned_decoder": settings.PINNED_DECODER_VERSION
    }

