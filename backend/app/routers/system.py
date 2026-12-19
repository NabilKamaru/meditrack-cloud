from __future__ import annotations

import os
from datetime import date
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import WEIGHTS_DIR
from app.database import get_db
from app.models import User
from app.schemas import HealthResponse, RetentionCleanupOut
from app.services.med_matcher import get_ocr_ready
from app.services.realtime import realtime_manager
from app.services.retention import cleanup_expired_media
from app.services.scheduler import is_scheduler_active, run_schedule_check_once
from app.services.security import assert_clinician_access, get_auth_context
from app.services.yolo_verifier import get_yolo_status

router = APIRouter(prefix="/api/v1", tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    ready, models = get_yolo_status()
    onnx_ready = any(
        (WEIGHTS_DIR / name).exists()
        for name in ("meditrack_unified.onnx", "yolo11n.onnx", "yolo11n-pose.onnx", "meditrack_pills.onnx")
    )
    return HealthResponse(
        status="ok",
        app="MediTrack API",
        yolo_ready=ready,
        yolo_models=models,
        onnx_ready=onnx_ready,
        ocr_ready=get_ocr_ready(),
        scheduler_active=is_scheduler_active(),
        public_url=os.getenv("MEDITRACK_PUBLIC_URL", "").strip() or None,
    )


@router.post("/system/retention-cleanup", response_model=RetentionCleanupOut)
def trigger_retention_cleanup(
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> RetentionCleanupOut:
    assert_clinician_access(auth_user)
    today_iso = date.today().isoformat()
    stats = cleanup_expired_media(db, today_iso=today_iso)
    return RetentionCleanupOut(
        cleaned_records=stats["cleaned_records"],
        deleted_files=stats["deleted_files"],
        checked_date=today_iso,
    )


@router.post("/system/check-schedules")
async def trigger_schedule_check(
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> dict[str, int]:
    if auth_user is not None:
        assert_clinician_access(auth_user)
    counts, pushes = run_schedule_check_once(db)
    for uid, evt, payload in pushes:
        await realtime_manager.push_to_user(uid, evt, payload)
    return counts
