from __future__ import annotations

from datetime import date
from pathlib import Path
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.config import FRAMES_DIR, STATIC_DIR, VIDEOS_DIR
from app.models import AuditLog, DoseLog, User, YoloVerification


def _safe_delete_static_file(url: str | None) -> bool:
    if not url:
        return False
    clean = url.lstrip("/")
    if clean.startswith("static/"):
        clean = clean[len("static/"):]
    candidate = (STATIC_DIR / clean).resolve()
    allowed_roots = (VIDEOS_DIR.resolve(), FRAMES_DIR.resolve())
    if not any(candidate.is_relative_to(root) for root in allowed_roots):
        return False
    if candidate.exists() and candidate.is_file():
        candidate.unlink(missing_ok=True)
        return True
    return False


def cleanup_expired_media(db: Session, today_iso: str | None = None) -> dict[str, int]:
    """Delete video and frame evidence whose 30-day retention_expires_at has passed."""
    cutoff = today_iso or date.today().isoformat()
    expired_rows = (
        db.query(YoloVerification)
        .filter(
            YoloVerification.retention_expires_at.isnot(None),
            YoloVerification.retention_expires_at < cutoff,
            or_(
                YoloVerification.video_url.isnot(None),
                YoloVerification.annotated_frame_url.isnot(None),
            ),
        )
        .all()
    )

    cleaned_records = 0
    deleted_files = 0
    fallback_user = db.query(User).order_by(User.id.asc()).first()
    for row in expired_rows:
        if _safe_delete_static_file(row.video_url):
            deleted_files += 1
        if _safe_delete_static_file(row.annotated_frame_url):
            deleted_files += 1
        row.video_url = None
        row.annotated_frame_url = None
        cleaned_records += 1
        dose_row = db.query(DoseLog).filter(DoseLog.id == row.dose_log_id).first()
        actor_uid = dose_row.patient_id if dose_row else (fallback_user.id if fallback_user else None)
        if actor_uid is not None:
            db.add(
                AuditLog(
                    actor_id=actor_uid,
                    actor_role="system",
                    action="RETENTION_CLEANUP",
                    target_type="yolo_verification",
                    target_id=row.id,
                    details=f"Media bukti dihapus otomatis setelah retensi berakhir ({row.retention_expires_at}).",
                )
            )

    if cleaned_records > 0:
        db.commit()
    return {"cleaned_records": cleaned_records, "deleted_files": deleted_files}
