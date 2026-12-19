from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

import app.database as db_module
from app.models import ClinicianPatient, DoseLog, Medication, Notification, User
from app.services.dose_sync import ensure_daily_dose_logs
from app.services.realtime import realtime_manager
from app.services.retention import cleanup_expired_media

_scheduler_task: asyncio.Task[Any] | None = None
_scheduler_running = False


def is_scheduler_active() -> bool:
    return _scheduler_running and _scheduler_task is not None and not _scheduler_task.done()


def _parse_hhmm_minutes(hhmm: str) -> int | None:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh * 60 + mm


def run_schedule_check_once(
    db: Session,
    now_dt: datetime | None = None,
) -> tuple[dict[str, int], list[tuple[int, str, dict[str, Any]]]]:
    """Evaluate today's PENDING doses against wall-clock time and emit due/overdue notifications once per dose/day."""
    cur_dt = now_dt or datetime.now()
    today_iso = cur_dt.date().isoformat()
    now_min = cur_dt.hour * 60 + cur_dt.minute

    patients = db.query(User).filter(User.role == "patient").all()
    if not patients:
        return {"due_created": 0, "overdue_created": 0, "clinician_alerts": 0}, []

    existing_today = (
        db.query(Notification)
        .filter(
            Notification.category.in_(["DOSE_DUE", "DOSE_OVERDUE", "PATIENT_OVERDUE"]),
            Notification.related_dose_log_id.isnot(None),
        )
        .all()
    )
    sent_keys = {(n.user_id, n.category, n.related_dose_log_id) for n in existing_today}

    clinician_links = db.query(ClinicianPatient).all()
    clinician_by_patient: dict[int, list[int]] = {}
    for cp in clinician_links:
        clinician_by_patient.setdefault(cp.patient_id, []).append(cp.clinician_id)

    due_created = 0
    overdue_created = 0
    clinician_alerts = 0
    ws_pushes: list[tuple[int, str, dict[str, Any]]] = []

    for patient in patients:
        logs = ensure_daily_dose_logs(db, patient.id, today_iso)
        meds = {
            m.id: m
            for m in db.query(Medication).filter(Medication.patient_id == patient.id).all()
        }
        for log in logs:
            if log.status != "PENDING":
                continue
            med = meds.get(log.medication_id)
            if not med:
                continue
            target_min = _parse_hhmm_minutes(log.target_time)
            if target_min is None:
                continue
            diff_min = now_min - target_min
            if diff_min < 0:
                continue

            if diff_min < 30:
                key = (patient.id, "DOSE_DUE", log.id)
                if key not in sent_keys:
                    msg = (
                        f"Sekarang jadwal minum {med.name} ({med.dosage}) pukul {log.target_time}. "
                        "Segera verifikasi minum obat."
                    )
                    db.add(
                        Notification(
                            user_id=patient.id,
                            title="Waktunya Minum Obat",
                            message=msg,
                            category="DOSE_DUE",
                            related_dose_log_id=log.id,
                        )
                    )
                    sent_keys.add(key)
                    due_created += 1
                    ws_pushes.append(
                        (
                            patient.id,
                            "dose_due",
                            {
                                "dose_log_id": log.id,
                                "medication_name": med.name,
                                "target_time": log.target_time,
                                "message": msg,
                            },
                        )
                    )
            else:
                key = (patient.id, "DOSE_OVERDUE", log.id)
                if key not in sent_keys:
                    msg = (
                        f"Jadwal {med.name} ({med.dosage}) pukul {log.target_time} sudah terlewat "
                        f"{diff_min} menit. Segera minum obat atau catat alasan."
                    )
                    db.add(
                        Notification(
                            user_id=patient.id,
                            title="Peringatan: Obat Terlewat",
                            message=msg,
                            category="DOSE_OVERDUE",
                            related_dose_log_id=log.id,
                        )
                    )
                    sent_keys.add(key)
                    overdue_created += 1
                    ws_pushes.append(
                        (
                            patient.id,
                            "dose_overdue",
                            {
                                "dose_log_id": log.id,
                                "medication_name": med.name,
                                "target_time": log.target_time,
                                "overdue_minutes": diff_min,
                                "message": msg,
                            },
                        )
                    )

                if diff_min >= 60:
                    for doc_id in clinician_by_patient.get(patient.id, []):
                        ckey = (doc_id, "PATIENT_OVERDUE", log.id)
                        if ckey not in sent_keys:
                            cmsg = (
                                f"{patient.name} belum memverifikasi {med.name} ({log.target_time}), "
                                f"terlewat {diff_min} menit."
                            )
                            db.add(
                                Notification(
                                    user_id=doc_id,
                                    title=f"Obat Terlewat: {patient.name}",
                                    message=cmsg,
                                    category="PATIENT_OVERDUE",
                                    related_dose_log_id=log.id,
                                )
                            )
                            sent_keys.add(ckey)
                            clinician_alerts += 1
                            ws_pushes.append(
                                (
                                    doc_id,
                                    "patient_dose_overdue",
                                    {
                                        "patient_id": patient.id,
                                        "patient_name": patient.name,
                                        "dose_log_id": log.id,
                                        "overdue_minutes": diff_min,
                                        "message": cmsg,
                                    },
                                )
                            )

    if due_created or overdue_created or clinician_alerts:
        db.commit()

    return (
        {
            "due_created": due_created,
            "overdue_created": overdue_created,
            "clinician_alerts": clinician_alerts,
        },
        ws_pushes,
    )


async def _scheduler_loop() -> None:
    global _scheduler_running
    _scheduler_running = True
    ticks = 0
    while _scheduler_running:
        try:
            db = db_module.SessionLocal()
            try:
                if ticks % 720 == 0:  # On startup and roughly every 6 hours
                    cleanup_expired_media(db)
                _counts, pushes = run_schedule_check_once(db)
            finally:
                db.close()

            for uid, evt, payload in pushes:
                await realtime_manager.push_to_user(uid, evt, payload)
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        ticks += 1
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            break


def start_background_scheduler() -> None:
    global _scheduler_task, _scheduler_running
    if _scheduler_task is None or _scheduler_task.done():
        _scheduler_running = True
        _scheduler_task = asyncio.create_task(_scheduler_loop())


async def stop_background_scheduler() -> None:
    global _scheduler_task, _scheduler_running
    _scheduler_running = False
    if _scheduler_task is not None and not _scheduler_task.done():
        _scheduler_task.cancel()
        try:
            await _scheduler_task
        except asyncio.CancelledError:
            pass
    _scheduler_task = None
