from __future__ import annotations

from datetime import date
from sqlalchemy.orm import Session

from app.models import DoseLog, Medication

SLOT_ORDER = {"Pagi": 0, "Siang": 1, "Malam": 2}


def ensure_daily_dose_logs(db: Session, patient_id: int, target_date: str | None = None) -> list[DoseLog]:
    """Ensure every active medication of a patient has a DoseLog row for target_date."""
    day_str = target_date or date.today().isoformat()
    active_meds = (
        db.query(Medication)
        .filter(Medication.patient_id == patient_id, Medication.is_active.is_(True))
        .all()
    )
    existing_logs = (
        db.query(DoseLog)
        .filter(DoseLog.patient_id == patient_id, DoseLog.scheduled_for_date == day_str)
        .all()
    )
    by_med_id = {log.medication_id: log for log in existing_logs}
    created = False
    for med in active_meds:
        effective_time = med.adaptive_time or med.scheduled_time
        if med.id not in by_med_id:
            log = DoseLog(
                medication_id=med.id,
                patient_id=patient_id,
                scheduled_for_date=day_str,
                target_time=effective_time,
                status="PENDING",
                confirmation_method="NONE",
            )
            db.add(log)
            by_med_id[med.id] = log
            created = True
        else:
            log = by_med_id[med.id]
            if log.status == "PENDING" and log.target_time != effective_time:
                log.target_time = effective_time
                created = True

    if created:
        db.commit()
        for log in by_med_id.values():
            db.refresh(log)

    active_ids = {m.id for m in active_meds}
    med_map = {m.id: m for m in active_meds}
    logs = [log for med_id, log in by_med_id.items() if med_id in active_ids]
    logs.sort(key=lambda l: (SLOT_ORDER.get(med_map[l.medication_id].slot_label, 9), l.target_time))
    return logs
