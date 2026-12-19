from __future__ import annotations

from datetime import date, timedelta
from sqlalchemy.orm import Session

from app.models import DoseLog, Medication
from app.schemas import AdherenceDayPoint, AdherenceTrendOut


def compute_adherence_trends(
    db: Session, patient_id: int, reference_date: str | None = None
) -> AdherenceTrendOut:
    """Deterministic daily, 7-day, and 30-day adherence stats + 7-day chart series."""
    ref = date.fromisoformat(reference_date) if reference_date else date.today()
    start_30 = (ref - timedelta(days=29)).isoformat()
    end_iso = ref.isoformat()

    active_meds_count = (
        db.query(Medication)
        .filter(Medication.patient_id == patient_id, Medication.is_active.is_(True))
        .count()
    )
    logs = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id == patient_id,
            DoseLog.scheduled_for_date >= start_30,
            DoseLog.scheduled_for_date <= end_iso,
        )
        .all()
    )

    by_day: dict[str, list[DoseLog]] = {}
    for l in logs:
        by_day.setdefault(l.scheduled_for_date, []).append(l)

    day_names = ["Min", "Sen", "Sel", "Rab", "Kam", "Jum", "Sab"]

    def _window_stats(days_back: int) -> tuple[int, int]:
        completed_sum = 0
        expected_sum = 0
        for offset in range(days_back):
            d_iso = (ref - timedelta(days=offset)).isoformat()
            d_logs = by_day.get(d_iso, [])
            if not d_logs and offset > 0:
                continue
            finished = [l for l in d_logs if l.status != "PENDING"] if offset == 0 else d_logs
            comp = sum(1 for l in finished if l.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL"))
            exp = len(finished) if finished else (active_meds_count if offset == 0 else 0)
            completed_sum += comp
            expected_sum += exp
        return completed_sum, expected_sum

    d_comp, d_exp = _window_stats(1)
    w_comp, w_exp = _window_stats(7)
    m_comp, m_exp = _window_stats(30)

    series: list[AdherenceDayPoint] = []
    for offset in range(6, -1, -1):
        d_obj = ref - timedelta(days=offset)
        d_iso = d_obj.isoformat()
        d_logs = by_day.get(d_iso, [])
        finished = [l for l in d_logs if l.status != "PENDING"] if offset == 0 else d_logs
        comp = sum(1 for l in finished if l.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL"))
        exp = len(finished)
        pct = int(round((comp / exp) * 100)) if exp > 0 else 100
        # weekday(): Monday=0..Sunday=6 -> map to Indonesian dayNames
        py_wd = (d_obj.weekday() + 1) % 7
        series.append(
            AdherenceDayPoint(
                date=d_iso,
                label=f"{day_names[py_wd]} {d_obj.day}",
                completed=comp,
                expected=exp,
                percent=pct,
            )
        )

    return AdherenceTrendOut(
        daily_percent=int(round((d_comp / d_exp) * 100)) if d_exp > 0 else 100,
        weekly_7d_percent=int(round((w_comp / w_exp) * 100)) if w_exp > 0 else 100,
        monthly_30d_percent=int(round((m_comp / m_exp) * 100)) if m_exp > 0 else 100,
        daily_completed=d_comp,
        daily_expected=d_exp,
        weekly_completed=w_comp,
        weekly_expected=w_exp,
        monthly_completed=m_comp,
        monthly_expected=m_exp,
        last_7_days=series,
    )
