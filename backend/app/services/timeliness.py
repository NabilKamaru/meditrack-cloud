from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

TimelinessStatus = Literal["TEPAT_WAKTU", "TERLAMBAT", "LEBIH_AWAL"]


def ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_duration_id(minutes: int) -> str:
    mins = abs(int(minutes))
    if mins < 60:
        return f"{mins} mnt"
    hrs, rem = divmod(mins, 60)
    if rem == 0:
        return f"{hrs} jam"
    return f"{hrs} jam {rem} mnt"


def format_local_wib(dt: datetime | None = None) -> str:
    cur = dt or datetime.now()
    if cur.tzinfo is not None:
        cur = cur.astimezone()
    return cur.strftime("%d/%m/%Y · %H:%M WIB")


def timeliness_from_delay(delay_minutes: int | None) -> tuple[TimelinessStatus | None, str | None]:
    if delay_minutes is None:
        return None, None
    if delay_minutes > 15:
        return "TERLAMBAT", f"Terlambat {format_duration_id(delay_minutes)}"
    if delay_minutes < -15:
        return "LEBIH_AWAL", f"Lebih Awal {format_duration_id(delay_minutes)}"
    return "TEPAT_WAKTU", "Sesuai Jam (Tepat Waktu)"


def compute_timeliness(
    scheduled_date: str,
    target_time: str,
    sent_dt: datetime | None = None,
) -> tuple[int, TimelinessStatus, str]:
    cur = sent_dt or datetime.now()
    if cur.tzinfo is not None:
        cur = cur.astimezone().replace(tzinfo=None)
    try:
        scheduled_dt = datetime.fromisoformat(f"{scheduled_date}T{target_time}:00")
    except ValueError:
        return 0, "TEPAT_WAKTU", "Sesuai Jam (Tepat Waktu)"

    delay_minutes = int(round((cur - scheduled_dt).total_seconds() / 60.0))
    status, label = timeliness_from_delay(delay_minutes)
    assert status is not None and label is not None
    return delay_minutes, status, label


def compute_timeliness_from_db(
    scheduled_date: str,
    target_time: str,
    db_dt: datetime,
) -> tuple[int, TimelinessStatus, str]:
    """Compute timeliness for a DB-persisted UTC timestamp (SQLite strips tzinfo on readback)."""
    aware_utc = ensure_utc(db_dt)
    return compute_timeliness(scheduled_date, target_time, aware_utc)
