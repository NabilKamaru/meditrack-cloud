from __future__ import annotations

from collections.abc import Generator
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import DATABASE_URL

is_sqlite = DATABASE_URL.startswith("sqlite")
connect_args = {"check_same_thread": False, "timeout": 15} if is_sqlite else {}
engine_kwargs = {"connect_args": connect_args, "future": True}
if not is_sqlite:
    engine_kwargs["pool_pre_ping"] = True
engine = create_engine(DATABASE_URL, **engine_kwargs)

if is_sqlite:

    @event.listens_for(engine, "connect")
    def _configure_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


def ensure_schema_migrations(target_engine: Engine) -> None:
    """Safely add live-video, medication-reference & clinical-review columns to existing SQLite DBs."""
    if not str(target_engine.url).startswith("sqlite"):
        return
    table_migrations = {
        "users": {
            "phone_number": "VARCHAR(24)",
            "email_verified": "BOOLEAN DEFAULT 1",
            "phone_verified": "BOOLEAN DEFAULT 0",
            "google_id": "VARCHAR(128)",
            "auth_provider": "VARCHAR(24) DEFAULT 'local'",
        },
        "medications": {
            "reference_image_url": "VARCHAR(255)",
            "reference_notes": "TEXT",
        },
        "yolo_verifications": {
            "video_url": "VARCHAR(255)",
            "sent_to_doctor": "BOOLEAN DEFAULT 0",
            "sent_to_doctor_at": "DATETIME",
            "doctor_review_status": "VARCHAR(24) DEFAULT 'NOT_SENT'",
            "doctor_review_outcome": "VARCHAR(32)",
            "doctor_note": "TEXT",
            "hand_to_mouth_count": "INTEGER DEFAULT 0",
            "hand_to_mouth_duration_ms": "INTEGER DEFAULT 0",
            "vision_summary": "TEXT",
            "medication_match_status": "VARCHAR(24)",
            "medication_match_note": "TEXT",
            "retention_expires_at": "VARCHAR(10)",
        },
    }
    with target_engine.begin() as conn:
        for table, cols in table_migrations.items():
            rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            existing_cols = {r[1] for r in rows}
            for col, col_type in cols.items():
                if col not in existing_cols:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}"))


def ensure_video_columns(target_engine: Engine) -> None:
    ensure_schema_migrations(target_engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
