from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    phone_number: Mapped[str | None] = mapped_column(String(24), unique=True, index=True, nullable=True)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    phone_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    google_id: Mapped[str | None] = mapped_column(String(128), unique=True, index=True, nullable=True)
    auth_provider: Mapped[str] = mapped_column(String(24), default="local")
    password_hash: Mapped[str] = mapped_column(String(128))
    role: Mapped[str] = mapped_column(String(24), index=True)  # "patient" | "clinician"
    chronic_condition: Mapped[str | None] = mapped_column(String(200), nullable=True)
    risk_level: Mapped[str] = mapped_column(String(24), default="STABLE")  # HIGH | ATTENTION | STABLE
    points: Mapped[int] = mapped_column(Integer, default=0)
    streak_days: Mapped[int] = mapped_column(Integer, default=0)
    last_completed_date: Mapped[str | None] = mapped_column(String(10), nullable=True)  # YYYY-MM-DD
    last_dose_date_today: Mapped[str | None] = mapped_column(String(10), nullable=True)  # YYYY-MM-DD
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    medications: Mapped[list["Medication"]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    dose_logs: Mapped[list["DoseLog"]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )


class ClinicianPatient(Base):
    __tablename__ = "clinician_patients"
    __table_args__ = (UniqueConstraint("clinician_id", "patient_id", name="uq_clinician_patient"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    clinician_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)


class Medication(Base):
    __tablename__ = "medications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    dosage: Mapped[str] = mapped_column(String(80))
    slot_label: Mapped[str] = mapped_column(String(24))  # Pagi | Siang | Malam
    scheduled_time: Mapped[str] = mapped_column(String(5))  # HH:MM
    adaptive_time: Mapped[str | None] = mapped_column(String(5), nullable=True)  # HH:MM
    meal_rule: Mapped[str] = mapped_column(String(40))  # Sebelum Makan | Sesudah Makan | Bebas
    clinical_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_image_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reference_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped["User"] = relationship(back_populates="medications")
    dose_logs: Mapped[list["DoseLog"]] = relationship(
        back_populates="medication", cascade="all, delete-orphan"
    )


class DoseLog(Base):
    __tablename__ = "dose_logs"
    __table_args__ = (
        UniqueConstraint("medication_id", "scheduled_for_date", name="uq_med_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    medication_id: Mapped[int] = mapped_column(
        ForeignKey("medications.id", ondelete="CASCADE"), index=True
    )
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    scheduled_for_date: Mapped[str] = mapped_column(String(10), index=True)  # YYYY-MM-DD
    target_time: Mapped[str] = mapped_column(String(5))  # HH:MM
    status: Mapped[str] = mapped_column(
        String(24), default="PENDING"
    )  # PENDING | VERIFIED_YOLO | CONFIRMED_MANUAL | MISSED
    confirmation_method: Mapped[str] = mapped_column(String(16), default="NONE")  # YOLO | MANUAL | NONE
    delay_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    miss_reason_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    miss_reason_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    logged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    medication: Mapped["Medication"] = relationship(back_populates="dose_logs")
    patient: Mapped["User"] = relationship(back_populates="dose_logs")
    yolo_verification: Mapped["YoloVerification | None"] = relationship(
        back_populates="dose_log", uselist=False, cascade="all, delete-orphan"
    )


class YoloVerification(Base):
    __tablename__ = "yolo_verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dose_log_id: Mapped[int] = mapped_column(
        ForeignKey("dose_logs.id", ondelete="CASCADE"), unique=True, index=True
    )
    status: Mapped[str] = mapped_column(String(24))  # VERIFIED | UNCERTAIN | NOT_DETECTED
    presence_score: Mapped[float] = mapped_column(Float, default=0.0)
    gesture_score: Mapped[float] = mapped_column(Float, default=0.0)
    object_score: Mapped[float] = mapped_column(Float, default=0.0)
    overall_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    detected_objects_json: Mapped[str] = mapped_column(Text, default="[]")
    annotated_frame_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    video_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    sent_to_doctor: Mapped[bool] = mapped_column(Boolean, default=False)
    sent_to_doctor_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    doctor_review_status: Mapped[str] = mapped_column(String(24), default="NOT_SENT")
    doctor_review_outcome: Mapped[str | None] = mapped_column(String(32), nullable=True)
    doctor_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    hand_to_mouth_count: Mapped[int] = mapped_column(Integer, default=0)
    hand_to_mouth_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    vision_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    medication_match_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    medication_match_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    retention_expires_at: Mapped[str | None] = mapped_column(String(10), nullable=True)
    processing_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    dose_log: Mapped["DoseLog"] = relationship(back_populates="yolo_verification")


class AiRecommendation(Base):
    __tablename__ = "ai_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    medication_id: Mapped[int | None] = mapped_column(
        ForeignKey("medications.id", ondelete="SET NULL"), nullable=True
    )
    risk_score: Mapped[int] = mapped_column(Integer, default=0)
    pattern_summary: Mapped[str] = mapped_column(Text)
    top_miss_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    recommended_time: Mapped[str | None] = mapped_column(String(5), nullable=True)
    intervention_message: Mapped[str] = mapped_column(Text)
    is_applied: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Mission(Base):
    __tablename__ = "missions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(160))
    description: Mapped[str] = mapped_column(Text)
    target_count: Mapped[int] = mapped_column(Integer, default=1)
    points_reward: Mapped[int] = mapped_column(Integer, default=15)


class UserMission(Base):
    __tablename__ = "user_missions"
    __table_args__ = (
        UniqueConstraint("user_id", "mission_id", "mission_date", name="uq_user_mission_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    mission_id: Mapped[int] = mapped_column(ForeignKey("missions.id", ondelete="CASCADE"), index=True)
    mission_date: Mapped[str] = mapped_column(String(10), index=True)  # YYYY-MM-DD
    progress_count: Mapped[int] = mapped_column(Integer, default=0)
    is_completed: Mapped[bool] = mapped_column(Boolean, default=False)


class Badge(Base):
    __tablename__ = "badges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(120))
    criteria_description: Mapped[str] = mapped_column(Text)


class UserBadge(Base):
    __tablename__ = "user_badges"
    __table_args__ = (UniqueConstraint("user_id", "badge_id", name="uq_user_badge"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    badge_id: Mapped[int] = mapped_column(ForeignKey("badges.id", ondelete="CASCADE"), index=True)
    unlocked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EducationArticle(Base):
    __tablename__ = "education_articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(80))
    trigger_reason_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    summary: Mapped[str] = mapped_column(Text)
    body_markdown: Mapped[str] = mapped_column(Text)
    read_minutes: Mapped[int] = mapped_column(Integer, default=3)


class UserArticleRead(Base):
    __tablename__ = "user_article_reads"
    __table_args__ = (UniqueConstraint("user_id", "article_id", name="uq_user_article"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    article_id: Mapped[int] = mapped_column(
        ForeignKey("education_articles.id", ondelete="CASCADE"), index=True
    )
    read_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(160))
    message: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(40), default="INFO")
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    related_dose_log_id: Mapped[int | None] = mapped_column(
        ForeignKey("dose_logs.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConsentRecord(Base):
    __tablename__ = "consent_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    dose_log_id: Mapped[int | None] = mapped_column(
        ForeignKey("dose_logs.id", ondelete="SET NULL"), nullable=True
    )
    consent_type: Mapped[str] = mapped_column(String(40))
    granted: Mapped[bool] = mapped_column(Boolean, default=True)
    consent_text: Mapped[str] = mapped_column(Text)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    actor_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    actor_role: Mapped[str] = mapped_column(String(24))
    action: Mapped[str] = mapped_column(String(64))
    target_type: Mapped[str] = mapped_column(String(40))
    target_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    details: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AuthVerificationCode(Base):
    __tablename__ = "auth_verification_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    target: Mapped[str] = mapped_column(String(160), index=True)
    channel: Mapped[str] = mapped_column(String(16))  # "email" | "phone"
    purpose: Mapped[str] = mapped_column(String(32), index=True)  # "EMAIL_VERIFY" | "PHONE_LOGIN"
    code_hash: Mapped[str] = mapped_column(String(128))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
