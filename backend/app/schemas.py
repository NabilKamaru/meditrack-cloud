from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app: str
    yolo_ready: bool
    yolo_models: list[str]
    onnx_ready: bool = False
    ocr_ready: bool = False
    scheduler_active: bool = False
    public_url: str | None = None


class DemoAccountOut(BaseModel):
    id: int
    user_code: str
    name: str
    email: str
    phone_number: str | None = None
    role: Literal["patient", "clinician"]
    subtitle: str
    risk_level: str
    demo_password: str = "demo123"


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1)
    password: str = Field(default="demo123")
    role: Literal["patient", "clinician"] | None = None


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=4, max_length=160)
    phone_number: str | None = Field(default=None, max_length=24)
    password: str = Field(default="demo123", min_length=4, max_length=64)
    role: Literal["patient", "clinician"] = "patient"
    chronic_condition: str | None = Field(default="Hipertensi Kronis", max_length=200)


class UserOut(BaseModel):
    id: int
    user_code: str
    name: str
    email: str
    phone_number: str | None = None
    email_verified: bool = True
    phone_verified: bool = False
    auth_provider: str = "local"
    role: str
    chronic_condition: str | None = None
    risk_level: str
    points: int
    streak_days: int
    flame_status: Literal["NO_FLAME", "GRAY_PENDING", "LIT"]


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str | None = None
    token_type: str = "bearer"
    user: UserOut
    verification_sent: bool = False
    delivery_mode: str | None = None
    dev_otp_code: str | None = None


class GoogleLoginRequest(BaseModel):
    id_token: str | None = None
    email: str | None = None
    name: str | None = None
    google_id: str | None = None
    role: Literal["patient", "clinician"] = "patient"


class PhoneOtpRequest(BaseModel):
    phone_number: str = Field(..., min_length=8, max_length=24)
    role: Literal["patient", "clinician"] | None = None


class PhoneOtpVerifyRequest(BaseModel):
    phone_number: str = Field(..., min_length=8, max_length=24)
    code: str = Field(..., min_length=4, max_length=10)
    role: Literal["patient", "clinician"] = "patient"
    name: str | None = Field(default=None, max_length=120)
    chronic_condition: str | None = Field(default="Hipertensi Kronis", max_length=200)


class EmailVerificationSendRequest(BaseModel):
    email: str | None = Field(default=None, max_length=160)


class EmailVerificationConfirmRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    code: str = Field(..., min_length=4, max_length=10)


class OtpDispatchResponse(BaseModel):
    sent: bool
    already_verified: bool = False
    target: str
    channel: Literal["email", "phone"]
    delivery_mode: str
    expires_in_seconds: int = 600
    is_new_user: bool = False
    message: str
    dev_otp_code: str | None = None


class AuthProvidersOut(BaseModel):
    google_oauth_configured: bool
    smtp_configured: bool
    phone_otp_enabled: bool = True
    email_verification_enabled: bool = True


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(..., min_length=10)


class RetentionCleanupOut(BaseModel):
    cleaned_records: int
    deleted_files: int
    checked_date: str


class FlameStateOut(BaseModel):
    status: Literal["NO_FLAME", "GRAY_PENDING", "LIT"]
    streak_days: int
    progress_day: int
    label: str
    message: str


class DoseItemOut(BaseModel):
    dose_log_id: int
    medication_id: int
    medication_name: str
    dosage: str
    slot_label: str
    scheduled_time: str
    adaptive_time: str | None = None
    effective_time: str
    is_adapted: bool
    meal_rule: str
    clinical_notes: str | None = None
    reference_image_url: str | None = None
    reference_notes: str | None = None
    status: str
    confirmation_method: str
    delay_minutes: int | None = None
    miss_reason_code: str | None = None
    miss_reason_label: str | None = None
    miss_reason_note: str | None = None
    annotated_frame_url: str | None = None
    logged_at: datetime | None = None


class DashboardSummaryOut(BaseModel):
    total_doses: int
    completed_doses: int
    pending_doses: int
    missed_doses: int
    adherence_percent: int
    missions_completed: int
    missions_total: int


class PatientDashboardOut(BaseModel):
    date: str
    user: UserOut
    flame: FlameStateOut
    summary: DashboardSummaryOut
    next_dose: DoseItemOut | None = None
    doses: list[DoseItemOut]
    featured_article_title: str | None = None


class ManualConfirmRequest(BaseModel):
    delay_minutes: int | None = Field(default=0, ge=-180, le=720)


class MissDoseRequest(BaseModel):
    miss_reason_code: Literal[
        "LUPA",
        "JENUH",
        "MERASA_SEMBUH",
        "EFEK_SAMPING",
        "JADWAL_BENTROK",
        "OBAT_HABIS",
    ]
    miss_reason_note: str | None = Field(default=None, max_length=500)


class DoseActionResponse(BaseModel):
    dose: DoseItemOut
    points_earned: int
    total_points: int
    flame: FlameStateOut
    unlocked_badges: list[str] = Field(default_factory=list)
    message: str


class VerifyIntakeResponse(BaseModel):
    dose_log_id: int
    verification_status: Literal["VERIFIED", "UNCERTAIN", "NOT_DETECTED"]
    user_label: str
    summary_text: str
    checks: dict[str, bool]
    presence_score: float
    gesture_score: float
    object_score: float
    overall_confidence: float
    detected_objects: list[str]
    annotated_frame_url: str | None = None
    processing_ms: int
    points_earned: int
    total_points: int
    flame: FlameStateOut
    unlocked_badges: list[str] = Field(default_factory=list)


class LiveOverlayBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    kind: Literal["subject", "vessel", "medicine"]


class LiveOverlayPoint(BaseModel):
    name: str
    x: float
    y: float


class LiveFrameResponse(BaseModel):
    session_id: str
    dose_log_id: int
    face_detected: bool
    vessel_detected: bool
    medicine_detected: bool = False
    gesture_detected: bool
    left_hand_to_mouth: bool = False
    right_hand_to_mouth: bool = False
    both_hands_detected: bool = False
    hands_lowered: bool = False
    hand_empty_verified: bool = False
    matched: bool
    progress_percent: int
    status_message: str
    processing_ms: int
    boxes: list[LiveOverlayBox] = Field(default_factory=list)
    keypoints: list[LiveOverlayPoint] = Field(default_factory=list)
    hand_to_mouth_count: int = 0
    hand_to_mouth_duration_ms: int = 0
    vision_summary: str = ""
    annotated_frame_url: str | None = None
    assembled_video_url: str | None = None


class LiveFrameJsonRequest(BaseModel):
    dose_log_id: int
    session_id: str = Field(min_length=1, max_length=128)
    image_base64: str = Field(min_length=16)


class MedicationPhotoJsonRequest(BaseModel):
    image_base64: str = Field(min_length=16)


class SendVideoJsonRequest(BaseModel):
    session_id: str | None = None
    patient_note: str | None = Field(default=None, max_length=500)


class MedicationMatchResponse(BaseModel):
    dose_log_id: int
    match_status: Literal["SESUAI", "TIDAK_COCOK", "KURANG_JELAS"]
    detected_name: str
    confidence_score: int
    reference_image_used: bool
    reason: str
    summary_text: str


class AdherenceDayPoint(BaseModel):
    date: str
    label: str
    completed: int
    expected: int
    percent: int


class AdherenceTrendOut(BaseModel):
    daily_percent: int
    weekly_7d_percent: int
    monthly_30d_percent: int
    daily_completed: int
    daily_expected: int
    weekly_completed: int
    weekly_expected: int
    monthly_completed: int
    monthly_expected: int
    last_7_days: list[AdherenceDayPoint]


class NotificationOut(BaseModel):
    id: int
    user_id: int
    title: str
    message: str
    category: str
    is_read: bool
    related_dose_log_id: int | None = None
    created_at: datetime


class AuditLogOut(BaseModel):
    id: int
    actor_id: int
    actor_role: str
    action: str
    target_type: str
    target_id: int | None = None
    details: str
    created_at: datetime


class SendVideoToDoctorResponse(BaseModel):
    dose_log_id: int
    sent_to_doctor: bool
    doctor_name: str
    video_url: str
    annotated_frame_url: str | None = None
    doctor_review_status: str
    sent_to_doctor_at: datetime | None = None
    delay_minutes: int = 0
    timeliness_status: Literal["TEPAT_WAKTU", "TERLAMBAT", "LEBIH_AWAL"] = "TEPAT_WAKTU"
    timeliness_label: str = "Sesuai Jam (Tepat Waktu)"
    points_earned: int
    total_points: int
    flame: FlameStateOut
    unlocked_badges: list[str] = Field(default_factory=list)
    message: str


class DoctorReviewRequest(BaseModel):
    outcome: Literal["SESUAI", "PERLU_TINDAK_LANJUT", "TIDAK_SESUAI"] = "SESUAI"
    doctor_note: str | None = Field(default=None, max_length=500)


class DoctorReviewResponse(BaseModel):
    dose_log_id: int
    doctor_review_status: str
    doctor_review_outcome: str
    doctor_note: str | None = None
    message: str


class HistoryLogItemOut(BaseModel):
    dose_log_id: int
    medication_name: str
    dosage: str
    slot_label: str
    scheduled_for_date: str
    target_time: str
    status: str
    confirmation_method: str
    delay_minutes: int | None = None
    miss_reason_code: str | None = None
    miss_reason_label: str | None = None
    miss_reason_note: str | None = None
    annotated_frame_url: str | None = None
    verification_status: str | None = None
    video_url: str | None = None
    sent_to_doctor: bool = False
    sent_to_doctor_at: datetime | None = None
    timeliness_status: Literal["TEPAT_WAKTU", "TERLAMBAT", "LEBIH_AWAL"] | None = None
    timeliness_label: str | None = None
    doctor_review_status: str = "NOT_SENT"
    doctor_review_outcome: str | None = None
    doctor_note: str | None = None
    hand_to_mouth_count: int = 0
    hand_to_mouth_duration_ms: int = 0
    vision_summary: str | None = None
    medication_match_status: str | None = None
    medication_match_note: str | None = None
    retention_expires_at: str | None = None
    points_earned: int = 0
    logged_at: datetime | None = None


class PatientHistoryOut(BaseModel):
    days: int
    logs: list[HistoryLogItemOut]


class AiRecommendationOut(BaseModel):
    id: int
    medication_id: int | None = None
    medication_name: str | None = None
    current_time: str | None = None
    recommended_time: str | None = None
    risk_score: int
    pattern_summary: str
    top_miss_reason: str | None = None
    top_miss_reason_label: str | None = None
    intervention_message: str
    is_applied: bool


class PatientAiInsightsOut(BaseModel):
    user_id: int
    risk_level: str
    risk_score: int
    vulnerable_slot: str | None = None
    average_delay_minutes: int
    top_miss_reason: str | None = None
    top_miss_reason_label: str | None = None
    guidance_title: str
    guidance_body: str
    recommendations: list[AiRecommendationOut]


class ApplyRecommendationResponse(BaseModel):
    recommendation: AiRecommendationOut
    updated_medication_id: int | None = None
    new_time: str | None = None
    message: str


class MissionOut(BaseModel):
    id: int
    code: str
    title: str
    description: str
    target_count: int
    progress_count: int
    is_completed: bool
    points_reward: int


class BadgeOut(BaseModel):
    id: int
    code: str
    title: str
    criteria_description: str
    unlocked: bool
    unlocked_at: datetime | None = None


class GamificationOut(BaseModel):
    points: int
    flame: FlameStateOut
    missions: list[MissionOut]
    badges: list[BadgeOut]


class EducationArticleOut(BaseModel):
    id: int
    slug: str
    title: str
    category: str
    trigger_reason_code: str | None = None
    is_recommended: bool
    is_read: bool
    summary: str
    body_markdown: str
    read_minutes: int


class ArticleReadResponse(BaseModel):
    article_id: int
    points_earned: int
    total_points: int
    message: str


class MedicationOut(BaseModel):
    id: int
    patient_id: int
    name: str
    dosage: str
    slot_label: Literal["Pagi", "Siang", "Malam"]
    scheduled_time: str
    adaptive_time: str | None = None
    effective_time: str
    meal_rule: str
    clinical_notes: str | None = None
    reference_image_url: str | None = None
    reference_notes: str | None = None
    is_active: bool


class MedicationCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    dosage: str = Field(..., min_length=1, max_length=80)
    slot_label: Literal["Pagi", "Siang", "Malam"]
    scheduled_time: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    meal_rule: Literal["Sebelum Makan", "Sesudah Makan", "Bebas"]
    clinical_notes: str | None = Field(default=None, max_length=500)


class MedicationUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    dosage: str | None = Field(default=None, min_length=1, max_length=80)
    slot_label: Literal["Pagi", "Siang", "Malam"] | None = None
    scheduled_time: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    meal_rule: Literal["Sebelum Makan", "Sesudah Makan", "Bebas"] | None = None
    clinical_notes: str | None = Field(default=None, max_length=500)
    is_active: bool | None = None


class ClinicianPatientCardOut(BaseModel):
    id: int
    user_code: str
    name: str
    chronic_condition: str | None = None
    risk_level: Literal["HIGH", "ATTENTION", "STABLE"]
    adherence_7d_percent: int
    streak_days: int
    flame_status: str
    status_highlight: str
    last_missed_summary: str | None = None
    unreviewed_videos_count: int = 0


class ClinicianPatientsListOut(BaseModel):
    clinician_name: str
    total_patients: int
    counts: dict[str, int]
    patients: list[ClinicianPatientCardOut]


class ClinicianPatientDetailOut(BaseModel):
    patient: ClinicianPatientCardOut
    priority_alert: str | None = None
    medications: list[MedicationOut]
    recent_logs: list[HistoryLogItemOut]
    miss_reason_counts: dict[str, int]
    recommendations: list[AiRecommendationOut]


class ReasonDistributionItem(BaseModel):
    code: str
    label: str
    count: int
    percentage: int


class PriorityFollowUpItem(BaseModel):
    patient_id: int
    patient_name: str
    chronic_condition: str | None = None
    risk_level: str
    alert_summary: str


class ClinicianEvaluationOut(BaseModel):
    total_patients: int
    period_days: int
    reason_distribution: list[ReasonDistributionItem]
    priority_followups: list[PriorityFollowUpItem]
    adaptive_summary: dict[str, int | str]
