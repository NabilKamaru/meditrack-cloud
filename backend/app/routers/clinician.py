from __future__ import annotations

import uuid
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.config import MEDS_DIR
from app.database import get_db
from app.models import AuditLog, ClinicianPatient, DoseLog, Medication, Notification, User, YoloVerification
from app.schemas import (
    ClinicianEvaluationOut,
    ClinicianPatientCardOut,
    ClinicianPatientDetailOut,
    ClinicianPatientsListOut,
    DoctorReviewRequest,
    DoctorReviewResponse,
    HistoryLogItemOut,
    MedicationCreateRequest,
    MedicationOut,
    MedicationUpdateRequest,
)
from app.services.ai_engine import (
    MISS_REASON_LABELS,
    MISS_REASON_SHORT,
    compute_clinician_evaluation,
    refresh_patient_ai_insights,
)
from app.services.dose_sync import ensure_daily_dose_logs
from app.services.gamification import POINTS_MANUAL, POINTS_YOLO, compute_flame_status
from app.services.realtime import realtime_manager
from app.services.security import assert_clinician_access, assert_patient_access, get_auth_context
from app.services.timeliness import compute_timeliness_from_db, ensure_utc, timeliness_from_delay

router = APIRouter(prefix="/api/v1/clinician", tags=["clinician"])


def _get_clinician(db: Session, clinician_id: int) -> User:
    user = db.query(User).filter(User.id == clinician_id, User.role == "clinician").first()
    if not user:
        raise HTTPException(status_code=404, detail="Akun tenaga medis tidak ditemukan.")
    return user


def _med_to_out(med: Medication) -> MedicationOut:
    return MedicationOut(
        id=med.id,
        patient_id=med.patient_id,
        name=med.name,
        dosage=med.dosage,
        slot_label=med.slot_label,  # type: ignore[arg-type]
        scheduled_time=med.scheduled_time,
        adaptive_time=med.adaptive_time,
        effective_time=med.adaptive_time or med.scheduled_time,
        meal_rule=med.meal_rule,
        clinical_notes=med.clinical_notes,
        reference_image_url=med.reference_image_url,
        reference_notes=med.reference_notes,
        is_active=med.is_active,
    )


def _build_patient_card(db: Session, patient: User) -> ClinicianPatientCardOut:
    start_str = (date.today() - timedelta(days=7)).isoformat()
    logs = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id == patient.id,
            DoseLog.scheduled_for_date >= start_str,
            DoseLog.status != "PENDING",
        )
        .all()
    )
    completed = [l for l in logs if l.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL")]
    missed = [l for l in logs if l.status == "MISSED"]
    total = len(completed) + len(missed)
    adherence_pct = int(round((len(completed) / total) * 100)) if total else 100

    flame = compute_flame_status(patient)
    delays = [l.delay_minutes for l in completed if l.delay_minutes is not None and l.delay_minutes >= 20]
    last_missed = (
        db.query(DoseLog)
        .filter(DoseLog.patient_id == patient.id, DoseLog.status == "MISSED")
        .order_by(DoseLog.scheduled_for_date.desc())
        .first()
    )
    last_missed_summary = None
    if last_missed and last_missed.miss_reason_code:
        short_reason = MISS_REASON_SHORT.get(last_missed.miss_reason_code, last_missed.miss_reason_code)
        last_missed_summary = f"Terlewat {len(missed)} dosis · Alasan: {short_reason}"

    if len(missed) > 0 and patient.risk_level == "HIGH":
        highlight = last_missed_summary or "Perlu evaluasi kepatuhan"
    elif delays:
        avg_d = int(round(sum(delays) / len(delays)))
        highlight = f"Rata-rata terlambat {avg_d} mnt (Jadwal Bentrok)"
    else:
        highlight = f"Streak {patient.streak_days} hari ({'Api Nyala' if flame.status == 'LIT' else 'Terpantau'}) · Rutin terverifikasi"

    unreviewed_videos_count = (
        db.query(YoloVerification)
        .join(DoseLog, YoloVerification.dose_log_id == DoseLog.id)
        .filter(
            DoseLog.patient_id == patient.id,
            YoloVerification.sent_to_doctor.is_(True),
            YoloVerification.doctor_review_status == "SENT_WAITING_REVIEW",
        )
        .count()
    )

    return ClinicianPatientCardOut(
        id=patient.id,
        user_code=patient.user_code,
        name=patient.name,
        chronic_condition=patient.chronic_condition,
        risk_level=patient.risk_level,  # type: ignore[arg-type]
        adherence_7d_percent=adherence_pct,
        streak_days=patient.streak_days,
        flame_status=flame.status,
        status_highlight=highlight,
        last_missed_summary=last_missed_summary,
        unreviewed_videos_count=unreviewed_videos_count,
    )


@router.get("/patients", response_model=ClinicianPatientsListOut)
def list_clinician_patients(
    clinician_id: int = Query(...),
    risk: str | None = Query(default=None),
    q: str | None = Query(default=None),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> ClinicianPatientsListOut:
    assert_clinician_access(auth_user, clinician_id)
    clinician = _get_clinician(db, clinician_id)
    patient_ids = [
        cp.patient_id
        for cp in db.query(ClinicianPatient)
        .filter(ClinicianPatient.clinician_id == clinician.id)
        .all()
    ]
    all_patients = db.query(User).filter(User.id.in_(patient_ids)).all() if patient_ids else []
    counts = {
        "HIGH": sum(1 for p in all_patients if p.risk_level == "HIGH"),
        "ATTENTION": sum(1 for p in all_patients if p.risk_level == "ATTENTION"),
        "STABLE": sum(1 for p in all_patients if p.risk_level == "STABLE"),
    }

    filtered = all_patients
    if risk and risk.upper() in ("HIGH", "ATTENTION", "STABLE"):
        filtered = [p for p in filtered if p.risk_level == risk.upper()]
    if q and q.strip():
        needle = q.strip().lower()
        filtered = [
            p
            for p in filtered
            if needle in p.name.lower()
            or needle in (p.chronic_condition or "").lower()
            or needle in p.user_code.lower()
        ]

    risk_order = {"HIGH": 0, "ATTENTION": 1, "STABLE": 2}
    filtered.sort(key=lambda p: (risk_order.get(p.risk_level, 9), p.name))

    return ClinicianPatientsListOut(
        clinician_name=clinician.name,
        total_patients=len(all_patients),
        counts=counts,
        patients=[_build_patient_card(db, p) for p in filtered],
    )


@router.get("/patients/{patient_id}", response_model=ClinicianPatientDetailOut)
def get_clinician_patient_detail(
    patient_id: int,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> ClinicianPatientDetailOut:
    assert_clinician_access(auth_user)
    assert_patient_access(auth_user, patient_id, db)
    patient = db.query(User).filter(User.id == patient_id, User.role == "patient").first()
    if not patient:
        raise HTTPException(status_code=404, detail="Pasien tidak ditemukan.")

    ensure_daily_dose_logs(db, patient.id)
    insights = refresh_patient_ai_insights(db, patient)

    meds = (
        db.query(Medication)
        .filter(Medication.patient_id == patient.id, Medication.is_active.is_(True))
        .order_by(Medication.scheduled_time.asc())
        .all()
    )
    all_med_map = {
        m.id: m for m in db.query(Medication).filter(Medication.patient_id == patient.id).all()
    }

    start_str = (date.today() - timedelta(days=14)).isoformat()
    logs = (
        db.query(DoseLog)
        .filter(DoseLog.patient_id == patient.id, DoseLog.scheduled_for_date >= start_str)
        .order_by(DoseLog.scheduled_for_date.desc(), DoseLog.target_time.desc())
        .all()
    )
    yolos = {
        yv.dose_log_id: yv
        for yv in db.query(YoloVerification)
        .filter(YoloVerification.dose_log_id.in_([l.id for l in logs] or [-1]))
        .all()
    }

    recent_logs: list[HistoryLogItemOut] = []
    reason_counter: Counter[str] = Counter()
    for log in logs:
        if log.status == "MISSED" and log.miss_reason_code:
            reason_counter[log.miss_reason_code] += 1
        med = all_med_map.get(log.medication_id)
        if not med:
            continue
        yv = yolos.get(log.id)
        pts = POINTS_YOLO if log.status == "VERIFIED_YOLO" else (POINTS_MANUAL if log.status == "CONFIRMED_MANUAL" else 0)
        sent_at = ensure_utc(yv.sent_to_doctor_at) if yv else None
        logged_at_utc = ensure_utc(log.logged_at)
        if log.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL"):
            if sent_at is not None:
                _, t_status, t_label = compute_timeliness_from_db(log.scheduled_for_date, log.target_time, sent_at)
            else:
                t_status, t_label = timeliness_from_delay(log.delay_minutes)
        else:
            t_status, t_label = None, None
        recent_logs.append(
            HistoryLogItemOut(
                dose_log_id=log.id,
                medication_name=med.name,
                dosage=med.dosage,
                slot_label=med.slot_label,
                scheduled_for_date=log.scheduled_for_date,
                target_time=log.target_time,
                status=log.status,
                confirmation_method=log.confirmation_method,
                delay_minutes=log.delay_minutes,
                miss_reason_code=log.miss_reason_code,
                miss_reason_label=MISS_REASON_LABELS.get(log.miss_reason_code or ""),
                miss_reason_note=log.miss_reason_note,
                annotated_frame_url=yv.annotated_frame_url if yv else None,
                verification_status=yv.status if yv else None,
                video_url=yv.video_url if yv else None,
                sent_to_doctor=bool(yv.sent_to_doctor) if yv else False,
                sent_to_doctor_at=sent_at,
                timeliness_status=t_status,
                timeliness_label=t_label,
                doctor_review_status=yv.doctor_review_status if yv else "NOT_SENT",
                doctor_review_outcome=yv.doctor_review_outcome if yv else None,
                doctor_note=yv.doctor_note if yv else None,
                hand_to_mouth_count=yv.hand_to_mouth_count if yv else 0,
                hand_to_mouth_duration_ms=yv.hand_to_mouth_duration_ms if yv else 0,
                vision_summary=yv.vision_summary if yv else None,
                medication_match_status=yv.medication_match_status if yv else None,
                medication_match_note=yv.medication_match_note if yv else None,
                retention_expires_at=yv.retention_expires_at if yv else None,
                points_earned=pts,
                logged_at=logged_at_utc,
            )
        )

    priority_alert = None
    if reason_counter.get("MERASA_SEMBUH", 0) >= 1:
        cnt = reason_counter["MERASA_SEMBUH"]
        priority_alert = (
            f'Pasien mencatat "Gejala membaik, merasa sudah sembuh" sebanyak {cnt} kali dalam 14 hari terakhir. '
            "Disarankan edukasi ulang terapi kronis."
        )
    elif reason_counter.get("EFEK_SAMPING", 0) >= 1:
        priority_alert = "Pasien melaporkan keluhan efek samping obat. Pertimbangkan penyesuaian aturan makan atau dosis."
    elif patient.risk_level == "ATTENTION" and insights.recommendations:
        priority_alert = insights.recommendations[0].pattern_summary

    return ClinicianPatientDetailOut(
        patient=_build_patient_card(db, patient),
        priority_alert=priority_alert,
        medications=[_med_to_out(m) for m in meds],
        recent_logs=recent_logs[:20],
        miss_reason_counts=dict(reason_counter),
        recommendations=insights.recommendations,
    )


@router.post("/patients/{patient_id}/medications", response_model=MedicationOut, status_code=201)
def create_patient_medication(
    patient_id: int,
    payload: MedicationCreateRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationOut:
    assert_clinician_access(auth_user)
    assert_patient_access(auth_user, patient_id, db)
    patient = db.query(User).filter(User.id == patient_id, User.role == "patient").first()
    if not patient:
        raise HTTPException(status_code=404, detail="Pasien tidak ditemukan.")

    med = Medication(
        patient_id=patient.id,
        name=payload.name.strip(),
        dosage=payload.dosage.strip(),
        slot_label=payload.slot_label,
        scheduled_time=payload.scheduled_time,
        meal_rule=payload.meal_rule,
        clinical_notes=payload.clinical_notes,
        is_active=True,
    )
    db.add(med)
    db.commit()
    db.refresh(med)
    ensure_daily_dose_logs(db, patient.id)
    return _med_to_out(med)


@router.patch("/medications/{med_id}", response_model=MedicationOut)
def update_medication(
    med_id: int,
    payload: MedicationUpdateRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationOut:
    assert_clinician_access(auth_user)
    med = db.query(Medication).filter(Medication.id == med_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")
    assert_patient_access(auth_user, med.patient_id, db)

    if payload.name is not None:
        med.name = payload.name.strip()
    if payload.dosage is not None:
        med.dosage = payload.dosage.strip()
    if payload.slot_label is not None:
        med.slot_label = payload.slot_label
    if payload.scheduled_time is not None:
        med.scheduled_time = payload.scheduled_time
        med.adaptive_time = None  # reset adaptive override when clinician changes scheduled time
    if payload.meal_rule is not None:
        med.meal_rule = payload.meal_rule
    if payload.clinical_notes is not None:
        med.clinical_notes = payload.clinical_notes
    if payload.is_active is not None:
        med.is_active = payload.is_active

    # Update today's pending log time if active
    today_iso = date.today().isoformat()
    pending = (
        db.query(DoseLog)
        .filter(
            DoseLog.medication_id == med.id,
            DoseLog.scheduled_for_date == today_iso,
            DoseLog.status == "PENDING",
        )
        .first()
    )
    if pending:
        pending.target_time = med.adaptive_time or med.scheduled_time

    db.commit()
    db.refresh(med)
    return _med_to_out(med)


@router.delete("/medications/{med_id}", response_model=MedicationOut)
def deactivate_medication(
    med_id: int,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationOut:
    assert_clinician_access(auth_user)
    med = db.query(Medication).filter(Medication.id == med_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")
    assert_patient_access(auth_user, med.patient_id, db)
    med.is_active = False
    db.commit()
    db.refresh(med)
    return _med_to_out(med)


@router.post("/medications/{med_id}/reference-image", response_model=MedicationOut)
async def upload_medication_reference_image(
    med_id: int,
    reference_notes: str | None = Form(default=None),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationOut:
    assert_clinician_access(auth_user)
    med = db.query(Medication).filter(Medication.id == med_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")
    assert_patient_access(auth_user, med.patient_id, db)
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Berkas gambar referensi kosong.")

    MEDS_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(image.filename or "ref.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"
    filename = f"med_ref_{med.id}_{uuid.uuid4().hex[:8]}{ext}"
    (MEDS_DIR / filename).write_bytes(raw)
    med.reference_image_url = f"/static/meds/{filename}"
    if reference_notes is not None:
        med.reference_notes = reference_notes.strip() or med.reference_notes
    db.commit()
    db.refresh(med)
    return _med_to_out(med)


@router.get("/ai-evaluation", response_model=ClinicianEvaluationOut)
def get_clinician_ai_evaluation(
    clinician_id: int = Query(...),
    days: int = Query(default=14, ge=7, le=30),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> ClinicianEvaluationOut:
    assert_clinician_access(auth_user, clinician_id)
    _get_clinician(db, clinician_id)
    return compute_clinician_evaluation(db, clinician_id, days=days)


@router.post("/verifications/{dose_log_id}/review", response_model=DoctorReviewResponse)
async def review_patient_video(
    dose_log_id: int,
    payload: DoctorReviewRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> DoctorReviewResponse:
    assert_clinician_access(auth_user)
    yv = db.query(YoloVerification).filter(YoloVerification.dose_log_id == dose_log_id).first()
    if not yv:
        raise HTTPException(status_code=404, detail="Video verifikasi tidak ditemukan.")
    dose_log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if dose_log:
        assert_patient_access(auth_user, dose_log.patient_id, db)
    yv.doctor_review_status = "REVIEWED"
    yv.doctor_review_outcome = payload.outcome
    if payload.doctor_note and payload.doctor_note.strip():
        yv.doctor_note = payload.doctor_note.strip()

    if dose_log:
        med = db.query(Medication).filter(Medication.id == dose_log.medication_id).first()
        med_name = med.name if med else "obat"
        outcome_label = {
            "SESUAI": "Sesuai Jadwal",
            "PERLU_TINDAK_LANJUT": "Perlu Tindak Lanjut",
            "TIDAK_SESUAI": "Tidak Sesuai",
        }.get(payload.outcome, payload.outcome)
        db.add(
            Notification(
                user_id=dose_log.patient_id,
                title=f"Hasil Tinjauan Dokter: {outcome_label}",
                message=(
                    f"Dokter telah meninjau video minum {med_name}."
                    + (f" Catatan: {yv.doctor_note}" if yv.doctor_note else "")
                ),
                category="DOCTOR_REVIEW",
                related_dose_log_id=dose_log.id,
            )
        )
        link = (
            db.query(ClinicianPatient)
            .filter(ClinicianPatient.patient_id == dose_log.patient_id)
            .first()
        )
        db.add(
            AuditLog(
                actor_id=link.clinician_id if link else dose_log.patient_id,
                actor_role="clinician",
                action="DOCTOR_REVIEW_VIDEO",
                target_type="dose_log",
                target_id=dose_log.id,
                details=f"Outcome={payload.outcome}",
            )
        )

    db.commit()
    db.refresh(yv)
    if dose_log:
        await realtime_manager.push_to_user(
            dose_log.patient_id,
            "doctor_review_completed",
            {
                "dose_log_id": dose_log.id,
                "outcome": payload.outcome,
                "doctor_note": yv.doctor_note,
            },
        )
    return DoctorReviewResponse(
        dose_log_id=dose_log_id,
        doctor_review_status=yv.doctor_review_status,
        doctor_review_outcome=yv.doctor_review_outcome or payload.outcome,
        doctor_note=yv.doctor_note,
        message="Video pasien telah ditandai sudah ditinjau oleh dokter.",
    )
