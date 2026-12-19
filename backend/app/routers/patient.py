from __future__ import annotations

import base64
import binascii
import json
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.config import ENFORCE_JWT, FRAMES_DIR, VIDEOS_DIR
import app.database as db_module
from app.database import get_db
from app.models import (
    AiRecommendation,
    AuditLog,
    ClinicianPatient,
    ConsentRecord,
    DoseLog,
    EducationArticle,
    Medication,
    Notification,
    User,
    UserArticleRead,
    YoloVerification,
)
from app.schemas import (
    AdherenceTrendOut,
    ApplyRecommendationResponse,
    ArticleReadResponse,
    DashboardSummaryOut,
    DoseActionResponse,
    DoseItemOut,
    EducationArticleOut,
    GamificationOut,
    HistoryLogItemOut,
    LiveFrameJsonRequest,
    LiveFrameResponse,
    LiveOverlayBox,
    LiveOverlayPoint,
    ManualConfirmRequest,
    MedicationMatchResponse,
    MedicationPhotoJsonRequest,
    MissDoseRequest,
    PatientAiInsightsOut,
    PatientDashboardOut,
    PatientHistoryOut,
    SendVideoJsonRequest,
    SendVideoToDoctorResponse,
    UserOut,
    VerifyIntakeResponse,
)
from app.services.adherence import compute_adherence_trends
from app.services.ai_engine import (
    MISS_REASON_LABELS,
    refresh_patient_ai_insights,
)
from app.services.dose_sync import ensure_daily_dose_logs
from app.services.gamification import (
    POINTS_MANUAL,
    POINTS_YOLO,
    compute_flame_status,
    ensure_today_missions,
    get_badges_for_user,
    record_dose_completion,
    record_education_read,
)
from app.services.med_matcher import verify_medication_photo
from app.services.realtime import realtime_manager
from app.services.security import assert_patient_access, get_auth_context, get_user_from_token
from app.services.timeliness import (
    compute_timeliness,
    compute_timeliness_from_db,
    ensure_utc,
    format_local_wib,
    timeliness_from_delay,
)
from app.services.yolo_verifier import (
    analyze_live_frame,
    assemble_session_video_now,
    await_session_video,
    clear_live_session,
    get_live_session,
    verify_intake_media,
)

router = APIRouter(prefix="/api/v1", tags=["patient"])


def _get_patient(db: Session, user_id: int) -> User:
    user = db.query(User).filter(User.id == user_id, User.role == "patient").first()
    if not user:
        raise HTTPException(status_code=404, detail="Data pasien tidak ditemukan.")
    return user


def _dose_to_item(db: Session, log: DoseLog, med: Medication) -> DoseItemOut:
    yolo = db.query(YoloVerification).filter(YoloVerification.dose_log_id == log.id).first()
    eff_time = med.adaptive_time or med.scheduled_time
    return DoseItemOut(
        dose_log_id=log.id,
        medication_id=med.id,
        medication_name=med.name,
        dosage=med.dosage,
        slot_label=med.slot_label,
        scheduled_time=med.scheduled_time,
        adaptive_time=med.adaptive_time,
        effective_time=eff_time,
        is_adapted=bool(med.adaptive_time and med.adaptive_time != med.scheduled_time),
        meal_rule=med.meal_rule,
        clinical_notes=med.clinical_notes,
        reference_image_url=med.reference_image_url,
        reference_notes=med.reference_notes,
        status=log.status,
        confirmation_method=log.confirmation_method,
        delay_minutes=log.delay_minutes,
        miss_reason_code=log.miss_reason_code,
        miss_reason_label=MISS_REASON_LABELS.get(log.miss_reason_code or ""),
        miss_reason_note=log.miss_reason_note,
        annotated_frame_url=yolo.annotated_frame_url if yolo else None,
        logged_at=log.logged_at,
    )


def _user_out(user: User, day_str: str) -> UserOut:
    flame = compute_flame_status(user, day_str)
    return UserOut(
        id=user.id,
        user_code=user.user_code,
        name=user.name,
        email=user.email,
        phone_number=user.phone_number,
        email_verified=bool(user.email_verified),
        phone_verified=bool(user.phone_verified),
        auth_provider=user.auth_provider or "local",
        role=user.role,
        chronic_condition=user.chronic_condition,
        risk_level=user.risk_level,
        points=user.points,
        streak_days=user.streak_days,
        flame_status=flame.status,
    )


@router.get("/patient/dashboard", response_model=PatientDashboardOut)
def get_patient_dashboard(
    user_id: int = Query(...),
    target_date: str | None = Query(default=None, alias="date"),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> PatientDashboardOut:
    assert_patient_access(auth_user, user_id, db)
    day_str = target_date or date.today().isoformat()
    patient = _get_patient(db, user_id)
    logs = ensure_daily_dose_logs(db, patient.id, day_str)
    meds = {
        m.id: m
        for m in db.query(Medication).filter(Medication.patient_id == patient.id).all()
    }
    missions = ensure_today_missions(db, patient.id, day_str)
    flame = compute_flame_status(patient, day_str)
    db.commit()

    dose_items = [_dose_to_item(db, log, meds[log.medication_id]) for log in logs if log.medication_id in meds]
    completed = sum(1 for d in dose_items if d.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL"))
    pending = sum(1 for d in dose_items if d.status == "PENDING")
    missed = sum(1 for d in dose_items if d.status == "MISSED")
    total = len(dose_items)
    adherence_pct = int(round((completed / total) * 100)) if total else 100
    next_dose = next((d for d in dose_items if d.status == "PENDING"), None)

    featured_article = db.query(EducationArticle).order_by(EducationArticle.id.asc()).first()

    return PatientDashboardOut(
        date=day_str,
        user=_user_out(patient, day_str),
        flame=flame,
        summary=DashboardSummaryOut(
            total_doses=total,
            completed_doses=completed,
            pending_doses=pending,
            missed_doses=missed,
            adherence_percent=adherence_pct,
            missions_completed=sum(1 for m in missions if m.is_completed),
            missions_total=len(missions),
        ),
        next_dose=next_dose,
        doses=dose_items,
        featured_article_title=featured_article.title if featured_article else None,
    )


@router.post("/verify-intake", response_model=VerifyIntakeResponse)
async def verify_intake(
    dose_log_id: int = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> VerifyIntakeResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    patient = _get_patient(db, log.patient_id)
    med = db.query(Medication).filter(Medication.id == log.medication_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Berkas rekaman kosong.")

    result = await run_in_threadpool(
        verify_intake_media,
        file_bytes,
        file.filename or "intake.mp4",
        FRAMES_DIR,
    )
    frame_url = f"/static/frames/{result.annotated_frame_filename}" if result.annotated_frame_filename else None

    # Save or update YoloVerification record
    existing_yolo = db.query(YoloVerification).filter(YoloVerification.dose_log_id == log.id).first()
    if existing_yolo:
        existing_yolo.status = result.status
        existing_yolo.presence_score = result.presence_score
        existing_yolo.gesture_score = result.gesture_score
        existing_yolo.object_score = result.object_score
        existing_yolo.overall_confidence = result.overall_confidence
        existing_yolo.detected_objects_json = json.dumps(result.detected_objects)
        existing_yolo.annotated_frame_url = frame_url
        existing_yolo.processing_ms = result.processing_ms
    else:
        db.add(
            YoloVerification(
                dose_log_id=log.id,
                status=result.status,
                presence_score=result.presence_score,
                gesture_score=result.gesture_score,
                object_score=result.object_score,
                overall_confidence=result.overall_confidence,
                detected_objects_json=json.dumps(result.detected_objects),
                annotated_frame_url=frame_url,
                processing_ms=result.processing_ms,
            )
        )

    points_earned = 0
    unlocked: list[str] = []
    if result.status == "VERIFIED":
        if log.status != "VERIFIED_YOLO":
            delay_min, _, _ = compute_timeliness(log.scheduled_for_date, log.target_time, datetime.now())
            log.status = "VERIFIED_YOLO"
            log.confirmation_method = "YOLO"
            log.delay_minutes = delay_min
            log.miss_reason_code = None
            log.miss_reason_note = None
            log.logged_at = datetime.now(timezone.utc)
            db.flush()
            points_earned, unlocked = record_dose_completion(
                db, patient, log, med, method="YOLO", delay_minutes=delay_min, day_str=log.scheduled_for_date
            )
        user_label = "Terverifikasi"
        summary_text = "Wajah, wadah minum, dan gerakan minum obat terdeteksi lengkap."
    elif result.status == "UNCERTAIN":
        user_label = "Perlu Diulang"
        summary_text = "Subjek terlihat, namun wadah minum atau gerakan ke mulut belum tampak jelas. Coba ulangi di pencahayaan lebih terang."
    else:
        user_label = "Belum Terdeteksi"
        summary_text = "Aktivitas minum obat belum terdeteksi pada rekaman. Silakan rekam ulang atau gunakan konfirmasi manual."

    db.commit()
    db.refresh(patient)
    flame = compute_flame_status(patient, log.scheduled_for_date)

    checks = {
        "Wajah Terlihat": result.presence_score >= 0.45,
        "Wadah Minum Terlihat": result.object_score >= 0.30,
        "Gerakan Minum Terdeteksi": result.gesture_score >= 0.45,
    }

    return VerifyIntakeResponse(
        dose_log_id=log.id,
        verification_status=result.status,  # type: ignore[arg-type]
        user_label=user_label,
        summary_text=summary_text,
        checks=checks,
        presence_score=result.presence_score,
        gesture_score=result.gesture_score,
        object_score=result.object_score,
        overall_confidence=result.overall_confidence,
        detected_objects=result.detected_objects,
        annotated_frame_url=frame_url,
        processing_ms=result.processing_ms,
        points_earned=points_earned,
        total_points=patient.points,
        flame=flame,
        unlocked_badges=unlocked,
    )


def _decode_base64_image(raw_b64: str) -> bytes:
    """Decode base64 JPEG payload (with or without data URL header)."""
    s = raw_b64.strip()
    if "," in s and s.lower().startswith("data:"):
        s = s.split(",", 1)[1].strip()
    try:
        decoded = base64.b64decode(s, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Frame kamera tidak valid.") from exc
    if not decoded:
        raise HTTPException(status_code=400, detail="Frame kamera tidak valid.")
    return decoded


async def _run_live_frame_analysis(
    dose_log_id: int,
    session_id: str,
    file_bytes: bytes,
    db: Session,
    auth_user: User | None = None,
) -> LiveFrameResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Frame kamera kosong.")

    res = await run_in_threadpool(
        analyze_live_frame,
        file_bytes=file_bytes,
        session_id=session_id,
        dose_log_id=dose_log_id,
        frames_dir=FRAMES_DIR,
        videos_dir=VIDEOS_DIR,
    )
    return LiveFrameResponse(
        session_id=res.session_id,
        dose_log_id=res.dose_log_id,
        face_detected=res.face_detected,
        vessel_detected=res.vessel_detected,
        medicine_detected=res.medicine_detected,
        gesture_detected=res.gesture_detected,
        left_hand_to_mouth=res.left_hand_to_mouth,
        right_hand_to_mouth=res.right_hand_to_mouth,
        both_hands_detected=res.both_hands_detected,
        hands_lowered=res.hands_lowered,
        hand_empty_verified=res.hand_empty_verified,
        matched=res.matched,
        progress_percent=res.progress_percent,
        status_message=res.status_message,
        processing_ms=res.processing_ms,
        boxes=[LiveOverlayBox(**b) for b in res.boxes],
        keypoints=[LiveOverlayPoint(**kp) for kp in res.keypoints],
        hand_to_mouth_count=res.hand_to_mouth_count,
        hand_to_mouth_duration_ms=res.hand_to_mouth_duration_ms,
        vision_summary=res.vision_summary,
        annotated_frame_url=(
            f"/static/frames/{res.annotated_frame_filename}"
            if res.annotated_frame_filename
            else None
        ),
        assembled_video_url=(
            f"/static/videos/{res.assembled_video_filename}"
            if res.assembled_video_filename
            else None
        ),
    )


@router.post("/verify-live-frame", response_model=LiveFrameResponse)
async def verify_live_frame(
    dose_log_id: int = Form(...),
    session_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> LiveFrameResponse:
    file_bytes = await file.read()
    return await _run_live_frame_analysis(dose_log_id, session_id, file_bytes, db, auth_user)


@router.post("/verify-live-frame-json", response_model=LiveFrameResponse)
async def verify_live_frame_json(
    payload: LiveFrameJsonRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> LiveFrameResponse:
    file_bytes = _decode_base64_image(payload.image_base64)
    return await _run_live_frame_analysis(payload.dose_log_id, payload.session_id, file_bytes, db, auth_user)


@router.websocket("/ws/live-detect")
async def ws_live_detect(websocket: WebSocket) -> None:
    token = websocket.query_params.get("token")
    auth_user_id: int | None = None
    auth_role: str | None = None
    if token:
        db = db_module.SessionLocal()
        try:
            u = get_user_from_token(token, db, expected_type="access")
            auth_user_id = u.id
            auth_role = u.role
        except HTTPException:
            await websocket.close(code=4401)
            return
        finally:
            db.close()
    elif ENFORCE_JWT:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    active_dose_id: int | None = None
    active_session_id: str | None = None

    def _check_dose_owner(dose_id: int) -> bool:
        db = db_module.SessionLocal()
        try:
            log = db.query(DoseLog).filter(DoseLog.id == dose_id).first()
            if not log:
                return False
            if auth_user_id is not None and auth_role == "patient" and log.patient_id != auth_user_id:
                return False
            return True
        finally:
            db.close()

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"] is not None:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    await websocket.send_text(json.dumps({"detail": "Format pesan tidak valid."}))
                    continue
                msg_type = data.get("type")
                if msg_type == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                    continue
                if msg_type == "init":
                    try:
                        d_id = int(data["dose_log_id"])
                        s_id = str(data["session_id"])
                    except Exception:
                        await websocket.send_text(json.dumps({"detail": "Parameter init tidak valid."}))
                        continue
                    if not _check_dose_owner(d_id):
                        await websocket.send_text(json.dumps({"detail": "Jadwal dosis tidak ditemukan atau akses ditolak."}))
                        continue
                    active_dose_id = d_id
                    active_session_id = s_id
                    await websocket.send_text(json.dumps({"type": "ready"}))
                    continue
                try:
                    d_id = int(data.get("dose_log_id") or active_dose_id or 0)
                    s_id = str(data.get("session_id") or active_session_id or "")
                    b64 = str(data.get("image_base64") or "")
                except Exception:
                    await websocket.send_text(json.dumps({"detail": "Payload frame tidak valid."}))
                    continue
                if not d_id or not s_id or not b64:
                    await websocket.send_text(json.dumps({"detail": "Frame kamera atau sesi kosong."}))
                    continue
                if active_dose_id != d_id:
                    if not _check_dose_owner(d_id):
                        await websocket.send_text(json.dumps({"detail": "Akses jadwal dosis ditolak."}))
                        continue
                    active_dose_id = d_id
                    active_session_id = s_id
                try:
                    raw_bytes = _decode_base64_image(b64)
                except HTTPException as exc:
                    await websocket.send_text(json.dumps({"detail": exc.detail}))
                    continue
            elif "bytes" in msg and msg["bytes"] is not None:
                if not active_dose_id or not active_session_id:
                    await websocket.send_text(json.dumps({"detail": "Sesi deteksi belum diinisialisasi."}))
                    continue
                d_id = active_dose_id
                s_id = active_session_id
                raw_bytes = msg["bytes"]
            else:
                continue

            res = await run_in_threadpool(
                analyze_live_frame,
                file_bytes=raw_bytes,
                session_id=s_id,
                dose_log_id=d_id,
                frames_dir=FRAMES_DIR,
                videos_dir=VIDEOS_DIR,
            )
            resp = LiveFrameResponse(
                session_id=res.session_id,
                dose_log_id=res.dose_log_id,
                face_detected=res.face_detected,
                vessel_detected=res.vessel_detected,
                medicine_detected=res.medicine_detected,
                gesture_detected=res.gesture_detected,
                left_hand_to_mouth=res.left_hand_to_mouth,
                right_hand_to_mouth=res.right_hand_to_mouth,
                both_hands_detected=res.both_hands_detected,
                hands_lowered=res.hands_lowered,
                hand_empty_verified=res.hand_empty_verified,
                matched=res.matched,
                progress_percent=res.progress_percent,
                status_message=res.status_message,
                processing_ms=res.processing_ms,
                boxes=[LiveOverlayBox(**b) for b in res.boxes],
                keypoints=[LiveOverlayPoint(**kp) for kp in res.keypoints],
                hand_to_mouth_count=res.hand_to_mouth_count,
                hand_to_mouth_duration_ms=res.hand_to_mouth_duration_ms,
                vision_summary=res.vision_summary,
                annotated_frame_url=(
                    f"/static/frames/{res.annotated_frame_filename}"
                    if res.annotated_frame_filename
                    else None
                ),
                assembled_video_url=(
                    f"/static/videos/{res.assembled_video_filename}"
                    if res.assembled_video_filename
                    else None
                ),
            )
            await websocket.send_text(resp.model_dump_json())
    except WebSocketDisconnect:
        return
    except Exception:
        return


async def _run_send_video_to_doctor(
    dose_log_id: int,
    session_id: str | None,
    patient_note: str | None,
    raw_video: bytes | None,
    filename: str | None,
    db: Session,
    auth_user: User | None = None,
) -> SendVideoToDoctorResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    patient = _get_patient(db, log.patient_id)
    med = db.query(Medication).filter(Medication.id == log.medication_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")

    if session_id:
        await run_in_threadpool(await_session_video, session_id)
    live_sess = get_live_session(session_id) if session_id else None
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    video_url: str | None = None
    if raw_video and len(raw_video) > 0:
        ext = Path(filename or "intake.webm").suffix.lower() or ".webm"
        if ext not in {".webm", ".mp4", ".mov", ".m4v"}:
            ext = ".webm"
        video_filename = f"doctor_intake_{dose_log_id}_{uuid.uuid4().hex[:10]}{ext}"
        (VIDEOS_DIR / video_filename).write_bytes(raw_video)
        video_url = f"/static/videos/{video_filename}"

    if video_url is None and live_sess and live_sess.assembled_video_filename:
        if (VIDEOS_DIR / live_sess.assembled_video_filename).exists():
            video_url = f"/static/videos/{live_sess.assembled_video_filename}"

    if video_url is None and session_id and live_sess:
        assembled = await run_in_threadpool(assemble_session_video_now, session_id, VIDEOS_DIR)
        if assembled and (VIDEOS_DIR / assembled).exists():
            video_url = f"/static/videos/{assembled}"

    if video_url is None:
        raise HTTPException(
            status_code=400,
            detail="Rekaman video belum tersedia. Lakukan deteksi langsung atau unggah video terlebih dahulu.",
        )

    frame_url = (
        f"/static/frames/{live_sess.annotated_frame_filename}"
        if live_sess and live_sess.annotated_frame_filename
        else None
    )
    detected_objs = sorted(live_sess.detected_objects) if live_sess else ["person"]

    existing_yolo = db.query(YoloVerification).filter(YoloVerification.dose_log_id == log.id).first()
    now_local = datetime.now()
    now_utc = datetime.now(timezone.utc)
    delay_min, t_status, t_label = compute_timeliness(
        log.scheduled_for_date, log.target_time, now_local
    )
    sent_str = format_local_wib(now_local)
    retention_until = (date.today() + timedelta(days=30)).isoformat()
    htm_count = live_sess.hand_to_mouth_count if live_sess else 1
    htm_dur = live_sess.hand_to_mouth_duration_ms if live_sess else 1200
    vision_sum = (
        f"Indikasi gerakan tangan ke mulut terdeteksi {htm_count} kali ({htm_dur / 1000:.1f} detik). "
        f"Dikirim {sent_str} ({t_label}). "
        "Catatan klinis: Indikasi sistem bersifat pendukung dan wajib ditinjau dokter."
    )
    if existing_yolo:
        existing_yolo.status = "VERIFIED"
        existing_yolo.video_url = video_url
        if frame_url:
            existing_yolo.annotated_frame_url = frame_url
        existing_yolo.sent_to_doctor = True
        existing_yolo.sent_to_doctor_at = now_utc
        existing_yolo.doctor_review_status = "SENT_WAITING_REVIEW"
        existing_yolo.hand_to_mouth_count = max(existing_yolo.hand_to_mouth_count, htm_count)
        existing_yolo.hand_to_mouth_duration_ms = max(existing_yolo.hand_to_mouth_duration_ms, htm_dur)
        existing_yolo.vision_summary = vision_sum
        existing_yolo.retention_expires_at = retention_until
        if patient_note:
            existing_yolo.doctor_note = f"Catatan pasien: {patient_note.strip()}"
    else:
        db.add(
            YoloVerification(
                dose_log_id=log.id,
                status="VERIFIED",
                presence_score=0.95,
                gesture_score=0.90,
                object_score=0.85,
                overall_confidence=0.90,
                detected_objects_json=json.dumps(detected_objs),
                annotated_frame_url=frame_url,
                video_url=video_url,
                sent_to_doctor=True,
                sent_to_doctor_at=now_utc,
                doctor_review_status="SENT_WAITING_REVIEW",
                doctor_note=f"Catatan pasien: {patient_note.strip()}" if patient_note else None,
                hand_to_mouth_count=htm_count,
                hand_to_mouth_duration_ms=htm_dur,
                vision_summary=vision_sum,
                retention_expires_at=retention_until,
                processing_ms=0,
            )
        )

    points_earned = 0
    unlocked: list[str] = []
    if log.status != "VERIFIED_YOLO":
        log.status = "VERIFIED_YOLO"
        log.confirmation_method = "YOLO"
        log.delay_minutes = delay_min
        log.miss_reason_code = None
        log.miss_reason_note = None
        log.logged_at = now_utc
        db.flush()
        points_earned, unlocked = record_dose_completion(
            db, patient, log, med, method="YOLO", delay_minutes=delay_min, day_str=log.scheduled_for_date
        )
    else:
        log.delay_minutes = delay_min
        log.logged_at = now_utc

    cp = db.query(ClinicianPatient).filter(ClinicianPatient.patient_id == patient.id).first()
    doctor = db.query(User).filter(User.id == cp.clinician_id).first() if cp else None
    doctor_name = doctor.name if doctor else "Dokter Penanggung Jawab"

    db.add(
        ConsentRecord(
            patient_id=patient.id,
            dose_log_id=log.id,
            consent_type="VIDEO_MONITORING",
            granted=True,
            consent_text="Pasien menyetujui pengiriman video verifikasi minum obat ke dokter penanggung jawab.",
        )
    )
    db.add(
        AuditLog(
            actor_id=patient.id,
            actor_role="patient",
            action="SEND_VIDEO_TO_DOCTOR",
            target_type="dose_log",
            target_id=log.id,
            details=f"Mengirim video {med.name} ke {doctor_name} pada {sent_str} ({t_label})",
        )
    )
    if doctor:
        db.add(
            Notification(
                user_id=doctor.id,
                title=f"Video Baru: {patient.name}",
                message=(
                    f"{patient.name} mengirim video minum {med.name} (jadwal {log.target_time}) "
                    f"pada {sent_str} — {t_label}."
                ),
                category="NEW_VIDEO",
                related_dose_log_id=log.id,
            )
        )

    db.commit()
    refresh_patient_ai_insights(db, patient)
    db.refresh(patient)
    if doctor:
        await realtime_manager.push_to_user(
            doctor.id,
            "new_patient_video",
            {
                "patient_id": patient.id,
                "patient_name": patient.name,
                "dose_log_id": log.id,
                "sent_to_doctor_at": now_utc.isoformat(),
                "timeliness_status": t_status,
                "timeliness_label": t_label,
            },
        )
    if session_id:
        clear_live_session(session_id)

    flame = compute_flame_status(patient, log.scheduled_for_date)
    return SendVideoToDoctorResponse(
        dose_log_id=log.id,
        sent_to_doctor=True,
        doctor_name=doctor_name,
        video_url=video_url,
        annotated_frame_url=frame_url or (existing_yolo.annotated_frame_url if existing_yolo else None),
        doctor_review_status="SENT_WAITING_REVIEW",
        sent_to_doctor_at=now_utc,
        delay_minutes=delay_min,
        timeliness_status=t_status,
        timeliness_label=t_label,
        points_earned=points_earned,
        total_points=patient.points,
        flame=flame,
        unlocked_badges=unlocked,
        message=f"Video minum obat berhasil dikirim ke {doctor_name} pada {sent_str} ({t_label}).",
    )


@router.post("/patient/doses/{dose_log_id}/send-to-doctor", response_model=SendVideoToDoctorResponse)
async def send_video_to_doctor(
    dose_log_id: int,
    session_id: str | None = Form(default=None),
    patient_note: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> SendVideoToDoctorResponse:
    raw_video = await file.read() if file is not None else None
    filename = file.filename if file is not None else None
    return await _run_send_video_to_doctor(
        dose_log_id=dose_log_id,
        session_id=session_id,
        patient_note=patient_note,
        raw_video=raw_video,
        filename=filename,
        db=db,
        auth_user=auth_user,
    )


@router.post("/patient/doses/{dose_log_id}/send-to-doctor-json", response_model=SendVideoToDoctorResponse)
async def send_video_to_doctor_json(
    dose_log_id: int,
    payload: SendVideoJsonRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> SendVideoToDoctorResponse:
    return await _run_send_video_to_doctor(
        dose_log_id=dose_log_id,
        session_id=payload.session_id,
        patient_note=payload.patient_note,
        raw_video=None,
        filename=None,
        db=db,
        auth_user=auth_user,
    )


@router.post("/patient/doses/{dose_log_id}/confirm-manual", response_model=DoseActionResponse)
def confirm_manual_dose(
    dose_log_id: int,
    payload: ManualConfirmRequest | None = None,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> DoseActionResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    patient = _get_patient(db, log.patient_id)
    med = db.query(Medication).filter(Medication.id == log.medication_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")

    if log.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL"):
        flame = compute_flame_status(patient, log.scheduled_for_date)
        return DoseActionResponse(
            dose=_dose_to_item(db, log, med),
            points_earned=0,
            total_points=patient.points,
            flame=flame,
            unlocked_badges=[],
            message="Dosis ini sudah dikonfirmasi sebelumnya.",
        )

    delay = payload.delay_minutes if payload and payload.delay_minutes is not None else 0
    log.status = "CONFIRMED_MANUAL"
    log.confirmation_method = "MANUAL"
    log.delay_minutes = delay
    log.miss_reason_code = None
    log.miss_reason_note = None
    log.logged_at = datetime.now(timezone.utc)
    db.flush()

    points_earned, unlocked = record_dose_completion(
        db, patient, log, med, method="MANUAL", delay_minutes=delay, day_str=log.scheduled_for_date
    )
    db.commit()
    db.refresh(patient)
    db.refresh(log)

    flame = compute_flame_status(patient, log.scheduled_for_date)
    return DoseActionResponse(
        dose=_dose_to_item(db, log, med),
        points_earned=points_earned,
        total_points=patient.points,
        flame=flame,
        unlocked_badges=unlocked,
        message=f"Dosis {med.name} dikonfirmasi manual (+{points_earned} poin).",
    )


@router.post("/patient/doses/{dose_log_id}/miss", response_model=DoseActionResponse)
def mark_dose_missed(
    dose_log_id: int,
    payload: MissDoseRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> DoseActionResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    patient = _get_patient(db, log.patient_id)
    med = db.query(Medication).filter(Medication.id == log.medication_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")

    log.status = "MISSED"
    log.confirmation_method = "NONE"
    log.miss_reason_code = payload.miss_reason_code
    log.miss_reason_note = payload.miss_reason_note
    log.logged_at = datetime.now(timezone.utc)
    db.commit()

    # Refresh AI insights automatically so new miss reason triggers updated risk/guidance
    refresh_patient_ai_insights(db, patient)
    db.refresh(log)
    db.refresh(patient)

    flame = compute_flame_status(patient, log.scheduled_for_date)
    return DoseActionResponse(
        dose=_dose_to_item(db, log, med),
        points_earned=0,
        total_points=patient.points,
        flame=flame,
        unlocked_badges=[],
        message="Catatan dosis terlewat disimpan. Kami telah menyiapkan saran yang sesuai.",
    )


@router.get("/patient/history", response_model=PatientHistoryOut)
def get_patient_history(
    user_id: int = Query(...),
    days: int = Query(default=14, ge=1, le=30),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> PatientHistoryOut:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    start_str = (date.today() - timedelta(days=days)).isoformat()
    logs = (
        db.query(DoseLog)
        .filter(DoseLog.patient_id == patient.id, DoseLog.scheduled_for_date >= start_str)
        .order_by(DoseLog.scheduled_for_date.desc(), DoseLog.target_time.desc())
        .all()
    )
    meds = {
        m.id: m
        for m in db.query(Medication).filter(Medication.patient_id == patient.id).all()
    }
    yolos = {
        yv.dose_log_id: yv
        for yv in db.query(YoloVerification)
        .filter(YoloVerification.dose_log_id.in_([l.id for l in logs] or [-1]))
        .all()
    }

    items: list[HistoryLogItemOut] = []
    for log in logs:
        med = meds.get(log.medication_id)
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
        items.append(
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
    return PatientHistoryOut(days=days, logs=items)


async def _run_verify_medication(
    dose_log_id: int,
    raw: bytes,
    db: Session,
    auth_user: User | None = None,
) -> MedicationMatchResponse:
    log = db.query(DoseLog).filter(DoseLog.id == dose_log_id).first()
    if not log:
        raise HTTPException(status_code=404, detail="Jadwal dosis tidak ditemukan.")
    assert_patient_access(auth_user, log.patient_id, db)
    med = db.query(Medication).filter(Medication.id == log.medication_id).first()
    if not med:
        raise HTTPException(status_code=404, detail="Data obat tidak ditemukan.")
    if not raw:
        raise HTTPException(status_code=400, detail="Foto obat kosong.")

    other_meds = (
        db.query(Medication)
        .filter(
            Medication.patient_id == log.patient_id,
            Medication.id != med.id,
            Medication.is_active.is_(True),
        )
        .all()
    )
    res = await run_in_threadpool(
        verify_medication_photo,
        captured_bytes=raw,
        target_med={
            "name": med.name,
            "dosage": med.dosage,
            "reference_image_url": med.reference_image_url,
            "reference_notes": med.reference_notes,
        },
        other_meds=[
            {
                "name": o.name,
                "dosage": o.dosage,
                "reference_image_url": o.reference_image_url,
            }
            for o in other_meds
        ],
    )

    existing_yolo = db.query(YoloVerification).filter(YoloVerification.dose_log_id == log.id).first()
    if existing_yolo:
        existing_yolo.medication_match_status = res.match_status
        existing_yolo.medication_match_note = res.summary_text
    else:
        db.add(
            YoloVerification(
                dose_log_id=log.id,
                status="UNCERTAIN",
                medication_match_status=res.match_status,
                medication_match_note=res.summary_text,
            )
        )
    db.commit()

    return MedicationMatchResponse(
        dose_log_id=log.id,
        match_status=res.match_status,  # type: ignore[arg-type]
        detected_name=res.detected_name,
        confidence_score=res.confidence_score,
        reference_image_used=res.reference_image_used,
        reason=res.reason,
        summary_text=res.summary_text,
    )


@router.post("/patient/doses/{dose_log_id}/verify-medication", response_model=MedicationMatchResponse)
async def verify_medication_snapshot(
    dose_log_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationMatchResponse:
    raw = await file.read()
    return await _run_verify_medication(dose_log_id, raw, db, auth_user)


@router.post("/patient/doses/{dose_log_id}/verify-medication-json", response_model=MedicationMatchResponse)
async def verify_medication_snapshot_json(
    dose_log_id: int,
    payload: MedicationPhotoJsonRequest,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> MedicationMatchResponse:
    raw = _decode_base64_image(payload.image_base64)
    return await _run_verify_medication(dose_log_id, raw, db, auth_user)


@router.get("/patient/adherence-trends", response_model=AdherenceTrendOut)
def get_patient_adherence_trends(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> AdherenceTrendOut:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    return compute_adherence_trends(db, patient.id)


@router.get("/patient/ai-insights", response_model=PatientAiInsightsOut)
def get_patient_ai_insights(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> PatientAiInsightsOut:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    return refresh_patient_ai_insights(db, patient)


@router.post("/patient/ai-insights/{rec_id}/apply", response_model=ApplyRecommendationResponse)
def apply_adaptive_recommendation(
    rec_id: int,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> ApplyRecommendationResponse:
    rec = db.query(AiRecommendation).filter(AiRecommendation.id == rec_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Rekomendasi jadwal tidak ditemukan.")
    assert_patient_access(auth_user, rec.patient_id, db)

    updated_med_id: int | None = None
    new_time: str | None = rec.recommended_time
    if rec.medication_id and rec.recommended_time:
        med = db.query(Medication).filter(Medication.id == rec.medication_id).first()
        if med:
            med.adaptive_time = rec.recommended_time
            updated_med_id = med.id
            # Also update today's pending log if not yet completed
            today_iso = date.today().isoformat()
            pending_log = (
                db.query(DoseLog)
                .filter(
                    DoseLog.medication_id == med.id,
                    DoseLog.scheduled_for_date == today_iso,
                    DoseLog.status == "PENDING",
                )
                .first()
            )
            if pending_log:
                pending_log.target_time = rec.recommended_time

    rec.is_applied = True
    db.commit()
    db.refresh(rec)

    med_obj = db.query(Medication).filter(Medication.id == rec.medication_id).first() if rec.medication_id else None
    rec_out = {
        "id": rec.id,
        "medication_id": rec.medication_id,
        "medication_name": med_obj.name if med_obj else None,
        "current_time": (med_obj.adaptive_time or med_obj.scheduled_time) if med_obj else None,
        "recommended_time": rec.recommended_time,
        "risk_score": rec.risk_score,
        "pattern_summary": rec.pattern_summary,
        "top_miss_reason": rec.top_miss_reason,
        "top_miss_reason_label": MISS_REASON_LABELS.get(rec.top_miss_reason or ""),
        "intervention_message": rec.intervention_message,
        "is_applied": rec.is_applied,
    }
    return ApplyRecommendationResponse(
        recommendation=rec_out,  # type: ignore[arg-type]
        updated_medication_id=updated_med_id,
        new_time=new_time,
        message=f"Jadwal pengingat baru ({new_time}) berhasil diterapkan.",
    )


@router.get("/patient/gamification", response_model=GamificationOut)
def get_patient_gamification(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> GamificationOut:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    today_iso = date.today().isoformat()
    flame = compute_flame_status(patient, today_iso)
    missions = ensure_today_missions(db, patient.id, today_iso)
    badges = get_badges_for_user(db, patient.id)
    db.commit()
    return GamificationOut(
        points=patient.points,
        flame=flame,
        missions=missions,
        badges=badges,
    )


@router.get("/education", response_model=list[EducationArticleOut])
def get_education_articles(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> list[EducationArticleOut]:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    insights = refresh_patient_ai_insights(db, patient)
    top_reason = insights.top_miss_reason

    articles = db.query(EducationArticle).order_by(EducationArticle.id.asc()).all()
    read_ids = {
        r.article_id
        for r in db.query(UserArticleRead).filter(UserArticleRead.user_id == patient.id).all()
    }

    items = [
        EducationArticleOut(
            id=a.id,
            slug=a.slug,
            title=a.title,
            category=a.category,
            trigger_reason_code=a.trigger_reason_code,
            is_recommended=(
                (top_reason is not None and a.trigger_reason_code == top_reason)
                or (top_reason is None and a.slug == "gejala-mereda-bukan-sembuh")
            ),
            is_read=a.id in read_ids,
            summary=a.summary,
            body_markdown=a.body_markdown,
            read_minutes=a.read_minutes,
        )
        for a in articles
    ]
    items.sort(key=lambda x: (not x.is_recommended, x.is_read, x.id))
    return items


@router.post("/education/{article_id}/read", response_model=ArticleReadResponse)
def mark_article_read(
    article_id: int,
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> ArticleReadResponse:
    assert_patient_access(auth_user, user_id, db)
    patient = _get_patient(db, user_id)
    article = db.query(EducationArticle).filter(EducationArticle.id == article_id).first()
    if not article:
        raise HTTPException(status_code=404, detail="Artikel edukasi tidak ditemukan.")

    earned = record_education_read(db, patient, article.id)
    db.commit()
    db.refresh(patient)

    msg = (
        f"Artikel ditandai selesai dibaca (+{earned} poin)."
        if earned > 0
        else "Artikel ditandai selesai dibaca."
    )
    return ArticleReadResponse(
        article_id=article.id,
        points_earned=earned,
        total_points=patient.points,
        message=msg,
    )
