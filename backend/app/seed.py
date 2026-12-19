from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.config import FRAMES_DIR
from app.models import (
    AiRecommendation,
    Badge,
    ClinicianPatient,
    DoseLog,
    EducationArticle,
    Medication,
    Mission,
    Notification,
    User,
    UserBadge,
    UserMission,
    YoloVerification,
)


def hash_password(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _create_demo_evidence_frame(filename: str, caption: str) -> str:
    """Create a realistic clinical demo evidence frame JPEG if not already present."""
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    path = FRAMES_DIR / filename
    if not path.exists():
        canvas = np.zeros((320, 480, 3), dtype=np.uint8)
        canvas[:, :] = (42, 24, 14)  # deep navy clinical backdrop
        # Simulated subject silhouette & cup bounding box
        cv2.circle(canvas, (240, 108), 38, (235, 190, 160), -1)
        cv2.ellipse(canvas, (240, 235), (85, 78), 0, 180, 360, (190, 130, 80), -1)
        cv2.rectangle(canvas, (150, 62), (330, 278), (16, 185, 129), 2)
        cv2.rectangle(canvas, (258, 122), (305, 182), (37, 99, 235), 2)
        cv2.putText(canvas, "Subjek 0.94", (152, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (16, 185, 129), 2)
        cv2.putText(canvas, "Wadah 0.89", (254, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (96, 165, 250), 2)
        cv2.circle(canvas, (240, 115), 4, (245, 158, 11), -1)
        cv2.circle(canvas, (268, 145), 5, (245, 158, 11), -1)
        cv2.line(canvas, (200, 185), (268, 145), (96, 165, 250), 2)
        cv2.rectangle(canvas, (12, 12), (255, 42), (21, 128, 61), -1)
        cv2.putText(canvas, caption, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        cv2.imwrite(str(path), canvas)
    return f"/static/frames/{filename}"


def _backfill_reference_assets_and_notifications(db: Session) -> None:
    """Backfill reference medication photos & initial notifications on existing DBs."""
    ref_map = {
        "Amlodipine": (
            "/static/meds/amlodipine_5mg.jpg",
            "Strip blister putih biru bertuliskan Amlodipine 5 mg, tablet bulat putih.",
        ),
        "Metformin": (
            "/static/meds/metformin_500mg.jpg",
            "Kemasan/strip putih hijau Metformin HCl 500 mg, kaplet lonjong putih.",
        ),
        "Candesartan": (
            "/static/meds/candesartan_8mg.jpg",
            "Strip silver merah muda bertuliskan Candesartan 8 mg.",
        ),
    }
    updated = False
    for med in db.query(Medication).all():
        if not med.reference_image_url:
            for key, (url, note) in ref_map.items():
                if key.lower() in med.name.lower():
                    med.reference_image_url = url
                    med.reference_notes = note
                    updated = True
                    break

    if db.query(Notification).count() == 0:
        budi = db.query(User).filter(User.user_code == "MT-2026-001").first()
        clin = db.query(User).filter(User.role == "clinician").first()
        if budi:
            db.add(
                Notification(
                    user_id=budi.id,
                    title="Pengingat Dosis Malam",
                    message="Jangan lupa minum Metformin 500 mg pukul 19:00 dan kirim video verifikasi ke dokter.",
                    category="REMINDER",
                )
            )
            updated = True
        if clin:
            db.add(
                Notification(
                    user_id=clin.id,
                    title="2 Pasien Risiko Tinggi",
                    message="Siti Aminah dan Agus Prasetyo memerlukan evaluasi kepatuhan terapi.",
                    category="CLINICAL_ALERT",
                )
            )
            updated = True

    demo_phones = {
        "MT-MED-001": "+6281122334455",
        "MT-2026-001": "+6281234567890",
        "MT-2026-002": "+6281398765432",
        "MT-2026-003": "+6281511223344",
        "MT-2026-004": "+6281722334455",
        "MT-2026-005": "+6281833445566",
        "MT-2026-006": "+6281944556677",
    }
    for u in db.query(User).all():
        target_phone = demo_phones.get(u.user_code)
        if target_phone and not u.phone_number:
            u.phone_number = target_phone
            u.phone_verified = True
            u.email_verified = True
            updated = True

    if updated:
        db.commit()


def seed_database(db: Session) -> None:
    """Idempotently populate 1 clinician, 6 patients, meds, logs, missions, badges, and articles."""
    if db.query(User).count() > 0:
        _backfill_reference_assets_and_notifications(db)
        return

    today = date.today()
    today_iso = today.isoformat()
    yesterday_iso = (today - timedelta(days=1)).isoformat()
    now_utc = datetime.now(timezone.utc)

    # 1. Clinician
    clinician = User(
        user_code="MT-MED-001",
        name="dr. Ratna Sari, Sp.PD",
        email="ratna@meditrack.id",
        phone_number="+6281122334455",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="clinician",
        chronic_condition=None,
        risk_level="STABLE",
        points=0,
        streak_days=0,
    )
    db.add(clinician)
    db.flush()

    # 2. Six chronic patients matching UI/UX mockups (2 HIGH, 2 ATTENTION, 2 STABLE)
    budi = User(
        user_code="MT-2026-001",
        name="Budi Santoso",
        email="budi@meditrack.id",
        phone_number="+6281234567890",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Hipertensi & DM Tipe 2",
        risk_level="ATTENTION",
        points=140,
        streak_days=4,
        last_completed_date=yesterday_iso,
        last_dose_date_today=today_iso,  # LIT: Api Nyala 4 Hari
    )
    siti = User(
        user_code="MT-2026-002",
        name="Siti Aminah",
        email="siti@meditrack.id",
        phone_number="+6281398765432",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Tuberkulosis (OAT Fase Lanjutan)",
        risk_level="HIGH",
        points=60,
        streak_days=1,
        last_completed_date=yesterday_iso,
        last_dose_date_today=today_iso,
    )
    hendra = User(
        user_code="MT-2026-003",
        name="Hendra Wijaya",
        email="hendra@meditrack.id",
        phone_number="+6281511223344",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Penyakit Jantung Koroner",
        risk_level="STABLE",
        points=520,
        streak_days=12,
        last_completed_date=today_iso,
        last_dose_date_today=today_iso,
    )
    agus = User(
        user_code="MT-2026-004",
        name="Agus Prasetyo",
        email="agus@meditrack.id",
        phone_number="+6281722334455",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Diabetes Melitus Tipe 2",
        risk_level="HIGH",
        points=40,
        streak_days=0,
        last_completed_date=None,
        last_dose_date_today=None,
    )
    dewi = User(
        user_code="MT-2026-005",
        name="Dewi Lestari",
        email="dewi@meditrack.id",
        phone_number="+6281833445566",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Hipertensi Kronis",
        risk_level="ATTENTION",
        points=190,
        streak_days=3,
        last_completed_date=yesterday_iso,
        last_dose_date_today=None,  # GRAY_PENDING demo state
    )
    rina = User(
        user_code="MT-2026-006",
        name="Rina Kurniawati",
        email="rina@meditrack.id",
        phone_number="+6281944556677",
        email_verified=True,
        phone_verified=True,
        password_hash=hash_password("demo123"),
        role="patient",
        chronic_condition="Asma Kronis & Hipertensi",
        risk_level="STABLE",
        points=310,
        streak_days=7,
        last_completed_date=today_iso,
        last_dose_date_today=today_iso,
    )
    patients = [budi, siti, hendra, agus, dewi, rina]
    db.add_all(patients)
    db.flush()

    for p in patients:
        db.add(ClinicianPatient(clinician_id=clinician.id, patient_id=p.id))

    # 3. Medications
    budi_amlo = Medication(
        patient_id=budi.id,
        name="Amlodipine 5 mg",
        dosage="1 Tablet",
        slot_label="Pagi",
        scheduled_time="07:00",
        meal_rule="Sesudah Makan",
        clinical_notes="Kontrol tekanan darah pagi hari.",
        reference_image_url="/static/meds/amlodipine_5mg.jpg",
        reference_notes="Strip blister putih biru bertuliskan Amlodipine 5 mg, tablet bulat putih.",
    )
    budi_met_siang = Medication(
        patient_id=budi.id,
        name="Metformin 500 mg",
        dosage="1 Tablet",
        slot_label="Siang",
        scheduled_time="13:00",
        meal_rule="Sesudah Makan",
        clinical_notes="Konsumsi segera sesudah makan siang.",
        reference_image_url="/static/meds/metformin_500mg.jpg",
        reference_notes="Kemasan/strip putih hijau Metformin HCl 500 mg, kaplet lonjong putih.",
    )
    budi_met_malam = Medication(
        patient_id=budi.id,
        name="Metformin 500 mg",
        dosage="1 Tablet",
        slot_label="Malam",
        scheduled_time="19:00",
        meal_rule="Sesudah Makan",
        clinical_notes="Hindari melewati dosis malam.",
        reference_image_url="/static/meds/metformin_500mg.jpg",
        reference_notes="Kemasan/strip putih hijau Metformin HCl 500 mg, kaplet lonjong putih.",
    )

    siti_rif = Medication(
        patient_id=siti.id,
        name="Rifampicin 450 mg",
        dosage="1 Kaplet",
        slot_label="Pagi",
        scheduled_time="07:00",
        meal_rule="Sebelum Makan",
        clinical_notes="OAT fase lanjutan wajib tuntas.",
    )
    siti_iso = Medication(
        patient_id=siti.id,
        name="Isoniazid 300 mg",
        dosage="1 Tablet",
        slot_label="Malam",
        scheduled_time="19:00",
        meal_rule="Sesudah Makan",
        clinical_notes="Pantau keluhan mual atau kesemutan.",
    )

    hendra_asp = Medication(
        patient_id=hendra.id,
        name="Aspilet 80 mg",
        dosage="1 Tablet",
        slot_label="Pagi",
        scheduled_time="07:00",
        adaptive_time="07:45",
        meal_rule="Sesudah Makan",
        clinical_notes="Pengencer darah harian.",
    )
    hendra_ator = Medication(
        patient_id=hendra.id,
        name="Atorvastatin 20 mg",
        dosage="1 Tablet",
        slot_label="Malam",
        scheduled_time="21:00",
        meal_rule="Bebas",
        clinical_notes="Konsumsi rutin malam hari.",
    )

    agus_glim = Medication(
        patient_id=agus.id,
        name="Glimepiride 2 mg",
        dosage="1 Tablet",
        slot_label="Pagi",
        scheduled_time="07:00",
        meal_rule="Sebelum Makan",
        clinical_notes="Jangan dilewatkan sebelum sarapan.",
    )
    dewi_cap = Medication(
        patient_id=dewi.id,
        name="Captopril 25 mg",
        dosage="1 Tablet",
        slot_label="Pagi",
        scheduled_time="07:30",
        adaptive_time="08:00",
        meal_rule="Sebelum Makan",
        clinical_notes="Jadwal sudah disesuaikan dengan jam sarapan.",
    )
    rina_bis = Medication(
        patient_id=rina.id,
        name="Bisoprolol 2.5 mg",
        dosage="1 Tablet",
        slot_label="Pagi",
        scheduled_time="07:00",
        adaptive_time="07:30",
        meal_rule="Sesudah Makan",
        clinical_notes="Terapi kendali tekanan darah & napas.",
    )

    db.add_all([
        budi_amlo, budi_met_siang, budi_met_malam,
        siti_rif, siti_iso,
        hendra_asp, hendra_ator,
        agus_glim, dewi_cap, rina_bis,
    ])
    db.flush()

    budi_frame_url = _create_demo_evidence_frame("demo_budi_morning.jpg", "STATUS: VERIFIED")
    siti_frame_url = _create_demo_evidence_frame("demo_siti_morning.jpg", "STATUS: VERIFIED")
    hendra_frame_url = _create_demo_evidence_frame("demo_hendra_morning.jpg", "STATUS: VERIFIED")

    # 4. Today's logs for Budi (2 completed, 1 pending Malam 19:00)
    budi_today_amlo = DoseLog(
        medication_id=budi_amlo.id,
        patient_id=budi.id,
        scheduled_for_date=today_iso,
        target_time="07:00",
        status="VERIFIED_YOLO",
        confirmation_method="YOLO",
        delay_minutes=4,
        logged_at=now_utc - timedelta(hours=11),
    )
    budi_today_siang = DoseLog(
        medication_id=budi_met_siang.id,
        patient_id=budi.id,
        scheduled_for_date=today_iso,
        target_time="13:00",
        status="CONFIRMED_MANUAL",
        confirmation_method="MANUAL",
        delay_minutes=8,
        logged_at=now_utc - timedelta(hours=5),
    )
    budi_today_malam = DoseLog(
        medication_id=budi_met_malam.id,
        patient_id=budi.id,
        scheduled_for_date=today_iso,
        target_time="19:00",
        status="PENDING",
        confirmation_method="NONE",
    )
    db.add_all([budi_today_amlo, budi_today_siang, budi_today_malam])
    db.flush()

    db.add(
        YoloVerification(
            dose_log_id=budi_today_amlo.id,
            status="VERIFIED",
            presence_score=0.95,
            gesture_score=0.88,
            object_score=0.89,
            overall_confidence=0.90,
            detected_objects_json=json.dumps(["person", "cup"]),
            annotated_frame_url=budi_frame_url,
            processing_ms=640,
        )
    )

    # Past 7 days history for Budi (with 5 late Metformin Malam events avg +35 min -> triggers 19:35!)
    for d_offset in range(1, 8):
        day_s = (today - timedelta(days=d_offset)).isoformat()
        db.add(
            DoseLog(
                medication_id=budi_amlo.id,
                patient_id=budi.id,
                scheduled_for_date=day_s,
                target_time="07:00",
                status="VERIFIED_YOLO" if d_offset % 2 == 1 else "CONFIRMED_MANUAL",
                confirmation_method="YOLO" if d_offset % 2 == 1 else "MANUAL",
                delay_minutes=5,
                logged_at=now_utc - timedelta(days=d_offset, hours=10),
            )
        )
        db.add(
            DoseLog(
                medication_id=budi_met_siang.id,
                patient_id=budi.id,
                scheduled_for_date=day_s,
                target_time="13:00",
                status="CONFIRMED_MANUAL" if d_offset != 4 else "MISSED",
                confirmation_method="MANUAL" if d_offset != 4 else "NONE",
                delay_minutes=10 if d_offset != 4 else None,
                miss_reason_code="LUPA" if d_offset == 4 else None,
                logged_at=now_utc - timedelta(days=d_offset, hours=5),
            )
        )
        if d_offset in (1, 2, 3, 5, 6):
            # 5 late events avg 35m on Metformin Malam
            delays_map = {1: 32, 2: 38, 3: 35, 5: 34, 6: 36}
            db.add(
                DoseLog(
                    medication_id=budi_met_malam.id,
                    patient_id=budi.id,
                    scheduled_for_date=day_s,
                    target_time="19:00",
                    status="CONFIRMED_MANUAL",
                    confirmation_method="MANUAL",
                    delay_minutes=delays_map[d_offset],
                    logged_at=now_utc - timedelta(days=d_offset, hours=1),
                )
            )
        else:
            db.add(
                DoseLog(
                    medication_id=budi_met_malam.id,
                    patient_id=budi.id,
                    scheduled_for_date=day_s,
                    target_time="19:00",
                    status="MISSED",
                    confirmation_method="NONE",
                    miss_reason_code="JADWAL_BENTROK",
                    miss_reason_note="Masih di perjalanan pulang kerja",
                    logged_at=now_utc - timedelta(days=d_offset, hours=1),
                )
            )

    # Siti Aminah logs (~48% 7-day adherence + 2x MERASA_SEMBUH)
    siti_today_rif = DoseLog(
        medication_id=siti_rif.id,
        patient_id=siti.id,
        scheduled_for_date=today_iso,
        target_time="07:00",
        status="VERIFIED_YOLO",
        confirmation_method="YOLO",
        delay_minutes=10,
        logged_at=now_utc - timedelta(hours=10),
    )
    db.add(siti_today_rif)
    db.flush()
    db.add(
        YoloVerification(
            dose_log_id=siti_today_rif.id,
            status="VERIFIED",
            presence_score=0.92,
            gesture_score=0.84,
            object_score=0.86,
            overall_confidence=0.87,
            detected_objects_json=json.dumps(["person", "cup"]),
            annotated_frame_url=siti_frame_url,
            processing_ms=610,
        )
    )
    db.add(
        DoseLog(
            medication_id=siti_iso.id,
            patient_id=siti.id,
            scheduled_for_date=today_iso,
            target_time="19:00",
            status="PENDING",
            confirmation_method="NONE",
        )
    )
    for d_offset in range(1, 7):
        day_s = (today - timedelta(days=d_offset)).isoformat()
        db.add(
            DoseLog(
                medication_id=siti_rif.id,
                patient_id=siti.id,
                scheduled_for_date=day_s,
                target_time="07:00",
                status="CONFIRMED_MANUAL" if d_offset in (2, 4, 6) else "MISSED",
                confirmation_method="MANUAL" if d_offset in (2, 4, 6) else "NONE",
                delay_minutes=15 if d_offset in (2, 4, 6) else None,
                miss_reason_code="EFEK_SAMPING" if d_offset == 3 else ("LUPA" if d_offset in (1, 5) else None),
                logged_at=now_utc - timedelta(days=d_offset, hours=9),
            )
        )
        db.add(
            DoseLog(
                medication_id=siti_iso.id,
                patient_id=siti.id,
                scheduled_for_date=day_s,
                target_time="19:00",
                status="CONFIRMED_MANUAL" if d_offset in (3, 5) else "MISSED",
                confirmation_method="MANUAL" if d_offset in (3, 5) else "NONE",
                delay_minutes=12 if d_offset in (3, 5) else None,
                miss_reason_code="MERASA_SEMBUH" if d_offset in (1, 4) else ("JENUH" if d_offset in (2, 6) else None),
                logged_at=now_utc - timedelta(days=d_offset, hours=2),
            )
        )

    # Hendra Wijaya logs (~95% adherence)
    hendra_today_asp = DoseLog(
        medication_id=hendra_asp.id,
        patient_id=hendra.id,
        scheduled_for_date=today_iso,
        target_time="07:45",
        status="VERIFIED_YOLO",
        confirmation_method="YOLO",
        delay_minutes=3,
        logged_at=now_utc - timedelta(hours=10),
    )
    db.add(hendra_today_asp)
    db.flush()
    db.add(
        YoloVerification(
            dose_log_id=hendra_today_asp.id,
            status="VERIFIED",
            presence_score=0.96,
            gesture_score=0.91,
            object_score=0.90,
            overall_confidence=0.92,
            detected_objects_json=json.dumps(["person", "bottle"]),
            annotated_frame_url=hendra_frame_url,
            processing_ms=590,
        )
    )
    for d_offset in range(1, 8):
        day_s = (today - timedelta(days=d_offset)).isoformat()
        db.add(
            DoseLog(
                medication_id=hendra_asp.id,
                patient_id=hendra.id,
                scheduled_for_date=day_s,
                target_time="07:45",
                status="VERIFIED_YOLO",
                confirmation_method="YOLO",
                delay_minutes=8,
                logged_at=now_utc - timedelta(days=d_offset, hours=9),
            )
        )
        db.add(
            DoseLog(
                medication_id=hendra_ator.id,
                patient_id=hendra.id,
                scheduled_for_date=day_s,
                target_time="21:00",
                status="VERIFIED_YOLO" if d_offset != 5 else "MISSED",
                confirmation_method="YOLO" if d_offset != 5 else "NONE",
                delay_minutes=5 if d_offset != 5 else None,
                miss_reason_code="LUPA" if d_offset == 5 else None,
                logged_at=now_utc - timedelta(days=d_offset, hours=1),
            )
        )

    # Agus, Dewi, Rina logs for complete 6-patient aggregate distribution
    for d_offset in range(1, 7):
        day_s = (today - timedelta(days=d_offset)).isoformat()
        db.add(
            DoseLog(
                medication_id=agus_glim.id,
                patient_id=agus.id,
                scheduled_for_date=day_s,
                target_time="07:00",
                status="CONFIRMED_MANUAL" if d_offset % 2 == 0 else "MISSED",
                confirmation_method="MANUAL" if d_offset % 2 == 0 else "NONE",
                delay_minutes=14 if d_offset % 2 == 0 else None,
                miss_reason_code="OBAT_HABIS" if d_offset == 1 else ("EFEK_SAMPING" if d_offset == 3 else ("LUPA" if d_offset == 5 else None)),
                logged_at=now_utc - timedelta(days=d_offset, hours=8),
            )
        )
        db.add(
            DoseLog(
                medication_id=dewi_cap.id,
                patient_id=dewi.id,
                scheduled_for_date=day_s,
                target_time="08:00",
                status="CONFIRMED_MANUAL" if d_offset not in (2, 5) else "MISSED",
                confirmation_method="MANUAL" if d_offset not in (2, 5) else "NONE",
                delay_minutes=10 if d_offset not in (2, 5) else None,
                miss_reason_code="JADWAL_BENTROK" if d_offset == 2 else ("LUPA" if d_offset == 5 else None),
                logged_at=now_utc - timedelta(days=d_offset, hours=8),
            )
        )
        db.add(
            DoseLog(
                medication_id=rina_bis.id,
                patient_id=rina.id,
                scheduled_for_date=day_s,
                target_time="07:30",
                status="VERIFIED_YOLO",
                confirmation_method="YOLO",
                delay_minutes=9,
                logged_at=now_utc - timedelta(days=d_offset, hours=9),
            )
        )

    # Applied adaptive recommendations for Hendra, Dewi, Rina (3 patients adapted!)
    db.add_all([
        AiRecommendation(
            patient_id=hendra.id,
            medication_id=hendra_asp.id,
            risk_score=18,
            pattern_summary="Pengingat pagi disesuaikan dari 07:00 ke 07:45.",
            top_miss_reason="JADWAL_BENTROK",
            recommended_time="07:45",
            intervention_message="Jadwal baru sudah aktif mengikuti waktu sarapan rutin.",
            is_applied=True,
        ),
        AiRecommendation(
            patient_id=dewi.id,
            medication_id=dewi_cap.id,
            risk_score=44,
            pattern_summary="Pengingat pagi disesuaikan dari 07:30 ke 08:00.",
            top_miss_reason="JADWAL_BENTROK",
            recommended_time="08:00",
            intervention_message="Pergeseran 30 menit menurunkan keterlambatan pagi.",
            is_applied=True,
        ),
        AiRecommendation(
            patient_id=rina.id,
            medication_id=rina_bis.id,
            risk_score=15,
            pattern_summary="Pengingat pagi disesuaikan dari 07:00 ke 07:30.",
            top_miss_reason="LUPA",
            recommended_time="07:30",
            intervention_message="Waktu pengingat disesuaikan setelah persiapan pagi.",
            is_applied=True,
        ),
    ])

    # 5. 3 Fixed Daily Missions
    m1 = Mission(
        code="MORNING_ON_TIME",
        title="Minum dosis pagi tepat waktu",
        description="Selesaikan dosis pagi sebelum lewat 15 menit dari jadwal.",
        target_count=1,
        points_reward=15,
    )
    m2 = Mission(
        code="CAMERA_VERIFY_1",
        title="Verifikasi 1 dosis lewat kamera",
        description="Rekam konsumsi obat hari ini menggunakan verifikasi kamera.",
        target_count=1,
        points_reward=15,
    )
    m3 = Mission(
        code="READ_EDU_1",
        title="Baca 1 artikel edukasi kronis",
        description="Buka dan tandai selesai baca satu materi edukasi kesehatan.",
        target_count=1,
        points_reward=15,
    )
    db.add_all([m1, m2, m3])
    db.flush()

    # Budi's today missions: 2 done, 1 pending (exact match to Screen 05 & 02!)
    db.add_all([
        UserMission(user_id=budi.id, mission_id=m1.id, mission_date=today_iso, progress_count=1, is_completed=True),
        UserMission(user_id=budi.id, mission_id=m2.id, mission_date=today_iso, progress_count=1, is_completed=True),
        UserMission(user_id=budi.id, mission_id=m3.id, mission_date=today_iso, progress_count=0, is_completed=False),
    ])

    # 6. 5 Achievement Badges
    b1 = Badge(code="FIRST_STEP", title="Langkah Pertama", criteria_description="Menyelesaikan 1 dosis obat pertama.")
    b2 = Badge(code="FIRST_FLAME", title="Api Pertama", criteria_description="Mencapai streak 3 hari berturut-turut hingga api menyala.")
    b3 = Badge(code="ACCURATE_DETECTION", title="Deteksi Akurat", criteria_description="Mencapai 3 kali verifikasi kamera berhasil.")
    b4 = Badge(code="THERAPY_WISE", title="Paham Terapi", criteria_description="Membaca 3 artikel edukasi berbeda.")
    b5 = Badge(code="ROUTINE_GUARDIAN", title="Penjaga Rutinitas", criteria_description="Mencapai streak 7 hari berturut-turut.")
    db.add_all([b1, b2, b3, b4, b5])
    db.flush()

    db.add_all([
        UserBadge(user_id=budi.id, badge_id=b1.id),
        UserBadge(user_id=budi.id, badge_id=b2.id),
    ])

    # 7. Education Articles
    articles = [
        EducationArticle(
            slug="gejala-mereda-bukan-sembuh",
            title="Gejala Mereda Bukan Berarti Sembuh Total",
            category="Miskonsepsi Umum",
            trigger_reason_code="MERASA_SEMBUH",
            summary="Menghentikan obat saat tubuh terasa enak meningkatkan risiko komplikasi.",
            body_markdown=(
                "Pada penyakit kronis seperti hipertensi, diabetes, atau tuberkulosis, obat bekerja "
                "menjaga keseimbangan tubuh secara bertahap.\n\n"
                "Ketika pusing berkurang atau napas terasa lega, bukan berarti penyakit telah hilang "
                "sepenuhnya. Menghentikan obat secara sepihak dapat membuat tekanan darah, gula darah, "
                "atau infeksi kembali melonjak dan memperbesar risiko rawat inap.\n\n"
                "Langkah aman: teruskan jadwal minum obat sesuai anjuran tenaga medis dan diskusikan "
                "setiap rencana penyesuaian dosis saat kontrol berkala."
            ),
            read_minutes=3,
        ),
        EducationArticle(
            slug="mengatasi-jenuh-terapi-harian",
            title="Mengatasi Rasa Jenuh Minum Obat Jangka Panjang",
            category="Motivasi Terapi",
            trigger_reason_code="JENUH",
            summary="Strategi ringan menjaga konsistensi tanpa merasa terbebani setiap hari.",
            body_markdown=(
                "Merasa lelah saat harus minum obat berbulan-bulan adalah hal yang manusiawi.\n\n"
                "Pecah target menjadi langkah harian sederhana: fokus hanya pada satu dosis berikutnya, "
                "manfaatkan pencatatan visual agar progres terasa nyata, dan rayakan keberhasilan "
                "mempertahankan rutinitas setiap minggu bersama keluarga atau tenaga medis."
            ),
            read_minutes=3,
        ),
        EducationArticle(
            slug="kebiasaan-anti-lupa-habit-stacking",
            title="Trik Anti Lupa: Mengaitkan Jadwal Obat dengan Rutinitas",
            category="Manajemen Jadwal",
            trigger_reason_code="LUPA",
            summary="Menempelkan kebiasaan minum obat setelah aktivitas rutin harian.",
            body_markdown=(
                "Mengandalkan ingatan saja sering kali gagal di tengah kesibukan.\n\n"
                "Gunakan metode pengaitan kebiasaan: letakkan kotak obat di tempat aman yang terlihat "
                "segera setelah sarapan atau sebelum tidur, lalu gunakan pengingat adaptif apabila "
                "jadwal kerja atau ibadah rutin bergeser."
            ),
            read_minutes=2,
        ),
        EducationArticle(
            slug="mengenali-efek-samping-ringan",
            title="Menghadapi Efek Samping Ringan dengan Aman",
            category="Keamanan Obat",
            trigger_reason_code="EFEK_SAMPING",
            summary="Kapan keluhan ringan bisa dipantau dan kapan harus menghubungi dokter.",
            body_markdown=(
                "Sebagian obat kronis dapat memicu mual ringan atau rasa mengantuk di awal terapi.\n\n"
                "Catat waktu munculnya keluhan di riwayat aplikasi agar tenaga medis dapat menilai "
                "apakah waktu minum obat perlu digeser sesudah makan atau disesuaikan dosisnya. "
                "Segera hubungi fasilitas kesehatan jika muncul reaksi berat seperti sesak atau ruam luas."
            ),
            read_minutes=4,
        ),
        EducationArticle(
            slug="menjaga-stok-obat-tanpa-putus",
            title="Agar Terapi Tidak Terputus karena Obat Habis",
            category="Kesiapan Terapi",
            trigger_reason_code="OBAT_HABIS",
            summary="Panduan menyiapkan isi ulang resep 3 hingga 5 hari sebelum habis.",
            body_markdown=(
                "Kehabisan obat di akhir pekan atau saat bepergian adalah penyebab umum terputusnya jadwal.\n\n"
                "Biasakan memeriksa sisa tablet setiap hari Minggu malam dan tandai pengingat pengambilan "
                "resep ulang minimal 3 hari sebelum obat habis."
            ),
            read_minutes=2,
        ),
    ]
    db.add_all(articles)
    db.commit()
    _backfill_reference_assets_and_notifications(db)
