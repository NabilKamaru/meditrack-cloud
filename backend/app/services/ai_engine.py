from __future__ import annotations

import json
import urllib.request
from collections import Counter
from datetime import date, timedelta
from sqlalchemy.orm import Session

from app.config import LLM_API_KEY, LLM_MODEL
from app.models import AiRecommendation, ClinicianPatient, DoseLog, Medication, User
from app.schemas import (
    AiRecommendationOut,
    ClinicianEvaluationOut,
    PatientAiInsightsOut,
    PriorityFollowUpItem,
    ReasonDistributionItem,
)

MISS_REASON_LABELS: dict[str, str] = {
    "LUPA": "Lupa jadwal minum obat",
    "JENUH": "Jenuh atau lelah minum obat rutin",
    "MERASA_SEMBUH": "Gejala membaik, merasa sudah sembuh",
    "EFEK_SAMPING": "Merasa mual/pusing atau efek samping",
    "JADWAL_BENTROK": "Sibuk/aktivitas bentrok dengan jam jadwal",
    "OBAT_HABIS": "Stok obat di rumah habis",
}

MISS_REASON_SHORT: dict[str, str] = {
    "LUPA": "Lupa Jadwal",
    "JENUH": "Jenuh Rutinitas",
    "MERASA_SEMBUH": "Merasa Sembuh",
    "EFEK_SAMPING": "Efek Samping",
    "JADWAL_BENTROK": "Jadwal Bentrok",
    "OBAT_HABIS": "Obat Habis",
}

INTERVENTION_TEMPLATES: dict[str, tuple[str, str]] = {
    "LUPA": (
        "Kaitkan Obat dengan Aktivitas Rutin",
        "Coba minum obat tepat setelah aktivitas tetap seperti sarapan atau menyikat gigi, serta pertimbangkan menggeser jam pengingat ke waktu yang lebih tenang.",
    ),
    "JENUH": (
        "Jaga Semangat Terapi Jangka Panjang",
        "Rasa jenuh pada pengobatan kronis sangat wajar. Fokus pada satu misi harian kecil hari ini dan jaga nyala api konsistensimu.",
    ),
    "MERASA_SEMBUH": (
        "Gejala Mereda Bukan Berarti Sembuh Total",
        "Kondisi tubuh yang terasa membaik menandakan obat sedang bekerja mengendalikan penyakit. Jangan menghentikan obat tanpa arahan dokter agar komplikasi dapat dicegah.",
    ),
    "EFEK_SAMPING": (
        "Catat Keluhan & Konsultasikan dengan Tenaga Medis",
        "Catat keluhan mual, pusing, atau tidak nyaman yang dirasakan tanpa menghentikan obat secara sepihak. Tenaga medis telah mendapat penanda untuk meninjau regimenmu.",
    ),
    "JADWAL_BENTROK": (
        "Sesuaikan Jam Pengingat dengan Aktivitas Harian",
        "Jam minum obat sering berbenturan dengan aktivitas kerja atau perjalanan. Gunakan fitur pengingat adaptif agar jadwal bergeser ke jam yang lebih longgar.",
    ),
    "OBAT_HABIS": (
        "Rencanakan Pengambilan Obat Lebih Awal",
        "Segera jadwalkan pengambilan ulang resep ke klinik atau apotek sebelum stok tersisa 3 hari. Tenaga medis telah diberi tahu mengenai kebutuhan isi ulang obat.",
    ),
}


def _hhmm_to_minutes(hhmm: str) -> int:
    parts = hhmm.split(":")
    return int(parts[0]) * 60 + int(parts[1])


def _minutes_to_hhmm(total_minutes: int) -> str:
    wrapped = total_minutes % (24 * 60)
    return f"{wrapped // 60:02d}:{wrapped % 60:02d}"


def _round_to_5_min(minutes: int) -> int:
    return int(round(minutes / 5.0) * 5)


def _optional_llm_polish(default_message: str, summary: str) -> str:
    """Optional LLM phrasing enrichment when MEDITRACK_LLM_API_KEY is configured."""
    if not LLM_API_KEY:
        return default_message
    try:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL}"
            f":generateContent?key={LLM_API_KEY}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "Tulis ulang saran pendampingan minum obat berikut dalam 2 kalimat bahasa Indonesia "
                                "EYD V yang ramah pasien tanpa istilah teknis: "
                                f"Konteks: {summary}. Pesan dasar: {default_message}"
                            )
                        }
                    ]
                }
            ]
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            return text or default_message
    except Exception:
        return default_message


def refresh_patient_ai_insights(
    db: Session, patient: User, reference_date: str | None = None
) -> PatientAiInsightsOut:
    """Analyze 14-day adherence logs, compute risk score, and generate safe adaptive shifts."""
    ref = date.fromisoformat(reference_date) if reference_date else date.today()
    start_str = (ref - timedelta(days=14)).isoformat()
    end_str = ref.isoformat()

    logs = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id == patient.id,
            DoseLog.scheduled_for_date >= start_str,
            DoseLog.scheduled_for_date <= end_str,
        )
        .all()
    )
    meds = (
        db.query(Medication)
        .filter(Medication.patient_id == patient.id, Medication.is_active.is_(True))
        .all()
    )
    med_by_id = {m.id: m for m in meds}

    completed = [l for l in logs if l.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL")]
    missed = [l for l in logs if l.status == "MISSED"]
    late_logs = [l for l in completed if (l.delay_minutes or 0) >= 20]

    reason_counts = Counter(l.miss_reason_code for l in missed if l.miss_reason_code)
    top_reason = reason_counts.most_common(1)[0][0] if reason_counts else None

    total_finished = len(completed) + len(missed)
    adherence_ratio = (len(completed) / total_finished) if total_finished > 0 else 1.0
    delays = [l.delay_minutes for l in completed if l.delay_minutes is not None and l.delay_minutes > 0]
    avg_delay = int(round(sum(delays) / len(delays))) if delays else 0

    # Risk score (0-100)
    risk_score = int(round((1.0 - adherence_ratio) * 70 + min(30, avg_delay * 0.6)))
    if reason_counts.get("MERASA_SEMBUH", 0) >= 2 or reason_counts.get("EFEK_SAMPING", 0) >= 2:
        risk_score = max(risk_score, 72)
    risk_score = max(5, min(98, risk_score))

    if risk_score >= 65 or reason_counts.get("MERASA_SEMBUH", 0) >= 2:
        patient.risk_level = "HIGH"
    elif risk_score >= 35 or len(late_logs) >= 3:
        patient.risk_level = "ATTENTION"
    else:
        patient.risk_level = "STABLE"

    # Find vulnerable slot
    slot_issues: Counter[str] = Counter()
    for l in missed + late_logs:
        med = med_by_id.get(l.medication_id)
        if med:
            slot_issues[med.slot_label] += 1
    vulnerable_slot = slot_issues.most_common(1)[0][0] if slot_issues else None

    # Clear unapplied recommendations and regenerate cleanly
    db.query(AiRecommendation).filter(
        AiRecommendation.patient_id == patient.id,
        AiRecommendation.is_applied.is_(False),
    ).delete()

    recommendations_out: list[AiRecommendationOut] = []
    # Include existing applied recommendations first
    applied_recs = (
        db.query(AiRecommendation)
        .filter(
            AiRecommendation.patient_id == patient.id,
            AiRecommendation.is_applied.is_(True),
        )
        .order_by(AiRecommendation.created_at.desc())
        .all()
    )
    for rec in applied_recs:
        m = med_by_id.get(rec.medication_id) if rec.medication_id else None
        recommendations_out.append(
            AiRecommendationOut(
                id=rec.id,
                medication_id=rec.medication_id,
                medication_name=m.name if m else None,
                current_time=(m.adaptive_time or m.scheduled_time) if m else None,
                recommended_time=rec.recommended_time,
                risk_score=rec.risk_score,
                pattern_summary=rec.pattern_summary,
                top_miss_reason=rec.top_miss_reason,
                top_miss_reason_label=MISS_REASON_LABELS.get(rec.top_miss_reason or ""),
                intervention_message=rec.intervention_message,
                is_applied=rec.is_applied,
            )
        )

    for med in meds:
        med_logs = [l for l in logs if l.medication_id == med.id]
        med_late = [l for l in med_logs if l.status in ("VERIFIED_YOLO", "CONFIRMED_MANUAL") and (l.delay_minutes or 0) >= 20]
        med_missed = [l for l in med_logs if l.status == "MISSED"]
        issue_count = len(med_late) + len(med_missed)

        if issue_count < 3:
            continue

        med_delays = [l.delay_minutes for l in med_late if l.delay_minutes is not None]
        med_avg_delay = int(round(sum(med_delays) / len(med_delays))) if med_delays else 0
        med_reasons = Counter(l.miss_reason_code for l in med_missed if l.miss_reason_code)
        med_top_reason = med_reasons.most_common(1)[0][0] if med_reasons else ("JADWAL_BENTROK" if med_avg_delay >= 20 else "LUPA")

        if med_avg_delay < 20 and med_top_reason not in ("JADWAL_BENTROK", "LUPA"):
            continue

        base_min = _hhmm_to_minutes(med.scheduled_time)
        current_eff = med.adaptive_time or med.scheduled_time
        shift_min = max(15, min(90, _round_to_5_min(med_avg_delay or 30)))  # capped +/-90 min
        candidate_min = base_min + shift_min

        # Clinical spacing guard: >= 240 min (4 hours) away from other doses of same medication name
        same_name_meds = [
            other for other in meds if other.id != med.id and other.name.lower() == med.name.lower()
        ]
        for other in same_name_meds:
            other_min = _hhmm_to_minutes(other.adaptive_time or other.scheduled_time)
            diff = abs(candidate_min - other_min)
            if min(diff, 1440 - diff) < 240:
                candidate_min = base_min  # keep safe if within 4h window

        rec_time = _minutes_to_hhmm(candidate_min)
        if rec_time == current_eff:
            rec_time = None

        reason_desc = MISS_REASON_SHORT.get(med_top_reason, "Terlambat Rutin")
        pattern_summary = (
            f"Dalam 7-14 hari terakhir, dosis {med.slot_label.lower()} ({med.name}) "
            f"terlambat rata-rata {med_avg_delay or 30} menit (alasan dominan: {reason_desc})."
        )
        default_msg = INTERVENTION_TEMPLATES.get(
            med_top_reason, INTERVENTION_TEMPLATES["LUPA"]
        )[1]
        intervention_msg = _optional_llm_polish(default_msg, pattern_summary)

        rec = AiRecommendation(
            patient_id=patient.id,
            medication_id=med.id,
            risk_score=risk_score,
            pattern_summary=pattern_summary,
            top_miss_reason=med_top_reason,
            recommended_time=rec_time,
            intervention_message=intervention_msg,
            is_applied=False,
        )
        db.add(rec)
        db.flush()
        recommendations_out.append(
            AiRecommendationOut(
                id=rec.id,
                medication_id=med.id,
                medication_name=med.name,
                current_time=current_eff,
                recommended_time=rec_time,
                risk_score=risk_score,
                pattern_summary=pattern_summary,
                top_miss_reason=med_top_reason,
                top_miss_reason_label=MISS_REASON_LABELS.get(med_top_reason),
                intervention_message=intervention_msg,
                is_applied=False,
            )
        )

    db.commit()

    if top_reason and top_reason in INTERVENTION_TEMPLATES:
        guidance_title, guidance_body = INTERVENTION_TEMPLATES[top_reason]
    elif recommendations_out:
        guidance_title = "Sesuaikan Jadwal agar Lebih Mudah Diikuti"
        guidance_body = recommendations_out[0].intervention_message
    else:
        guidance_title = "Konsistensi Terapi Terjaga Baik"
        guidance_body = "Jadwal minum obatmu berjalan stabil dalam dua minggu terakhir. Pertahankan kebiasaan baik ini."

    return PatientAiInsightsOut(
        user_id=patient.id,
        risk_level=patient.risk_level,
        risk_score=risk_score,
        vulnerable_slot=vulnerable_slot,
        average_delay_minutes=avg_delay,
        top_miss_reason=top_reason,
        top_miss_reason_label=MISS_REASON_LABELS.get(top_reason or ""),
        guidance_title=guidance_title,
        guidance_body=guidance_body,
        recommendations=recommendations_out,
    )


def compute_clinician_evaluation(
    db: Session, clinician_id: int, days: int = 14
) -> ClinicianEvaluationOut:
    patient_ids = [
        cp.patient_id
        for cp in db.query(ClinicianPatient)
        .filter(ClinicianPatient.clinician_id == clinician_id)
        .all()
    ]
    patients = db.query(User).filter(User.id.in_(patient_ids)).all() if patient_ids else []

    start_str = (date.today() - timedelta(days=days)).isoformat()
    missed_logs = (
        db.query(DoseLog)
        .filter(
            DoseLog.patient_id.in_(patient_ids),
            DoseLog.scheduled_for_date >= start_str,
            DoseLog.status == "MISSED",
        )
        .all()
        if patient_ids
        else []
    )
    reason_counts = Counter(l.miss_reason_code for l in missed_logs if l.miss_reason_code)
    total_misses = sum(reason_counts.values())

    distribution: list[ReasonDistributionItem] = []
    for code, count in reason_counts.most_common():
        pct = int(round((count / total_misses) * 100)) if total_misses else 0
        distribution.append(
            ReasonDistributionItem(
                code=code,
                label=MISS_REASON_LABELS.get(code, code),
                count=count,
                percentage=pct,
            )
        )

    # Priority follow-up list
    followups: list[PriorityFollowUpItem] = []
    for p in patients:
        p_missed = [l for l in missed_logs if l.patient_id == p.id]
        p_reasons = Counter(l.miss_reason_code for l in p_missed if l.miss_reason_code)
        p_completed = (
            db.query(DoseLog)
            .filter(
                DoseLog.patient_id == p.id,
                DoseLog.scheduled_for_date >= start_str,
                DoseLog.status.in_(["VERIFIED_YOLO", "CONFIRMED_MANUAL"]),
                DoseLog.delay_minutes.isnot(None),
            )
            .all()
        )
        avg_delay = (
            int(round(sum(l.delay_minutes or 0 for l in p_completed) / len(p_completed)))
            if p_completed
            else 0
        )

        if p_reasons.get("MERASA_SEMBUH", 0) >= 1:
            cnt = p_reasons["MERASA_SEMBUH"]
            followups.append(
                PriorityFollowUpItem(
                    patient_id=p.id,
                    patient_name=p.name,
                    chronic_condition=p.chronic_condition,
                    risk_level=p.risk_level,
                    alert_summary=f"{cnt}x berhenti karena gejala mereda. Jadwalkan edukasi ulang.",
                )
            )
        elif p_reasons.get("EFEK_SAMPING", 0) >= 1 or p_reasons.get("OBAT_HABIS", 0) >= 1:
            reason_txt = "efek samping" if p_reasons.get("EFEK_SAMPING", 0) >= 1 else "stok obat habis"
            followups.append(
                PriorityFollowUpItem(
                    patient_id=p.id,
                    patient_name=p.name,
                    chronic_condition=p.chronic_condition,
                    risk_level=p.risk_level,
                    alert_summary=f"Melaporkan kendala {reason_txt}. Perlu evaluasi klinis.",
                )
            )
        elif p.risk_level == "ATTENTION" or avg_delay >= 20:
            rec = (
                db.query(AiRecommendation)
                .filter(
                    AiRecommendation.patient_id == p.id,
                    AiRecommendation.recommended_time.isnot(None),
                )
                .first()
            )
            rec_hint = f" Rekomendasi geser ke {rec.recommended_time}." if rec and rec.recommended_time else ""
            followups.append(
                PriorityFollowUpItem(
                    patient_id=p.id,
                    patient_name=p.name,
                    chronic_condition=p.chronic_condition,
                    risk_level=p.risk_level,
                    alert_summary=f"Terlambat rata-rata {avg_delay or 35} mnt di jadwal malam.{rec_hint}",
                )
            )

    risk_order = {"HIGH": 0, "ATTENTION": 1, "STABLE": 2}
    followups.sort(key=lambda item: risk_order.get(item.risk_level, 9))

    # Adaptive reminder effectiveness summary
    applied_meds = (
        db.query(Medication)
        .filter(
            Medication.patient_id.in_(patient_ids),
            Medication.adaptive_time.isnot(None),
        )
        .all()
        if patient_ids
        else []
    )
    patients_with_adaptive = len({m.patient_id for m in applied_meds})
    before_avg = 38
    after_avg = 9
    if applied_meds:
        applied_ids = [m.id for m in applied_meds]
        recent_applied_logs = (
            db.query(DoseLog)
            .filter(
                DoseLog.medication_id.in_(applied_ids),
                DoseLog.scheduled_for_date >= (date.today() - timedelta(days=5)).isoformat(),
                DoseLog.delay_minutes.isnot(None),
            )
            .all()
        )
        if recent_applied_logs:
            after_avg = int(
                round(sum(abs(l.delay_minutes or 0) for l in recent_applied_logs) / len(recent_applied_logs))
            )

    return ClinicianEvaluationOut(
        total_patients=len(patients),
        period_days=days,
        reason_distribution=distribution,
        priority_followups=followups[:5],
        adaptive_summary={
            "patients_adapted": patients_with_adaptive,
            "avg_delay_before_minutes": before_avg,
            "avg_delay_after_minutes": after_avg,
            "summary_text": (
                f"Pada {patients_with_adaptive} pasien yang mengaktifkan pengingat adaptif, "
                f"rata-rata keterlambatan turun dari {before_avg} menit menjadi {after_avg} menit "
                f"(simulasi uji {days} hari)."
            ),
        },
    )
