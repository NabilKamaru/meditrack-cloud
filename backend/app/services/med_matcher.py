from __future__ import annotations

import base64
import difflib
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import GEMINI_API_KEY, STATIC_DIR

_ocr_engine: Any = None
_ocr_unavailable = False


def get_ocr_ready() -> bool:
    return not _ocr_unavailable and _get_ocr_engine() is not None


def _get_ocr_engine() -> Any:
    global _ocr_engine, _ocr_unavailable
    if _ocr_unavailable:
        return None
    if _ocr_engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ocr_engine = RapidOCR()
        except Exception:
            _ocr_unavailable = True
            return None
    return _ocr_engine


def _extract_ocr_text(img: np.ndarray) -> str:
    """Extract uppercase alphanumeric text from medicine blister/bottle with rotation retry."""
    engine = _get_ocr_engine()
    if engine is None:
        return ""

    h, w = img.shape[:2]
    if max(h, w) > 960:
        sc = 960.0 / float(max(h, w))
        img = cv2.resize(img, (int(w * sc), int(h * sc)))

    def _run_pass(candidate: np.ndarray) -> list[str]:
        try:
            res, _ = engine(candidate)
        except Exception:
            return []
        if not res:
            return []
        texts: list[str] = []
        for item in res:
            if len(item) >= 2 and isinstance(item[1], str):
                score = float(item[2]) if len(item) >= 3 else 1.0
                if score >= 0.45 and item[1].strip():
                    texts.append(item[1].strip().upper())
        return texts

    found = _run_pass(img)
    if not found:
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            found = _run_pass(cv2.rotate(img, rot))
            if found:
                break
    return " ".join(found)


def _score_ocr_match(ocr_text: str, med_name: str, dosage: str = "") -> float:
    """Compute fuzzy similarity (0..1) between recognized package text and medication name/dosage."""
    if not ocr_text.strip():
        return 0.0
    clean_ocr = re.sub(r"[^A-Z0-9\s]", " ", ocr_text.upper())
    ocr_tokens = [t for t in clean_ocr.split() if len(t) >= 2]
    if not ocr_tokens:
        return 0.0

    raw_name_tokens = [
        t
        for t in re.sub(r"[^A-Z0-9\s]", " ", f"{med_name} {dosage}".upper()).split()
        if len(t) >= 2
    ]
    # Filter out generic dosage/form words for primary drug name matching
    unit_words = {"MG", "MCG", "ML", "TAB", "TABLET", "KAPSUL", "CAPSULE", "SIRUP", "SYRUP"}
    primary_tokens = [t for t in raw_name_tokens if t not in unit_words and not t.isdigit()]
    if not primary_tokens:
        primary_tokens = raw_name_tokens
    if not primary_tokens:
        return 0.0

    token_scores: list[float] = []
    for pt in primary_tokens:
        if pt in clean_ocr:
            token_scores.append(1.0)
            continue
        best = max(difflib.SequenceMatcher(None, pt, ot).ratio() for ot in ocr_tokens)
        token_scores.append(best if best >= 0.72 else 0.0)

    base_score = sum(token_scores) / len(token_scores)
    # Small bonus if numeric strength (e.g. "500") also appears in OCR text
    nums = [t for t in raw_name_tokens if t.isdigit()]
    if nums and base_score >= 0.72 and any(n in clean_ocr for n in nums):
        base_score = min(1.0, base_score + 0.08)
    return round(base_score, 4)


@dataclass
class MedicationMatchResult:
    match_status: str  # SESUAI | TIDAK_COCOK | KURANG_JELAS
    detected_name: str
    confidence_score: int
    reference_image_used: bool
    reason: str
    summary_text: str


def _resolve_static_image(url: str | None) -> Path | None:
    if not url:
        return None
    clean = url.lstrip("/")
    if clean.startswith("static/"):
        clean = clean[len("static/"):]
    path = STATIC_DIR / clean
    return path if path.exists() else None


def _compare_images_cv(captured: np.ndarray, ref_img: np.ndarray) -> float:
    """Compute visual similarity score (0.0..1.0) via HSV histogram correlation + ORB descriptors."""
    cap_hsv = cv2.cvtColor(cv2.resize(captured, (240, 240)), cv2.COLOR_BGR2HSV)
    ref_hsv = cv2.cvtColor(cv2.resize(ref_img, (240, 240)), cv2.COLOR_BGR2HSV)

    h1 = cv2.calcHist([cap_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    h2 = cv2.calcHist([ref_hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    hist_sim = max(0.0, float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)))

    orb_sim = 0.0
    try:
        orb = cv2.ORB_create(nfeatures=250)
        kp1, des1 = orb.detectAndCompute(cv2.cvtColor(cap_hsv, cv2.COLOR_HSV2BGR), None)
        kp2, des2 = orb.detectAndCompute(cv2.cvtColor(ref_hsv, cv2.COLOR_HSV2BGR), None)
        if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            good = [m for m in matches if m.distance < 55]
            orb_sim = min(1.0, len(good) / 25.0)
    except Exception:
        pass

    return 0.65 * hist_sim + 0.35 * orb_sim


def _gemini_verify(
    captured_bytes: bytes,
    target_med: dict[str, Any],
    other_meds: list[dict[str, Any]],
) -> MedicationMatchResult | None:
    if not GEMINI_API_KEY:
        return None
    try:
        parts: list[dict[str, Any]] = [
            {"text": "GAMBAR 1 — TANGKAPAN KAMERA OBAT PASIEN SAAT INI:"},
            {
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(captured_bytes).decode("ascii"),
                }
            },
        ]
        ref_path = _resolve_static_image(target_med.get("reference_image_url"))
        ref_used = False
        if ref_path is not None:
            ref_used = True
            parts.append(
                {
                    "text": (
                        f"GAMBAR 2 — FOTO REFERENSI DOKTER UNTUK OBAT TARGET "
                        f"({target_med['name']} · {target_med['dosage']}):"
                    )
                }
            )
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(ref_path.read_bytes()).decode("ascii"),
                    }
                }
            )

        for other in other_meds[:2]:
            opath = _resolve_static_image(other.get("reference_image_url"))
            if opath is not None:
                parts.append({"text": f"PEMBANDING OBAT LAIN PASIEN ({other['name']}):"})
                parts.append(
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": base64.b64encode(opath.read_bytes()).decode("ascii"),
                        }
                    }
                )

        prompt = (
            f"Periksa apakah obat pada GAMBAR 1 cocok dengan obat target:\n"
            f"- Nama Obat Target: {target_med['name']} ({target_med['dosage']})\n"
            f"- Catatan Referensi: {target_med.get('reference_notes') or '-'}\n"
            f"Jawab ONLY JSON valid dengan field: "
            f'matchStatus ("SESUAI"|"TIDAK_COCOK"|"KURANG_JELAS"), '
            f'detectedName (string), confidenceScore (0-100 int), reason (1 kalimat Bahasa Indonesia).'
        )
        parts.append({"text": prompt})

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
        )
        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_text)
            status = parsed.get("matchStatus", "KURANG_JELAS")
            if status not in ("SESUAI", "TIDAK_COCOK", "KURANG_JELAS"):
                status = "KURANG_JELAS"
            detected = str(parsed.get("detectedName") or target_med["name"])
            conf = int(max(0, min(100, int(parsed.get("confidenceScore", 70)))))
            reason = str(parsed.get("reason") or "Pemeriksaan visual foto obat selesai.")
            return MedicationMatchResult(
                match_status=status,
                detected_name=detected,
                confidence_score=conf,
                reference_image_used=ref_used,
                reason=reason,
                summary_text=f"Pencocokan foto obat: {status} ({detected}, {conf}%). {reason}",
            )
    except Exception:
        return None


def verify_medication_photo(
    captured_bytes: bytes,
    target_med: dict[str, Any],
    other_meds: list[dict[str, Any]],
) -> MedicationMatchResult:
    """Verify captured medication photo against doctor's reference image (Gemini or offline CV)."""
    gemini_res = _gemini_verify(captured_bytes, target_med, other_meds)
    if gemini_res is not None:
        return gemini_res

    np_buf = np.frombuffer(captured_bytes, dtype=np.uint8)
    cap_img = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if cap_img is None:
        return MedicationMatchResult(
            match_status="KURANG_JELAS",
            detected_name="Tidak terbaca",
            confidence_score=0,
            reference_image_used=False,
            reason="Foto obat tidak valid atau gagal terbaca.",
            summary_text="Foto obat gagal terbaca. Ambil ulang foto dengan pencahayaan cukup.",
        )

    gray = cv2.cvtColor(cap_img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if brightness < 30 or sharpness < 12:
        return MedicationMatchResult(
            match_status="KURANG_JELAS",
            detected_name="Kurang jelas",
            confidence_score=28,
            reference_image_used=False,
            reason="Foto terlalu gelap atau buram. Dekatkan kemasan obat ke kamera di cahaya terang.",
            summary_text="Kemasan obat kurang jelas karena cahaya redup atau buram.",
        )

    ocr_text = _extract_ocr_text(cap_img)
    ocr_target_score = _score_ocr_match(ocr_text, target_med["name"], target_med.get("dosage", ""))
    best_ocr_other_name: str | None = None
    best_ocr_other_score = 0.0
    for other in other_meds:
        oscore = _score_ocr_match(ocr_text, other["name"], other.get("dosage", ""))
        if oscore > best_ocr_other_score:
            best_ocr_other_score = oscore
            best_ocr_other_name = other["name"]

    if (
        best_ocr_other_name
        and best_ocr_other_score >= 0.75
        and best_ocr_other_score > ocr_target_score + 0.15
    ):
        conf = int(min(97, round(best_ocr_other_score * 100)))
        return MedicationMatchResult(
            match_status="TIDAK_COCOK",
            detected_name=best_ocr_other_name,
            confidence_score=conf,
            reference_image_used=False,
            reason=(
                f"Label kemasan terbaca OCR sebagai {best_ocr_other_name}, berbeda dari jadwal target "
                f"({target_med['name']})."
            ),
            summary_text=(
                f"Peringatan OCR: Kemasan terbaca {best_ocr_other_name} "
                f"(teks: {ocr_text[:60]}), tidak sesuai jadwal {target_med['name']}."
            ),
        )

    if ocr_target_score >= 0.72:
        conf = int(max(85, min(97, round(ocr_target_score * 97))))
        ref_exists = _resolve_static_image(target_med.get("reference_image_url")) is not None
        return MedicationMatchResult(
            match_status="SESUAI",
            detected_name=target_med["name"],
            confidence_score=conf,
            reference_image_used=ref_exists,
            reason=(
                f"Teks label kemasan terbaca OCR cocok dengan {target_med['name']} "
                f"({target_med.get('dosage', '')})."
            ),
            summary_text=f"Label obat terverifikasi OCR sesuai ({target_med['name']}).",
        )

    ref_path = _resolve_static_image(target_med.get("reference_image_url"))
    if ref_path is None:
        return MedicationMatchResult(
            match_status="SESUAI",
            detected_name=target_med["name"],
            confidence_score=76,
            reference_image_used=False,
            reason="Foto obat jelas. Belum ada foto referensi dokter sehingga dicatat sebagai indikasi awal.",
            summary_text=f"Foto obat jelas untuk {target_med['name']}. Dokter akan meninjau kecocokan kemasan.",
        )

    ref_img = cv2.imread(str(ref_path))
    if ref_img is None:
        return MedicationMatchResult(
            match_status="KURANG_JELAS",
            detected_name="Kurang jelas",
            confidence_score=40,
            reference_image_used=False,
            reason="Foto referensi dokter tidak dapat dimuat.",
            summary_text="Foto referensi belum dapat dibandingkan.",
        )

    target_sim = _compare_images_cv(cap_img, ref_img)

    best_other_name = None
    best_other_sim = 0.0
    for other in other_meds:
        opath = _resolve_static_image(other.get("reference_image_url"))
        if opath is not None:
            o_img = cv2.imread(str(opath))
            if o_img is not None:
                sim = _compare_images_cv(cap_img, o_img)
                if sim > best_other_sim:
                    best_other_sim = sim
                    best_other_name = other["name"]

    if best_other_name and best_other_sim > target_sim + 0.12 and best_other_sim >= 0.50:
        conf = int(round(best_other_sim * 100))
        return MedicationMatchResult(
            match_status="TIDAK_COCOK",
            detected_name=best_other_name,
            confidence_score=conf,
            reference_image_used=True,
            reason=f"Kemasan lebih mirip dengan {best_other_name} daripada jadwal target ({target_med['name']}).",
            summary_text=f"Peringatan: Obat terindikasi berbeda dengan jadwal ({best_other_name}).",
        )

    if target_sim >= 0.48:
        conf = int(min(97, round(target_sim * 100 + 15)))
        return MedicationMatchResult(
            match_status="SESUAI",
            detected_name=target_med["name"],
            confidence_score=conf,
            reference_image_used=True,
            reason=f"Kemasan visual cocok dengan foto referensi dokter untuk {target_med['name']}.",
            summary_text=f"Foto obat sesuai dengan referensi dokter ({target_med['name']}).",
        )

    conf = int(max(30, round(target_sim * 100)))
    return MedicationMatchResult(
        match_status="KURANG_JELAS",
        detected_name=target_med["name"],
        confidence_score=conf,
        reference_image_used=True,
        reason="Kemasan belum terlihat jelas dibandingkan foto referensi dokter. Arahkan label obat lebih jelas.",
        summary_text="Kemasan obat kurang jelas saat dicocokkan dengan foto referensi dokter.",
    )
