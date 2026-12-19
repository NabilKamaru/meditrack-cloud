from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import smtplib
import urllib.parse
import urllib.request
from datetime import timedelta
from email.message import EmailMessage

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.config import (
    ALLOW_DEV_OTP_PREVIEW,
    GOOGLE_CLIENT_ID,
    JWT_SECRET,
    SMTP_FROM,
    SMTP_HOST,
    SMTP_PASS,
    SMTP_PORT,
    SMTP_USE_TLS,
    SMTP_USER,
)
from app.models import AuthVerificationCode, utcnow
from app.services.timeliness import ensure_utc

logger = logging.getLogger("meditrack.auth")


def normalize_phone_number(raw: str) -> str:
    """Normalize Indonesian / international phone numbers to E.164 format (+62...)."""
    s = re.sub(r"[\s\-().]+", "", (raw or "").strip())
    if not s:
        raise ValueError(
            "Format nomor HP tidak valid. Gunakan contoh: 081234567890 atau +6281234567890."
        )
    if s.startswith("00"):
        s = "+" + s[2:]
    if s.startswith("+"):
        digits = s[1:]
        if not digits.isdigit():
            raise ValueError(
                "Format nomor HP tidak valid. Gunakan contoh: 081234567890 atau +6281234567890."
            )
        if digits.startswith("0"):
            digits = "62" + digits[1:]
    else:
        if not s.isdigit():
            raise ValueError(
                "Format nomor HP tidak valid. Gunakan contoh: 081234567890 atau +6281234567890."
            )
        if s.startswith("0"):
            digits = "62" + s[1:]
        elif s.startswith("8"):
            digits = "62" + s
        else:
            digits = s

    if not (9 <= len(digits) <= 15):
        raise ValueError(
            "Nomor HP harus memiliki 9 hingga 15 digit. Contoh: 081234567890 atau +6281234567890."
        )
    return f"+{digits}"


def try_normalize_phone(raw: str) -> str | None:
    """Return normalized phone when input looks like a phone number; otherwise None."""
    s = (raw or "").strip()
    if "@" in s or not re.fullmatch(r"[\d+\-\s().]{8,24}", s):
        return None
    try:
        return normalize_phone_number(s)
    except ValueError:
        return None


def generate_otp_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp_code(target: str, purpose: str, code: str) -> str:
    payload = f"{JWT_SECRET}:{purpose}:{target.strip().lower()}:{code.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def issue_verification_code(
    db: Session,
    target: str,
    channel: str,
    purpose: str,
    user_id: int | None = None,
    ttl_minutes: int = 10,
) -> tuple[str, AuthVerificationCode]:
    target_norm = target.strip().lower()
    now = utcnow()
    existing_active = (
        db.query(AuthVerificationCode)
        .filter(
            AuthVerificationCode.target == target_norm,
            AuthVerificationCode.purpose == purpose,
            AuthVerificationCode.consumed_at.is_(None),
        )
        .all()
    )
    for row in existing_active:
        row.consumed_at = now

    raw_code = generate_otp_code()
    rec = AuthVerificationCode(
        user_id=user_id,
        target=target_norm,
        channel=channel,
        purpose=purpose,
        code_hash=hash_otp_code(target_norm, purpose, raw_code),
        attempts=0,
        expires_at=now + timedelta(minutes=ttl_minutes),
    )
    db.add(rec)
    db.flush()
    return raw_code, rec


def verify_otp_code(
    db: Session,
    target: str,
    purpose: str,
    code: str,
) -> AuthVerificationCode:
    target_norm = target.strip().lower()
    rec = (
        db.query(AuthVerificationCode)
        .filter(
            AuthVerificationCode.target == target_norm,
            AuthVerificationCode.purpose == purpose,
            AuthVerificationCode.consumed_at.is_(None),
        )
        .order_by(AuthVerificationCode.id.desc())
        .first()
    )
    if rec is None:
        raise HTTPException(
            status_code=400,
            detail="Kode verifikasi tidak ditemukan atau sudah digunakan. Silakan minta kode baru.",
        )

    now = utcnow()
    exp_utc = ensure_utc(rec.expires_at)
    if exp_utc is None or exp_utc < now:
        rec.consumed_at = now
        db.commit()
        raise HTTPException(
            status_code=400,
            detail="Kode verifikasi sudah kedaluwarsa. Silakan kirim ulang kode baru.",
        )

    if rec.attempts >= 5:
        rec.consumed_at = now
        db.commit()
        raise HTTPException(
            status_code=400,
            detail="Terlalu banyak percobaan kode salah. Silakan minta kode verifikasi baru.",
        )

    expected = hash_otp_code(target_norm, purpose, code)
    if not hmac.compare_digest(rec.code_hash, expected):
        rec.attempts += 1
        db.commit()
        raise HTTPException(
            status_code=400,
            detail="Kode verifikasi tidak sesuai. Silakan periksa kembali.",
        )

    rec.consumed_at = now
    db.flush()
    return rec


def send_email_verification_otp(
    to_email: str,
    user_name: str,
    code: str,
) -> tuple[str, str | None]:
    """Send 6-digit email verification code via SMTP if configured, else local demo preview."""
    clean_name = (user_name or "Pengguna").strip()
    if SMTP_HOST:
        msg = EmailMessage()
        msg["Subject"] = "Kode Verifikasi Email MediTrack"
        msg["From"] = SMTP_FROM
        msg["To"] = to_email
        msg.set_content(
            f"Halo {clean_name},\n\n"
            f"Kode verifikasi email MediTrack Anda adalah: {code}\n"
            f"Kode berlaku selama 10 menit. Jangan bagikan kode ini kepada siapa pun.\n\n"
            f"Salam hangat,\nTim MediTrack"
        )
        msg.add_alternative(
            f"""
            <div style="font-family:Arial,sans-serif;max-width:480px;margin:auto;padding:24px;border:1px solid #E2E8F0;border-radius:16px;">
              <h2 style="color:#1E40AF;margin-top:0;">Verifikasi Email MediTrack</h2>
              <p style="color:#334155;">Halo <strong>{clean_name}</strong>,</p>
              <p style="color:#334155;">Gunakan 6 digit kode berikut untuk memverifikasi alamat email akun MediTrack Anda:</p>
              <div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:12px;padding:16px;text-align:center;font-size:28px;font-weight:700;letter-spacing:6px;color:#1D4ED8;margin:16px 0;">
                {code}
              </div>
              <p style="color:#64748B;font-size:13px;">Kode berlaku selama 10 menit. Abaikan email ini jika Anda tidak merasa mendaftar.</p>
            </div>
            """,
            subtype="html",
        )
        try:
            if SMTP_PORT == 465:
                with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=12) as server:
                    if SMTP_USER and SMTP_PASS:
                        server.login(SMTP_USER, SMTP_PASS)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=12) as server:
                    if SMTP_USE_TLS:
                        server.starttls()
                    if SMTP_USER and SMTP_PASS:
                        server.login(SMTP_USER, SMTP_PASS)
                    server.send_message(msg)
            return "smtp", None
        except Exception as exc:
            logger.warning("SMTP dispatch failed for %s: %s", to_email, exc)
            if not ALLOW_DEV_OTP_PREVIEW:
                raise HTTPException(
                    status_code=502,
                    detail="Gagal mengirim email verifikasi melalui server SMTP.",
                )

    logger.info("[MediTrack Email OTP] to=%s code=%s", to_email, code)
    return "demo", (code if ALLOW_DEV_OTP_PREVIEW else None)


def send_phone_login_otp(phone_e164: str, code: str) -> tuple[str, str | None]:
    """Dispatch 6-digit phone OTP (local demo preview ready; pluggable SMS/WA gateway hook)."""
    logger.info("[MediTrack Phone OTP] to=%s code=%s", phone_e164, code)
    return "demo", (code if ALLOW_DEV_OTP_PREVIEW else None)


def verify_google_id_token(id_token: str) -> dict[str, str]:
    """Verify Google ID token via Google's official tokeninfo endpoint."""
    tok = (id_token or "").strip()
    if not tok:
        raise HTTPException(status_code=401, detail="Token Google tidak boleh kosong.")
    url = f"https://oauth2.googleapis.com/tokeninfo?id_token={urllib.parse.quote(tok)}"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=401,
            detail="Token Google tidak valid atau tidak dapat diverifikasi.",
        ) from exc

    email = str(data.get("email") or "").strip().lower()
    sub = str(data.get("sub") or "").strip()
    email_verified = data.get("email_verified")
    aud = str(data.get("aud") or "").strip()
    if not email or not sub or str(email_verified).lower() not in {"true", "1"}:
        raise HTTPException(status_code=401, detail="Akun Google belum terverifikasi atau tidak lengkap.")
    if GOOGLE_CLIENT_ID and aud != GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=401, detail="Audience token Google tidak sesuai aplikasi ini.")

    name = str(data.get("name") or "").strip() or email.split("@")[0]
    return {"email": email, "name": name, "google_id": sub}
