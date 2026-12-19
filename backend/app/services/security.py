from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.config import ENFORCE_JWT, JWT_ACCESS_MINUTES, JWT_REFRESH_DAYS, JWT_SECRET
from app.database import get_db
from app.models import ClinicianPatient, User

JWT_ALGORITHM = "HS256"


def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "role": user.role,
        "code": user.user_code,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=JWT_ACCESS_MINUTES)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def create_refresh_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "role": user.role,
        "type": "refresh",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(days=JWT_REFRESH_DAYS)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_jwt_token(token: str, expected_type: str | None = None) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=401, detail="Sesi token telah berakhir. Silakan masuk ulang.") from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Token autentikasi tidak valid.") from exc

    if expected_type and payload.get("type") != expected_type:
        raise HTTPException(status_code=401, detail="Jenis token tidak sesuai.")
    return payload


def get_user_from_token(token: str, db: Session, expected_type: str | None = "access") -> User:
    payload = decode_jwt_token(token, expected_type=expected_type)
    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Token tidak memuat identitas pengguna.") from exc
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="Akun pengguna tidak ditemukan.")
    return user


def get_auth_context(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> User | None:
    """Validate Bearer JWT strictly if supplied (or always when ENFORCE_JWT=True)."""
    if not authorization:
        if ENFORCE_JWT:
            raise HTTPException(status_code=401, detail="Autentikasi diperlukan.")
        return None

    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(status_code=401, detail="Format header Authorization tidak valid.")
    return get_user_from_token(parts[1].strip(), db, expected_type="access")


def assert_patient_access(auth_user: User | None, target_patient_id: int, db: Session) -> None:
    if auth_user is None:
        return
    if auth_user.role == "patient":
        if auth_user.id != target_patient_id:
            raise HTTPException(status_code=403, detail="Akses ditolak untuk data pasien lain.")
        return
    if auth_user.role == "clinician":
        link = (
            db.query(ClinicianPatient)
            .filter(
                ClinicianPatient.clinician_id == auth_user.id,
                ClinicianPatient.patient_id == target_patient_id,
            )
            .first()
        )
        if not link:
            raise HTTPException(status_code=403, detail="Pasien tidak berada dalam pemantauan Anda.")
        return
    raise HTTPException(status_code=403, detail="Peran pengguna tidak memiliki izin.")


def assert_clinician_access(auth_user: User | None, clinician_id: int | None = None) -> None:
    if auth_user is None:
        return
    if auth_user.role != "clinician":
        raise HTTPException(status_code=403, detail="Khusus akun tenaga medis.")
    if clinician_id is not None and auth_user.id != clinician_id:
        raise HTTPException(status_code=403, detail="Akses ditolak untuk akun tenaga medis lain.")


def assert_self_access(auth_user: User | None, target_user_id: int) -> None:
    if auth_user is None:
        return
    if auth_user.id != target_user_id:
        raise HTTPException(status_code=403, detail="Akses ditolak untuk akun pengguna lain.")
