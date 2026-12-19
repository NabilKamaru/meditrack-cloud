from __future__ import annotations

import secrets
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.config import ALLOW_DEV_OTP_PREVIEW, GOOGLE_CLIENT_ID, SMTP_HOST
from app.database import get_db
from app.models import AuditLog, ClinicianPatient, Notification, User
from app.schemas import (
    AuthProvidersOut,
    DemoAccountOut,
    EmailVerificationConfirmRequest,
    EmailVerificationSendRequest,
    GoogleLoginRequest,
    LoginRequest,
    LoginResponse,
    OtpDispatchResponse,
    PhoneOtpRequest,
    PhoneOtpVerifyRequest,
    RefreshTokenRequest,
    RegisterRequest,
    UserOut,
)
from app.seed import hash_password
from app.services.auth_verification import (
    issue_verification_code,
    normalize_phone_number,
    send_email_verification_otp,
    send_phone_login_otp,
    try_normalize_phone,
    verify_google_id_token,
    verify_otp_code,
)
from app.services.gamification import compute_flame_status
from app.services.security import (
    create_access_token,
    create_refresh_token,
    get_auth_context,
    get_user_from_token,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _to_user_out(user: User) -> UserOut:
    flame = compute_flame_status(user)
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


def _next_user_code(db: Session, role: str) -> str:
    prefix = "MT-MED" if role == "clinician" else "MT-2026"
    count_role = db.query(User).filter(User.role == role).count() + 1
    user_code = f"{prefix}-{count_role:03d}"
    while db.query(User).filter(User.user_code == user_code).first():
        count_role += 1
        user_code = f"{prefix}-{count_role:03d}"
    return user_code


def _link_default_clinician_if_patient(db: Session, user: User) -> None:
    if user.role == "patient":
        clinician = db.query(User).filter(User.role == "clinician").order_by(User.id.asc()).first()
        if clinician:
            db.add(ClinicianPatient(clinician_id=clinician.id, patient_id=user.id))


def _build_login_response(
    user: User,
    *,
    verification_sent: bool = False,
    delivery_mode: str | None = None,
    dev_otp_code: str | None = None,
) -> LoginResponse:
    return LoginResponse(
        access_token=create_access_token(user),
        refresh_token=create_refresh_token(user),
        user=_to_user_out(user),
        verification_sent=verification_sent,
        delivery_mode=delivery_mode,
        dev_otp_code=dev_otp_code,
    )


@router.get("/providers", response_model=AuthProvidersOut)
def get_auth_providers() -> AuthProvidersOut:
    return AuthProvidersOut(
        google_oauth_configured=bool(GOOGLE_CLIENT_ID),
        smtp_configured=bool(SMTP_HOST),
        phone_otp_enabled=True,
        email_verification_enabled=True,
    )


@router.get("/demo-accounts", response_model=list[DemoAccountOut])
def get_demo_accounts(db: Session = Depends(get_db)) -> list[DemoAccountOut]:
    users = db.query(User).order_by(User.id.asc()).all()
    results: list[DemoAccountOut] = []
    for u in users:
        if u.role == "clinician":
            cnt = db.query(ClinicianPatient).filter(ClinicianPatient.clinician_id == u.id).count()
            subtitle = f"Pemantauan {cnt} pasien kronis"
        else:
            subtitle = u.chronic_condition or "Pasien Terpantau"
        results.append(
            DemoAccountOut(
                id=u.id,
                user_code=u.user_code,
                name=u.name,
                email=u.email,
                phone_number=u.phone_number,
                role=u.role,  # type: ignore[arg-type]
                subtitle=subtitle,
                risk_level=u.risk_level,
            )
        )
    return results


@router.post("/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> LoginResponse:
    ident = payload.identifier.strip()
    phone_norm = try_normalize_phone(ident)
    filters = [User.email.ilike(ident), User.user_code.ilike(ident)]
    if phone_norm:
        filters.append(User.phone_number == phone_norm)

    user = db.query(User).filter(or_(*filters)).first()
    if not user:
        raise HTTPException(
            status_code=404,
            detail="Akun tidak ditemukan. Periksa email, nomor HP, atau nomor ID.",
        )
    if payload.role and user.role != payload.role:
        raise HTTPException(
            status_code=400,
            detail=f"Akun ini terdaftar sebagai {'Tenaga Medis' if user.role == 'clinician' else 'Pasien'}.",
        )
    if payload.password and user.password_hash != hash_password(payload.password):
        raise HTTPException(status_code=401, detail="Kata sandi tidak sesuai.")

    return _build_login_response(user)


@router.post("/register", response_model=LoginResponse, status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> LoginResponse:
    email_clean = payload.email.strip().lower()
    if "@" not in email_clean:
        raise HTTPException(status_code=400, detail="Format email tidak valid.")
    if db.query(User).filter(User.email.ilike(email_clean)).first():
        raise HTTPException(status_code=409, detail="Email sudah terdaftar. Silakan masuk dengan akun Anda.")

    phone_norm: str | None = None
    if payload.phone_number and payload.phone_number.strip():
        try:
            phone_norm = normalize_phone_number(payload.phone_number)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if db.query(User).filter(User.phone_number == phone_norm).first():
            raise HTTPException(
                status_code=409,
                detail="Nomor HP sudah terdaftar. Silakan masuk menggunakan nomor HP Anda.",
            )

    user_code = _next_user_code(db, payload.role)
    user = User(
        user_code=user_code,
        name=payload.name.strip(),
        email=email_clean,
        phone_number=phone_norm,
        email_verified=False,
        phone_verified=False,
        auth_provider="local",
        password_hash=hash_password(payload.password),
        role=payload.role,
        chronic_condition=(
            payload.chronic_condition.strip()
            if payload.role == "patient" and payload.chronic_condition
            else None
        ),
        risk_level="STABLE",
        points=0,
        streak_days=0,
    )
    db.add(user)
    db.flush()

    _link_default_clinician_if_patient(db, user)

    otp_code, _ = issue_verification_code(
        db, target=email_clean, channel="email", purpose="EMAIL_VERIFY", user_id=user.id
    )
    delivery_mode, dev_code = send_email_verification_otp(email_clean, user.name, otp_code)

    db.add(
        Notification(
            user_id=user.id,
            title="Selamat Datang di MediTrack",
            message=f"Akun Anda terdaftar dengan kode {user_code}. Segera verifikasi email {email_clean}.",
            category="ACCOUNT",
        )
    )
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_role=user.role,
            action="USER_REGISTERED",
            target_type="user",
            target_id=user.id,
            details=f"Registrasi akun baru {user.user_code} (verifikasi email dikirim via {delivery_mode})",
        )
    )
    db.commit()
    db.refresh(user)
    return _build_login_response(
        user,
        verification_sent=True,
        delivery_mode=delivery_mode,
        dev_otp_code=dev_code,
    )


@router.post("/email/send-verification", response_model=OtpDispatchResponse)
def send_email_verification(
    payload: EmailVerificationSendRequest,
    auth_user: User | None = Depends(get_auth_context),
    db: Session = Depends(get_db),
) -> OtpDispatchResponse:
    raw_email = (payload.email or (auth_user.email if auth_user else "")).strip().lower()
    if not raw_email or "@" not in raw_email:
        raise HTTPException(status_code=400, detail="Masukkan alamat email yang valid.")

    user = db.query(User).filter(User.email.ilike(raw_email)).first()
    if not user:
        raise HTTPException(status_code=404, detail="Akun dengan email tersebut tidak ditemukan.")

    if user.email_verified:
        return OtpDispatchResponse(
            sent=False,
            already_verified=True,
            target=user.email,
            channel="email",
            delivery_mode="none",
            message="Email Anda sudah terverifikasi.",
        )

    otp_code, _ = issue_verification_code(
        db, target=user.email, channel="email", purpose="EMAIL_VERIFY", user_id=user.id
    )
    delivery_mode, dev_code = send_email_verification_otp(user.email, user.name, otp_code)
    db.commit()

    msg = (
        f"Kode verifikasi 6 digit telah dikirim ke {user.email}."
        if delivery_mode == "smtp"
        else f"Kode verifikasi untuk {user.email} siap digunakan (mode simulasi lokal)."
    )
    return OtpDispatchResponse(
        sent=True,
        already_verified=False,
        target=user.email,
        channel="email",
        delivery_mode=delivery_mode,
        expires_in_seconds=600,
        message=msg,
        dev_otp_code=dev_code,
    )


@router.post("/email/verify", response_model=LoginResponse)
def verify_email_code(
    payload: EmailVerificationConfirmRequest,
    db: Session = Depends(get_db),
) -> LoginResponse:
    email_clean = payload.email.strip().lower()
    user = db.query(User).filter(User.email.ilike(email_clean)).first()
    if not user:
        raise HTTPException(status_code=404, detail="Akun dengan email tersebut tidak ditemukan.")

    verify_otp_code(db, email_clean, "EMAIL_VERIFY", payload.code)
    user.email_verified = True
    db.add(
        Notification(
            user_id=user.id,
            title="Email Terverifikasi",
            message=f"Alamat email {user.email} berhasil diverifikasi.",
            category="ACCOUNT",
        )
    )
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_role=user.role,
            action="EMAIL_VERIFIED",
            target_type="user",
            target_id=user.id,
            details=f"Verifikasi email {user.email} berhasil.",
        )
    )
    db.commit()
    db.refresh(user)
    return _build_login_response(user)


@router.post("/phone/request-otp", response_model=OtpDispatchResponse)
def request_phone_otp(payload: PhoneOtpRequest, db: Session = Depends(get_db)) -> OtpDispatchResponse:
    try:
        phone_e164 = normalize_phone_number(payload.phone_number)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = db.query(User).filter(User.phone_number == phone_e164).first()
    if existing and payload.role and existing.role != payload.role:
        raise HTTPException(
            status_code=400,
            detail=f"Nomor HP ini terdaftar sebagai {'Tenaga Medis' if existing.role == 'clinician' else 'Pasien'}.",
        )

    otp_code, _ = issue_verification_code(
        db,
        target=phone_e164,
        channel="phone",
        purpose="PHONE_LOGIN",
        user_id=existing.id if existing else None,
    )
    delivery_mode, dev_code = send_phone_login_otp(phone_e164, otp_code)
    db.commit()

    return OtpDispatchResponse(
        sent=True,
        already_verified=False,
        target=phone_e164,
        channel="phone",
        delivery_mode=delivery_mode,
        expires_in_seconds=600,
        is_new_user=existing is None,
        message=f"Kode OTP masuk telah disiapkan untuk nomor {phone_e164}.",
        dev_otp_code=dev_code,
    )


@router.post("/phone/verify-otp", response_model=LoginResponse)
def verify_phone_otp(payload: PhoneOtpVerifyRequest, db: Session = Depends(get_db)) -> LoginResponse:
    try:
        phone_e164 = normalize_phone_number(payload.phone_number)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    verify_otp_code(db, phone_e164, "PHONE_LOGIN", payload.code)

    user = db.query(User).filter(User.phone_number == phone_e164).first()
    if user:
        if payload.role and user.role != payload.role:
            raise HTTPException(
                status_code=400,
                detail=f"Nomor HP ini terdaftar sebagai {'Tenaga Medis' if user.role == 'clinician' else 'Pasien'}.",
            )
        user.phone_verified = True
        db.add(
            AuditLog(
                actor_id=user.id,
                actor_role=user.role,
                action="PHONE_OTP_LOGIN",
                target_type="user",
                target_id=user.id,
                details=f"Masuk menggunakan OTP nomor HP {phone_e164}.",
            )
        )
        db.commit()
        db.refresh(user)
        return _build_login_response(user)

    digits = phone_e164.lstrip("+")
    user_code = _next_user_code(db, payload.role)
    placeholder_email = f"hp.{digits}@phone.meditrack.id"
    if db.query(User).filter(User.email == placeholder_email).first():
        placeholder_email = f"hp.{digits}.{secrets.token_hex(2)}@phone.meditrack.id"

    display_name = (payload.name or "").strip() or f"Pengguna {phone_e164[-4:]}"
    user = User(
        user_code=user_code,
        name=display_name,
        email=placeholder_email,
        phone_number=phone_e164,
        email_verified=False,
        phone_verified=True,
        auth_provider="phone",
        password_hash=hash_password(secrets.token_hex(16)),
        role=payload.role,
        chronic_condition=(
            payload.chronic_condition.strip()
            if payload.role == "patient" and payload.chronic_condition
            else None
        ),
        risk_level="STABLE",
        points=0,
        streak_days=0,
    )
    db.add(user)
    db.flush()
    _link_default_clinician_if_patient(db, user)
    db.add(
        Notification(
            user_id=user.id,
            title="Selamat Datang di MediTrack",
            message=f"Akun nomor HP {phone_e164} aktif dengan kode {user_code}.",
            category="ACCOUNT",
        )
    )
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_role=user.role,
            action="PHONE_OTP_REGISTER",
            target_type="user",
            target_id=user.id,
            details=f"Registrasi & login via OTP nomor HP {phone_e164}.",
        )
    )
    db.commit()
    db.refresh(user)
    return _build_login_response(user)


@router.post("/google", response_model=LoginResponse)
def login_with_google(payload: GoogleLoginRequest, db: Session = Depends(get_db)) -> LoginResponse:
    if payload.id_token and payload.id_token.strip():
        info = verify_google_id_token(payload.id_token)
        email_clean = info["email"]
        display_name = info["name"]
        google_sub = info["google_id"]
    else:
        if GOOGLE_CLIENT_ID and not ALLOW_DEV_OTP_PREVIEW:
            raise HTTPException(
                status_code=401,
                detail="Token Google (id_token) wajib disertakan saat Google OAuth aktif.",
            )
        email_clean = (payload.email or "").strip().lower()
        if not email_clean or "@" not in email_clean:
            raise HTTPException(status_code=400, detail="Masukkan email Google yang valid.")
        display_name = (payload.name or "").strip() or email_clean.split("@")[0].replace(".", " ").title()
        google_sub = (payload.google_id or "").strip() or f"google-demo-{email_clean}"

    user = (
        db.query(User)
        .filter(or_(User.google_id == google_sub, User.email.ilike(email_clean)))
        .first()
    )
    if user:
        if payload.role and user.role != payload.role:
            raise HTTPException(
                status_code=400,
                detail=f"Akun Google {email_clean} terdaftar sebagai {'Tenaga Medis' if user.role == 'clinician' else 'Pasien'}.",
            )
        if not user.google_id:
            user.google_id = google_sub
        user.email_verified = True
        db.add(
            AuditLog(
                actor_id=user.id,
                actor_role=user.role,
                action="GOOGLE_LOGIN",
                target_type="user",
                target_id=user.id,
                details=f"Masuk dengan akun Google {email_clean}.",
            )
        )
        db.commit()
        db.refresh(user)
        return _build_login_response(user)

    user_code = _next_user_code(db, payload.role)
    user = User(
        user_code=user_code,
        name=display_name,
        email=email_clean,
        email_verified=True,
        phone_verified=False,
        google_id=google_sub,
        auth_provider="google",
        password_hash=hash_password(secrets.token_hex(16)),
        role=payload.role,
        chronic_condition="Hipertensi Kronis" if payload.role == "patient" else None,
        risk_level="STABLE",
        points=0,
        streak_days=0,
    )
    db.add(user)
    db.flush()
    _link_default_clinician_if_patient(db, user)
    db.add(
        Notification(
            user_id=user.id,
            title="Selamat Datang di MediTrack",
            message=f"Akun Google {email_clean} berhasil terhubung ({user_code}).",
            category="ACCOUNT",
        )
    )
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_role=user.role,
            action="GOOGLE_REGISTER",
            target_type="user",
            target_id=user.id,
            details=f"Registrasi & masuk via Google ({email_clean}).",
        )
    )
    db.commit()
    db.refresh(user)
    return _build_login_response(user)


@router.post("/refresh", response_model=LoginResponse)
def refresh_token_endpoint(payload: RefreshTokenRequest, db: Session = Depends(get_db)) -> LoginResponse:
    user = get_user_from_token(payload.refresh_token, db, expected_type="refresh")
    return _build_login_response(user)


@router.get("/me", response_model=UserOut)
def get_me(auth_user: User | None = Depends(get_auth_context)) -> UserOut:
    if auth_user is None:
        raise HTTPException(status_code=401, detail="Token autentikasi diperlukan.")
    return _to_user_out(auth_user)
