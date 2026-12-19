from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IS_FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR)) if IS_FROZEN else BASE_DIR
_DEFAULT_DATA_DIR = (
    (Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "MediTrack") if IS_FROZEN else BASE_DIR
)
DATA_DIR = Path(os.getenv("MEDITRACK_DATA_DIR", str(_DEFAULT_DATA_DIR)))
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = DATA_DIR / "meditrack.db"
DATABASE_URL = os.getenv("MEDITRACK_DB_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

STATIC_DIR = DATA_DIR / "static"
FRAMES_DIR = STATIC_DIR / "frames"
VIDEOS_DIR = STATIC_DIR / "videos"
MEDS_DIR = STATIC_DIR / "meds"
WEIGHTS_DIR = BUNDLE_DIR / "weights"
WEB_DIST_DIR = Path(
    os.getenv(
        "MEDITRACK_WEB_DIST_DIR",
        str((BUNDLE_DIR / "web_dist") if IS_FROZEN else (BASE_DIR.parent / "mobile" / "dist")),
    )
)

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
MEDS_DIR.mkdir(parents=True, exist_ok=True)
if not IS_FROZEN:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def ensure_bundled_static_assets() -> None:
    """Copy bundled reference medication images into writable DATA_DIR/static/meds in frozen desktop or cloud mode."""
    MEDS_DIR.mkdir(parents=True, exist_ok=True)
    meds_resolved = MEDS_DIR.resolve()
    for candidate in (BUNDLE_DIR / "static" / "meds", BASE_DIR / "static" / "meds"):
        if not candidate.exists() or candidate.resolve() == meds_resolved:
            continue
        for src in candidate.iterdir():
            if src.is_file():
                dst = MEDS_DIR / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)

LLM_API_KEY = os.getenv("MEDITRACK_LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("MEDITRACK_LLM_MODEL", "gemini-2.5-flash").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

JWT_SECRET = os.getenv("MEDITRACK_JWT_SECRET", "meditrack-lktin-2027-dev-secret-change-in-prod")
JWT_ACCESS_MINUTES = int(os.getenv("MEDITRACK_JWT_ACCESS_MINUTES", "720"))
JWT_REFRESH_DAYS = int(os.getenv("MEDITRACK_JWT_REFRESH_DAYS", "7"))
ENFORCE_JWT = os.getenv("MEDITRACK_ENFORCE_JWT", "false").lower() in {"1", "true", "yes"}
REDIS_URL = os.getenv("MEDITRACK_REDIS_URL", "").strip()

SMTP_HOST = os.getenv("MEDITRACK_SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("MEDITRACK_SMTP_PORT", "587"))
SMTP_USER = os.getenv("MEDITRACK_SMTP_USER", "").strip()
SMTP_PASS = os.getenv("MEDITRACK_SMTP_PASS", "").strip()
SMTP_FROM = os.getenv("MEDITRACK_SMTP_FROM", "").strip() or SMTP_USER or "no-reply@meditrack.id"
SMTP_USE_TLS = os.getenv("MEDITRACK_SMTP_TLS", "true").lower() in {"1", "true", "yes"}
GOOGLE_CLIENT_ID = os.getenv("MEDITRACK_GOOGLE_CLIENT_ID", "").strip()
ALLOW_DEV_OTP_PREVIEW = os.getenv("MEDITRACK_ALLOW_DEV_OTP_PREVIEW", "true").lower() in {"1", "true", "yes"}
