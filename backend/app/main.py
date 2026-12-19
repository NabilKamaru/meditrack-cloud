from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import STATIC_DIR, WEB_DIST_DIR, ensure_bundled_static_assets
from app.database import Base, SessionLocal, engine, ensure_schema_migrations
from app.routers import auth, clinician, notifications, patient, system
from app.seed import seed_database
from app.services.scheduler import start_background_scheduler, stop_background_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_bundled_static_assets()
    Base.metadata.create_all(bind=engine)
    ensure_schema_migrations(engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()
    start_background_scheduler()
    try:
        yield
    finally:
        await stop_background_scheduler()


app = FastAPI(
    title="MediTrack API",
    version="1.1.0",
    description="Backend API dan Pipeline Verifikasi YOLO11 untuk MediTrack (LKTIN PWT XIV 2027).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(system.router)
app.include_router(auth.router)
app.include_router(patient.router)
app.include_router(clinician.router)
app.include_router(notifications.router)

if WEB_DIST_DIR.exists() and (WEB_DIST_DIR / "index.html").exists():
    expo_dir = WEB_DIST_DIR / "_expo"
    if expo_dir.exists():
        app.mount("/_expo", StaticFiles(directory=str(expo_dir)), name="web_expo")
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web_assets")

    _web_root = WEB_DIST_DIR.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_bundled_web_app(full_path: str):
        clean_path = full_path.lstrip("/")
        if clean_path.startswith("api/") or clean_path.startswith("static/"):
            raise HTTPException(status_code=404, detail="Not found")
        if clean_path:
            candidate = (_web_root / clean_path).resolve()
            if _web_root in candidate.parents and candidate.is_file():
                return FileResponse(str(candidate))
        return FileResponse(str(_web_root / "index.html"))
