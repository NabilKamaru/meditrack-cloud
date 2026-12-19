from __future__ import annotations

import json
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.config import ENFORCE_JWT
import app.database as db_module
from app.database import get_db
from app.models import AuditLog, Notification, User
from app.schemas import AuditLogOut, NotificationOut
from app.services.realtime import realtime_manager
from app.services.security import assert_self_access, get_auth_context, get_user_from_token

router = APIRouter(prefix="/api/v1", tags=["notifications"])


@router.get("/notifications", response_model=list[NotificationOut])
def list_notifications(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> list[NotificationOut]:
    assert_self_access(auth_user, user_id)
    rows = (
        db.query(Notification)
        .filter(Notification.user_id == user_id)
        .order_by(Notification.created_at.desc())
        .limit(30)
        .all()
    )
    return [
        NotificationOut(
            id=r.id,
            user_id=r.user_id,
            title=r.title,
            message=r.message,
            category=r.category,
            is_read=r.is_read,
            related_dose_log_id=r.related_dose_log_id,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.patch("/notifications/{notif_id}/read")
def mark_notification_read(
    notif_id: int,
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> dict[str, bool]:
    notif = db.query(Notification).filter(Notification.id == notif_id).first()
    if not notif:
        raise HTTPException(status_code=404, detail="Notifikasi tidak ditemukan.")
    assert_self_access(auth_user, notif.user_id)
    notif.is_read = True
    db.commit()
    return {"ok": True}


@router.patch("/notifications/read-all")
def mark_all_notifications_read(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> dict[str, bool]:
    assert_self_access(auth_user, user_id)
    db.query(Notification).filter(
        Notification.user_id == user_id, Notification.is_read.is_(False)
    ).update({"is_read": True})
    db.commit()
    return {"ok": True}


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    user_id: int = Query(...),
    db: Session = Depends(get_db),
    auth_user: User | None = Depends(get_auth_context),
) -> list[AuditLogOut]:
    assert_self_access(auth_user, user_id)
    rows = (
        db.query(AuditLog)
        .filter(AuditLog.actor_id == user_id)
        .order_by(AuditLog.created_at.desc())
        .limit(30)
        .all()
    )
    return [
        AuditLogOut(
            id=r.id,
            actor_id=r.actor_id,
            actor_role=r.actor_role,
            action=r.action,
            target_type=r.target_type,
            target_id=r.target_id,
            details=r.details,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: int) -> None:
    token = websocket.query_params.get("token")
    if token:
        db = db_module.SessionLocal()
        try:
            u = get_user_from_token(token, db, expected_type="access")
            if u.id != user_id:
                await websocket.close(code=4403)
                return
        except HTTPException:
            await websocket.close(code=4401)
            return
        finally:
            db.close()
    elif ENFORCE_JWT:
        await websocket.close(code=4401)
        return

    await realtime_manager.connect(user_id, websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            is_ping = raw.strip().lower() == "ping"
            if not is_ping:
                try:
                    parsed = json.loads(raw)
                    is_ping = isinstance(parsed, dict) and parsed.get("type") == "ping"
                except Exception:
                    pass
            if is_ping:
                await websocket.send_text(
                    json.dumps(
                        {
                            "event": "pong",
                            "payload": {"server_time": datetime.now(timezone.utc).isoformat()},
                        }
                    )
                )
    except WebSocketDisconnect:
        realtime_manager.disconnect(user_id, websocket)
    except Exception:
        realtime_manager.disconnect(user_id, websocket)
