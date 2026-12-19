from __future__ import annotations

import json
from collections import defaultdict
from fastapi import WebSocket


class RealtimeManager:
    """Manage per-user WebSocket connections for instant clinical notifications."""

    def __init__(self) -> None:
        self._connections: dict[int, set[WebSocket]] = defaultdict(set)

    async def connect(self, user_id: int, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections[user_id].add(websocket)

    def disconnect(self, user_id: int, websocket: WebSocket) -> None:
        conns = self._connections.get(user_id)
        if conns:
            conns.discard(websocket)
            if not conns:
                self._connections.pop(user_id, None)

    async def push_to_user(self, user_id: int, event: str, payload: dict) -> None:
        conns = list(self._connections.get(user_id, ()))
        if not conns:
            return
        msg = json.dumps({"event": event, "payload": payload})
        for ws in conns:
            try:
                await ws.send_text(msg)
            except Exception:
                self.disconnect(user_id, ws)


realtime_manager = RealtimeManager()
