from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import WEIGHTS_DIR

# COCO class IDs for yolo11n.pt
CLASS_PERSON = 0
CLASS_BOTTLE = 39
CLASS_WINE_GLASS = 40
CLASS_CUP = 41
DRINKING_CLASSES = {CLASS_BOTTLE: "bottle", CLASS_WINE_GLASS: "wine_glass", CLASS_CUP: "cup"}

# Pose keypoint indices in COCO 17-keypoint schema
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10

_det_model: Any = None
_pose_model: Any = None
_pill_model: Any = None
_pill_is_unified: bool = False
_infer_pool = ThreadPoolExecutor(max_workers=3)
_video_encode_pool = ThreadPoolExecutor(max_workers=2)


@dataclass
class VerificationResult:
    status: str  # VERIFIED | UNCERTAIN | NOT_DETECTED
    presence_score: float
    gesture_score: float
    object_score: float
    overall_confidence: float
    detected_objects: list[str]
    annotated_frame_filename: str | None
    processing_ms: int


@dataclass
class _FrameAnalysis:
    frame: np.ndarray
    presence: bool
    hand_to_mouth: bool
    gesture_score: float
    object_score: float
    detected_names: set[str]
    boxes: list[tuple[int, int, int, int, str, str]]  # x1, y1, x2, y2, label, kind
    kps: np.ndarray | None
    kps_conf: np.ndarray | None
    min_wrist_norm_dist: float = 99.0
    vessel_near_mouth: bool = False
    mouth_center: tuple[float, float] | None = None
    shoulder_width: float = 0.0
    hand_tip: tuple[float, float] | None = None
    vessel_score: float = 0.0
    medicine_score: float = 0.0
    medicine_detected: bool = False
    left_hand_to_mouth: bool = False
    right_hand_to_mouth: bool = False
    any_pill_visible: bool = False


@dataclass
class LiveFrameResult:
    session_id: str
    dose_log_id: int
    face_detected: bool
    vessel_detected: bool
    gesture_detected: bool
    matched: bool
    progress_percent: int
    status_message: str
    processing_ms: int
    boxes: list[dict[str, Any]]
    keypoints: list[dict[str, Any]]
    medicine_detected: bool = False
    left_hand_to_mouth: bool = False
    right_hand_to_mouth: bool = False
    both_hands_detected: bool = False
    hands_lowered: bool = False
    hand_empty_verified: bool = False
    hand_to_mouth_count: int = 0
    hand_to_mouth_duration_ms: int = 0
    vision_summary: str = ""
    annotated_frame_filename: str | None = None
    assembled_video_filename: str | None = None


@dataclass
class LiveSessionState:
    session_id: str
    dose_log_id: int
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    consecutive_gesture_frames: int = 0
    ready_frames: int = 0
    vessel_seen_frames: int = 0
    medicine_seen_frames: int = 0
    vessel_near_mouth_frames: int = 0
    close_gesture_frames: int = 0
    left_hand_mouth_frames: int = 0
    right_hand_mouth_frames: int = 0
    total_gesture_frames: int = 0
    drinking_phase_done: bool = False
    post_drink_clear_frames: int = 0
    hand_to_mouth_count: int = 0
    hand_to_mouth_duration_ms: int = 0
    was_gesture_active: bool = False
    last_mouth_center: tuple[float, float] | None = None
    last_shoulder_width: float = 0.0
    last_face_at: float = 0.0
    frames: list[np.ndarray] = field(default_factory=list)
    best_frame: np.ndarray | None = None
    best_boxes: list[tuple[int, int, int, int, str, str]] = field(default_factory=list)
    best_kps: np.ndarray | None = None
    best_score: float = -1.0
    matched: bool = False
    annotated_frame_filename: str | None = None
    assembled_video_filename: str | None = None
    detected_objects: set[str] = field(default_factory=set)
    tracked_medicine_box: tuple[float, float, float, float] | None = None
    tracked_medicine_miss: int = 0
    tracked_vessel_box: tuple[float, float, float, float] | None = None
    tracked_vessel_miss: int = 0
    video_encode_future: Future[Any] | None = None


_live_sessions: dict[str, LiveSessionState] = {}
SESSION_TTL_SECONDS = 900.0
MAX_LIVE_BUFFER_FRAMES = 24


def _prune_expired_sessions() -> None:
    now = time.time()
    expired = [sid for sid, st in _live_sessions.items() if now - st.updated_at > SESSION_TTL_SECONDS]
    for sid in expired:
        _live_sessions.pop(sid, None)


def get_live_session(session_id: str) -> LiveSessionState | None:
    return _live_sessions.get(session_id)


def await_session_video(session_id: str, timeout: float = 15.0) -> str | None:
    """Wait for background H.264 assembly if still encoding before returning the clip filename."""
    sess = _live_sessions.get(session_id)
    if not sess:
        return None
    fut = sess.video_encode_future
    if fut is not None and not fut.done():
        try:
            res_name = fut.result(timeout=timeout)
            if isinstance(res_name, str) and res_name:
                sess.assembled_video_filename = res_name
        except Exception:
            pass
    return sess.assembled_video_filename


def assemble_session_video_now(session_id: str, videos_dir: Path) -> str | None:
    """Wait for background encode or synchronously encode session frames/best_frame as browser-safe MP4."""
    sess = _live_sessions.get(session_id)
    if not sess:
        return None
    fut = sess.video_encode_future
    if fut is not None:
        try:
            res_name = fut.result(timeout=15.0)
            if isinstance(res_name, str) and res_name and (videos_dir / res_name).exists():
                sess.assembled_video_filename = res_name
                return res_name
        except Exception:
            pass
    if sess.assembled_video_filename and (videos_dir / sess.assembled_video_filename).exists():
        return sess.assembled_video_filename

    src_frames = sess.frames if sess.frames else ([sess.best_frame] if sess.best_frame is not None else [])
    if not src_frames:
        return None
    stem = (
        Path(sess.assembled_video_filename).stem
        if sess.assembled_video_filename
        else f"live_{uuid.uuid4().hex[:12]}"
    )
    out_path = _encode_frames_browser_safe(src_frames, videos_dir, stem)
    if out_path and out_path.exists() and out_path.stat().st_size > 0:
        sess.assembled_video_filename = out_path.name
        return out_path.name
    return None


def clear_live_session(session_id: str) -> None:
    _live_sessions.pop(session_id, None)


def _pick_weight(stem: str) -> Path:
    onnx_p = WEIGHTS_DIR / f"{stem}.onnx"
    if onnx_p.exists():
        return onnx_p
    return WEIGHTS_DIR / f"{stem}.pt"


def _load_yolo_weight(path: Path, task: str | None = None) -> Any:
    if path.suffix.lower() == ".onnx":
        from app.services.onnx_yolo import OnnxYoloModel

        return OnnxYoloModel(path, task=task or "detect")
    from ultralytics import YOLO

    return YOLO(str(path))


def _is_onnx_model(model: Any) -> bool:
    ckpt = str(getattr(model, "model_name", "") or getattr(model, "ckpt_path", "") or "").lower()
    if ckpt.endswith(".onnx"):
        return True
    predictor_model = getattr(getattr(model, "model", None), "pt", None)
    return predictor_model is False


def _load_models() -> tuple[Any, Any, Any]:
    global _det_model, _pose_model, _pill_model, _pill_is_unified
    if _det_model is None:
        det_path = _pick_weight("yolo11n")
        _det_model = _load_yolo_weight(det_path, task="detect")

    if _pose_model is None:
        pose_path = _pick_weight("yolo11n-pose")
        _pose_model = _load_yolo_weight(pose_path, task="pose")

    if _pill_model is None:
        pill_path = _pick_weight("meditrack_pills")
        if pill_path.exists():
            _pill_model = _load_yolo_weight(pill_path, task="detect")
            _pill_is_unified = False
        else:
            unified_path = _pick_weight("meditrack_unified")
            if unified_path.exists():
                _pill_model = _load_yolo_weight(unified_path, task="detect")
                _pill_is_unified = True
    return _det_model, _pose_model, _pill_model


def get_yolo_status() -> tuple[bool, list[str]]:
    det_path = _pick_weight("yolo11n")
    pose_path = _pick_weight("yolo11n-pose")
    pill_path = _pick_weight("meditrack_pills")
    if not pill_path.exists():
        pill_path = _pick_weight("meditrack_unified")
    ready = _det_model is not None and _pose_model is not None
    models = []
    if det_path.exists() or _det_model is not None:
        models.append(det_path.name if det_path.exists() else "yolo11n.pt")
    if pose_path.exists() or _pose_model is not None:
        models.append(pose_path.name if pose_path.exists() else "yolo11n-pose.pt")
    if pill_path.exists() or _pill_model is not None:
        models.append(pill_path.name if pill_path.exists() else "meditrack_pills.pt")
    if not models:
        models = ["yolo11n.pt (lazy)", "yolo11n-pose.pt (lazy)"]
    return ready or (det_path.exists() and pose_path.exists()), models


def _extract_frames(temp_path: Path, is_image: bool) -> list[np.ndarray]:
    if is_image:
        img = cv2.imread(str(temp_path))
        return [img] if img is not None else []

    cap = cv2.VideoCapture(str(temp_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if fps <= 0 or fps > 120:
        fps = 24.0
    sample_interval = max(1, int(round(fps / 4.0)))  # ~4 FPS

    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < 32:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % sample_interval == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _enhance_if_dark(frame: np.ndarray) -> np.ndarray:
    """Apply mild CLAHE luminance boost when lighting is dim so YOLO11 recalls dark cups/hands."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) >= 95.0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _analyze_single_frame(
    frame: np.ndarray,
    det_model: Any,
    pose_model: Any,
    max_width: int = 640,
    fallback_mouth_center: tuple[float, float] | None = None,
    fallback_shoulder_width: float | None = None,
    pill_model: Any = None,
) -> _FrameAnalysis:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = float(max_width) / w
        frame = cv2.resize(frame, (max_width, int(h * scale)))

    infer_frame = _enhance_if_dark(frame)
    pose_kw: dict[str, Any] = {"verbose": False, "conf": 0.22}
    if _is_onnx_model(pose_model):
        pose_kw["imgsz"] = 480

    det_fut = None
    pill_fut = None
    pose_fut = _infer_pool.submit(lambda: pose_model(infer_frame, **pose_kw)[0]) if pose_model is not None else None
    if det_model is not None:
        det_kw: dict[str, Any] = {
            "verbose": False,
            "conf": 0.18,
            "classes": [CLASS_PERSON, CLASS_BOTTLE, CLASS_WINE_GLASS, CLASS_CUP],
        }
        if _is_onnx_model(det_model):
            det_kw["imgsz"] = 480
        det_fut = _infer_pool.submit(lambda: det_model(infer_frame, **det_kw)[0])
    if pill_model is not None:
        pill_conf = 0.28 if _pill_is_unified else 0.38
        pill_fut = _infer_pool.submit(lambda: pill_model(infer_frame, verbose=False, conf=pill_conf, imgsz=384)[0])

    pose_res = pose_fut.result() if pose_fut is not None else None
    det_res = det_fut.result() if det_fut is not None else None
    pill_res = pill_fut.result() if pill_fut is not None else None

    frame_presence = False
    frame_hand_to_mouth = False
    left_hand_to_mouth = False
    right_hand_to_mouth = False
    frame_gesture_score = 0.0
    frame_vessel_score = 0.0
    frame_medicine_score = 0.0
    frame_medicine_detected = False
    frame_object_score = 0.0
    min_norm_dist = 99.0
    vessel_near_mouth = False
    mouth_center: tuple[float, float] | None = None
    nose_pt: tuple[float, float] | None = None
    eye_pts: list[tuple[float, float]] = []
    raised_hand_pts: list[tuple[float, float]] = []
    best_hand_tip: tuple[float, float] | None = None
    shoulder_width = (
        float(fallback_shoulder_width)
        if fallback_shoulder_width and fallback_shoulder_width > 12.0
        else float(frame.shape[1]) * 0.25
    )
    frame_kps_best: np.ndarray | None = None
    frame_confs_best: np.ndarray | None = None
    detected_names: set[str] = set()

    if pose_res is not None and pose_res.keypoints is not None and len(pose_res.keypoints.xy) > 0:
        kps_xy = pose_res.keypoints.xy.cpu().numpy()
        kps_conf = (
            pose_res.keypoints.conf.cpu().numpy()
            if pose_res.keypoints.conf is not None
            else np.ones(kps_xy.shape[:2], dtype=float)
        )
        pose_boxes = (
            pose_res.boxes.xyxy.cpu().numpy()
            if getattr(pose_res, "boxes", None) is not None and len(pose_res.boxes) == len(kps_xy)
            else None
        )
        best_p_idx = 0
        best_p_score = -1.0
        for p_idx in range(len(kps_xy)):
            if pose_boxes is not None:
                px1, py1, px2, py2 = pose_boxes[p_idx]
                p_area = max(1.0, float((px2 - px1) * (py2 - py1)))
            else:
                valid = kps_xy[p_idx][kps_conf[p_idx] > 0.2]
                if len(valid) >= 2:
                    p_area = max(
                        1.0,
                        float((valid[:, 0].max() - valid[:, 0].min()) * (valid[:, 1].max() - valid[:, 1].min())),
                    )
                else:
                    p_area = 1.0
            upper_conf = float(np.mean(kps_conf[p_idx, :7]))
            p_score = p_area * (0.25 + upper_conf)
            if p_score > best_p_score:
                best_p_score = p_score
                best_p_idx = p_idx
        kps = kps_xy[best_p_idx]
        confs = kps_conf[best_p_idx]
        frame_kps_best = kps
        frame_confs_best = confs

        nose_ok = confs[KP_NOSE] > 0.32
        eyes_ok = confs[KP_LEFT_EYE] > 0.25 or confs[KP_RIGHT_EYE] > 0.25
        shoulders_ok = confs[KP_LEFT_SHOULDER] > 0.25 and confs[KP_RIGHT_SHOULDER] > 0.25

        if confs[KP_NOSE] > 0.30:
            nose_pt = (float(kps[KP_NOSE][0]), float(kps[KP_NOSE][1]))
        for e_idx in (KP_LEFT_EYE, KP_RIGHT_EYE):
            if confs[e_idx] > 0.25:
                eye_pts.append((float(kps[e_idx][0]), float(kps[e_idx][1])))

        if nose_ok or eyes_ok or shoulders_ok:
            frame_presence = True

        if shoulders_ok:
            sw = _dist(tuple(kps[KP_LEFT_SHOULDER]), tuple(kps[KP_RIGHT_SHOULDER]))
            if sw > 12.0:
                shoulder_width = sw
        elif confs[KP_LEFT_EYE] > 0.25 and confs[KP_RIGHT_EYE] > 0.25:
            # Close-range inter-ocular scale fallback when shoulders sit outside camera view
            eye_dist = _dist(tuple(kps[KP_LEFT_EYE]), tuple(kps[KP_RIGHT_EYE]))
            if eye_dist > 8.0:
                shoulder_width = eye_dist * 2.8

        shoulder_mid_y: float | None = None
        if shoulders_ok:
            shoulder_mid_y = (float(kps[KP_LEFT_SHOULDER][1]) + float(kps[KP_RIGHT_SHOULDER][1])) / 2.0

        if nose_ok:
            mouth_center = (float(kps[KP_NOSE][0]), float(kps[KP_NOSE][1]) + 0.14 * shoulder_width)
        elif shoulders_ok:
            mx = (kps[KP_LEFT_SHOULDER][0] + kps[KP_RIGHT_SHOULDER][0]) / 2.0
            my = (kps[KP_LEFT_SHOULDER][1] + kps[KP_RIGHT_SHOULDER][1]) / 2.0 - 0.32 * shoulder_width
            mouth_center = (float(mx), float(my))
        elif fallback_mouth_center is not None:
            mouth_center = fallback_mouth_center

        if mouth_center is not None:
            fh_cur, fw_cur = frame.shape[:2]
            for elbow_idx, wrist_idx in ((KP_LEFT_ELBOW, KP_LEFT_WRIST), (KP_RIGHT_ELBOW, KP_RIGHT_WRIST)):
                wrist_conf = float(confs[wrist_idx])
                elbow_conf = float(confs[elbow_idx])
                wx, wy = float(kps[wrist_idx][0]), float(kps[wrist_idx][1])
                ey = float(kps[elbow_idx][1])
                wrist_ok = (wrist_conf >= 0.50) or (
                    wrist_conf >= 0.44 and elbow_conf >= 0.35 and wy <= ey + 0.15 * shoulder_width
                )
                if wrist_ok:
                    if not (4 < wx < fw_cur - 4 and 4 < wy < fh_cur - 4):
                        continue
                    if elbow_conf >= 0.28:
                        ex = float(kps[elbow_idx][0])
                        hand_pt = (wx + 0.28 * (wx - ex), wy + 0.28 * (wy - ey))
                    else:
                        hand_pt = (wx, wy)
                    if shoulder_mid_y is not None and min(wy, hand_pt[1]) > shoulder_mid_y + 0.12 * shoulder_width:
                        continue
                    raised_hand_pts.extend([(wx, wy), hand_pt])
                    norm_d = min(
                        _dist((wx, wy), mouth_center),
                        _dist(hand_pt, mouth_center),
                    ) / max(shoulder_width, 20.0)
                    if norm_d < min_norm_dist:
                        min_norm_dist = norm_d
                        best_hand_tip = hand_pt
                    if norm_d <= 0.62:
                        if wrist_idx == KP_LEFT_WRIST:
                            left_hand_to_mouth = True
                        else:
                            right_hand_to_mouth = True
            if left_hand_to_mouth or right_hand_to_mouth:
                frame_hand_to_mouth = True
                frame_gesture_score = max(0.55, min(1.0, 1.0 - (min_norm_dist / 0.85)))
            elif min_norm_dist <= 1.05:
                frame_hand_to_mouth = False
                frame_gesture_score = max(0.10, 0.50 * (1.05 - min_norm_dist) / 0.43)
    elif fallback_mouth_center is not None:
        mouth_center = fallback_mouth_center

    frame_boxes: list[tuple[int, int, int, int, str, str]] = []
    if pose_res is not None and getattr(pose_res, "boxes", None) is not None and len(pose_res.boxes) > 0 and det_res is None:
        for box in pose_res.boxes:
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detected_names.add("person")
            frame_boxes.append((x1, y1, x2, y2, f"Subjek {conf:.2f}", "subject"))
            if not frame_presence:
                frame_presence = True

    if det_res is not None and det_res.boxes is not None and len(det_res.boxes) > 0:
        for box in det_res.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if cls_id == CLASS_PERSON:
                if conf < 0.25:
                    continue
                detected_names.add("person")
                frame_boxes.append((x1, y1, x2, y2, f"Subjek {conf:.2f}", "subject"))
                if not frame_presence:
                    frame_presence = True
            elif cls_id in DRINKING_CLASSES:
                if conf < 0.18:
                    continue
                label = DRINKING_CLASSES[cls_id]
                detected_names.add(label)
                frame_boxes.append((x1, y1, x2, y2, f"Botol/Gelas {conf:.2f}", "vessel"))
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                proximity_bonus = 0.25
                if mouth_center is not None:
                    norm_obj = _dist((cx, cy), mouth_center) / max(shoulder_width, 20.0)
                    if norm_obj <= 1.45:
                        vessel_near_mouth = True
                        proximity_bonus = 0.4
                frame_vessel_score = max(frame_vessel_score, min(1.0, conf * 0.6 + proximity_bonus))
                frame_object_score = max(frame_vessel_score, frame_medicine_score)

    any_pill_visible = False
    if pill_res is not None:
        fh_p, fw_p = frame.shape[:2]
        frame_area = max(float(fw_p * fh_p), 1.0)
        if pill_res.boxes is not None and len(pill_res.boxes) > 0:
            for box in pill_res.boxes:
                cls_p = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                if _pill_is_unified and cls_p == 1:
                    if conf < 0.30:
                        continue
                    detected_names.add("bottle")
                    frame_boxes.append((x1, y1, x2, y2, f"Botol/Gelas {conf:.2f}", "vessel"))
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    proximity_bonus = 0.25
                    if mouth_center is not None:
                        norm_obj = _dist((cx, cy), mouth_center) / max(shoulder_width, 20.0)
                        if norm_obj <= 1.45:
                            vessel_near_mouth = True
                            proximity_bonus = 0.4
                    frame_vessel_score = max(frame_vessel_score, min(1.0, conf * 0.6 + proximity_bonus))
                    frame_object_score = max(frame_vessel_score, frame_medicine_score)
                    continue

                if conf < 0.38:
                    continue
                bw_box = max(0, x2 - x1)
                bh_box = max(0, y2 - y1)
                if min(bw_box, bh_box) < 8:
                    continue
                box_area = bw_box * bh_box
                if box_area > 0.35 * frame_area:
                    continue
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                scale_denom = max(shoulder_width, 20.0)
                hand_near_box = any(_dist((cx, cy), hp) / scale_denom <= 0.45 for hp in raised_hand_pts)
                if not hand_near_box:
                    on_nose = nose_pt is not None and (_dist((cx, cy), nose_pt) / scale_denom) <= 0.26
                    on_eye = any((_dist((cx, cy), ep) / scale_denom) <= 0.18 for ep in eye_pts)
                    if on_nose or on_eye:
                        continue
                any_pill_visible = True
                if conf < 0.45:
                    continue
                detected_names.add("pill")
                frame_medicine_detected = True
                frame_boxes.append((x1, y1, x2, y2, f"Obat/Pil {conf:.2f}", "medicine"))
                proximity_bonus = 0.25
                if mouth_center is not None:
                    norm_obj = _dist((cx, cy), mouth_center) / max(shoulder_width, 20.0)
                    if norm_obj <= 1.45:
                        vessel_near_mouth = True
                        proximity_bonus = 0.4
                frame_medicine_score = max(frame_medicine_score, min(1.0, conf * 0.65 + proximity_bonus))
                frame_object_score = max(frame_vessel_score, frame_medicine_score)

    return _FrameAnalysis(
        frame=frame,
        presence=frame_presence,
        hand_to_mouth=frame_hand_to_mouth,
        gesture_score=frame_gesture_score,
        object_score=frame_object_score,
        detected_names=detected_names,
        boxes=frame_boxes,
        kps=frame_kps_best,
        kps_conf=frame_confs_best,
        min_wrist_norm_dist=min_norm_dist,
        vessel_near_mouth=vessel_near_mouth,
        mouth_center=mouth_center,
        shoulder_width=shoulder_width,
        hand_tip=best_hand_tip,
        vessel_score=frame_vessel_score,
        medicine_score=frame_medicine_score,
        medicine_detected=frame_medicine_detected,
        left_hand_to_mouth=left_hand_to_mouth,
        right_hand_to_mouth=right_hand_to_mouth,
        any_pill_visible=any_pill_visible,
    )


def _draw_frame_annotations(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int, str, str]],
    kps: np.ndarray | None,
    status_text: str,
    badge_color: tuple[int, int, int],
) -> np.ndarray:
    annotated = frame.copy()
    for x1, y1, x2, y2, lbl, kind in boxes:
        if kind == "medicine":
            color = (247, 85, 168)
        elif kind == "vessel":
            color = (235, 99, 37)
        else:
            color = (129, 185, 16)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            lbl,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    if kps is not None:
        skeleton_pairs = [
            (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
            (KP_LEFT_SHOULDER, KP_LEFT_WRIST),
            (KP_RIGHT_SHOULDER, KP_RIGHT_WRIST),
        ]
        for p_idx in (KP_NOSE, KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_WRIST, KP_RIGHT_WRIST):
            px, py = int(kps[p_idx][0]), int(kps[p_idx][1])
            if px > 0 and py > 0:
                cv2.circle(annotated, (px, py), 4, (245, 158, 11), -1)
        for a, b in skeleton_pairs:
            ax, ay = int(kps[a][0]), int(kps[a][1])
            bx, by = int(kps[b][0]), int(kps[b][1])
            if ax > 0 and ay > 0 and bx > 0 and by > 0:
                cv2.line(annotated, (ax, ay), (bx, by), (96, 165, 250), 2)

    cv2.rectangle(annotated, (10, 10), (265, 42), badge_color, -1)
    cv2.putText(
        annotated,
        status_text,
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    return annotated


def _encode_with_ffmpeg(frames: list[np.ndarray], out_path: Path, w: int, h: int, fps: float) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not frames:
        return False
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}",
        "-r", f"{fps:.2f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = cv2.resize(fr, (w, h))
            if fr.dtype != np.uint8:
                fr = np.clip(fr, 0, 255).astype(np.uint8)
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)
        return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
    except Exception:
        out_path.unlink(missing_ok=True)
        return False


def _encode_frames_browser_safe(
    frames: list[np.ndarray],
    out_dir: Path,
    stem: str,
    fps: float = 4.0,
) -> Path | None:
    """Encode BGR frames to a browser-playable H.264 MP4 (ffmpeg first, OpenCV fourcc fallback)."""
    if not frames:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    if max(w, h) > 720:
        scale = 720.0 / float(max(w, h))
        w = int(round(w * scale))
        h = int(round(h * scale))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))

    # 1. Prefer ffmpeg libx264 (guaranteed browser & Android ExoPlayer playback on Linux/Docker & Windows)
    ff_out = out_dir / f"{stem}.mp4"
    if _encode_with_ffmpeg(frames, ff_out, w, h, fps):
        return ff_out
    ff_out.unlink(missing_ok=True)

    # 2. Fallback to OpenCV VideoWriter with explicit fourcc
    candidates: list[tuple[str, int, str]] = [
        (".mp4", cv2.CAP_MSMF, "H264"),
        (".mp4", cv2.CAP_ANY, "avc1"),
        (".webm", cv2.CAP_ANY, "VP80"),
        (".mp4", cv2.CAP_ANY, "mp4v"),
    ]
    for ext, api_pref, codec in candidates:
        out_path = out_dir / f"{stem}{ext}"
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = (
            cv2.VideoWriter(str(out_path), api_pref, fourcc, fps, (w, h))
            if api_pref != cv2.CAP_ANY
            else cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        )
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for fr in frames:
                if fr.shape[1] != w or fr.shape[0] != h:
                    fr = cv2.resize(fr, (w, h))
                writer.write(fr)
        finally:
            writer.release()

        if not out_path.exists() or out_path.stat().st_size == 0:
            if out_path.exists():
                out_path.unlink()
            continue

        cap = cv2.VideoCapture(str(out_path))
        ok, _ = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok:
            return out_path
        out_path.unlink(missing_ok=True)
    return None


def _assemble_video_clip_named(frames: list[np.ndarray], videos_dir: Path, stem: str) -> str | None:
    out_path = _encode_frames_browser_safe(frames, videos_dir, stem)
    return out_path.name if out_path else None


def _assemble_video_clip(frames: list[np.ndarray], videos_dir: Path) -> str | None:
    return _assemble_video_clip_named(frames, videos_dir, f"live_{uuid.uuid4().hex[:12]}")


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def _ema_box(
    prev_box: tuple[float, float, float, float] | None,
    cur_box: tuple[float, float, float, float],
    alpha: float = 0.65,
) -> tuple[float, float, float, float]:
    if prev_box is None or _iou(prev_box, cur_box) < 0.15:
        return cur_box
    return (
        alpha * cur_box[0] + (1.0 - alpha) * prev_box[0],
        alpha * cur_box[1] + (1.0 - alpha) * prev_box[1],
        alpha * cur_box[2] + (1.0 - alpha) * prev_box[2],
        alpha * cur_box[3] + (1.0 - alpha) * prev_box[3],
    )


def _apply_temporal_tracking(fa: _FrameAnalysis, session: LiveSessionState) -> None:
    """Apply ByteTrack-style EMA box smoothing and 2-frame coasting during Stages 1-2 (never Stage 3 pill clear)."""
    if fa.mouth_center is not None and session.last_mouth_center is not None:
        mx = 0.65 * fa.mouth_center[0] + 0.35 * session.last_mouth_center[0]
        my = 0.65 * fa.mouth_center[1] + 0.35 * session.last_mouth_center[1]
        fa.mouth_center = (mx, my)

    smoothed_boxes: list[tuple[int, int, int, int, str, str]] = []
    saw_med = False
    saw_vessel = False
    for x1, y1, x2, y2, lbl, kind in fa.boxes:
        if kind == "medicine" and not saw_med:
            saw_med = True
            sb = _ema_box(session.tracked_medicine_box, (float(x1), float(y1), float(x2), float(y2)))
            session.tracked_medicine_box = sb
            session.tracked_medicine_miss = 0
            smoothed_boxes.append((int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3]), lbl, kind))
        elif kind == "vessel" and not saw_vessel:
            saw_vessel = True
            sb = _ema_box(session.tracked_vessel_box, (float(x1), float(y1), float(x2), float(y2)))
            session.tracked_vessel_box = sb
            session.tracked_vessel_miss = 0
            smoothed_boxes.append((int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3]), lbl, kind))
        else:
            smoothed_boxes.append((x1, y1, x2, y2, lbl, kind))

    # Coast vessel & medicine up to 2 frames against brief motion blur ONLY in Stages 1-2
    if not session.drinking_phase_done:
        if not saw_med and session.tracked_medicine_box is not None and session.tracked_medicine_miss < 2:
            session.tracked_medicine_miss += 1
            if not fa.medicine_detected:
                sb = session.tracked_medicine_box
                smoothed_boxes.append((int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3]), "Obat/Pil (track)", "medicine"))
        elif not saw_med:
            session.tracked_medicine_miss += 1
            if session.tracked_medicine_miss >= 3:
                session.tracked_medicine_box = None

        if not saw_vessel and session.tracked_vessel_box is not None and session.tracked_vessel_miss < 2:
            session.tracked_vessel_miss += 1
            sb = session.tracked_vessel_box
            smoothed_boxes.append((int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3]), "Botol/Gelas (track)", "vessel"))
            if fa.vessel_score < 0.28:
                fa.vessel_score = 0.32
        elif not saw_vessel:
            session.tracked_vessel_miss += 1
            if session.tracked_vessel_miss >= 3:
                session.tracked_vessel_box = None

    fa.boxes = smoothed_boxes


def transcode_fmp4_to_h264(video_path: Path) -> bool:
    """Re-encode legacy FMP4/mp4v MP4 files in place to H.264 so web browsers can play them."""
    if not video_path.exists() or video_path.suffix.lower() != ".mp4":
        return False
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        fcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fcc_str = "".join(chr((fcc_int >> (8 * i)) & 0xFF) for i in range(4)).lower()
        if fcc_str in {"h264", "avc1", "x264"}:
            return False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 4.0)
        if fps <= 0:
            fps = 4.0
        frames: list[np.ndarray] = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    finally:
        cap.release()

    if not frames:
        return False
    h, w = frames[0].shape[:2]
    if max(w, h) > 720:
        scale = 720.0 / float(max(w, h))
        w = int(round(w * scale))
        h = int(round(h * scale))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))

    tmp_path = video_path.with_name(f".h264_tmp_{uuid.uuid4().hex[:8]}.mp4")
    if _encode_with_ffmpeg(frames, tmp_path, w, h, fps):
        tmp_path.replace(video_path)
        return True
    tmp_path.unlink(missing_ok=True)

    for api_pref, codec in [(cv2.CAP_MSMF, "H264"), (cv2.CAP_ANY, "avc1")]:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = (
            cv2.VideoWriter(str(tmp_path), api_pref, fourcc, fps, (w, h))
            if api_pref != cv2.CAP_ANY
            else cv2.VideoWriter(str(tmp_path), fourcc, fps, (w, h))
        )
        if not writer.isOpened():
            writer.release()
            continue
        try:
            for fr in frames:
                if fr.shape[1] != w or fr.shape[0] != h:
                    fr = cv2.resize(fr, (w, h))
                writer.write(fr)
        finally:
            writer.release()

        c2 = cv2.VideoCapture(str(tmp_path))
        ok = False
        fcc2_s = ""
        n2 = 0
        if c2.isOpened():
            fcc2 = int(c2.get(cv2.CAP_PROP_FOURCC))
            fcc2_s = "".join(chr((fcc2 >> (8 * i)) & 0xFF) for i in range(4)).lower()
            n2 = int(c2.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, _ = c2.read()
        c2.release()
        if ok and fcc2_s in {"h264", "avc1", "x264"} and n2 >= len(frames):
            tmp_path.replace(video_path)
            return True
        tmp_path.unlink(missing_ok=True)
    return False


def analyze_live_frame(
    file_bytes: bytes,
    session_id: str,
    dose_log_id: int,
    frames_dir: Path,
    videos_dir: Path,
) -> LiveFrameResult:
    """Analyze a single live camera snapshot with YOLO11n + YOLO11n-Pose and track session match."""
    t0 = time.perf_counter()
    _prune_expired_sessions()

    np_buf = np.frombuffer(file_bytes, dtype=np.uint8)
    raw_frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if raw_frame is None:
        return LiveFrameResult(
            session_id=session_id,
            dose_log_id=dose_log_id,
            face_detected=False,
            vessel_detected=False,
            gesture_detected=False,
            matched=False,
            progress_percent=0,
            status_message="Kamera belum terbaca. Pastikan izin kamera aktif.",
            processing_ms=int((time.perf_counter() - t0) * 1000),
            boxes=[],
            keypoints=[],
        )

    det_model, pose_model, pill_model = _load_models()
    now_ts = time.time()
    session = _live_sessions.get(session_id)
    if session is None or session.dose_log_id != dose_log_id:
        session = LiveSessionState(session_id=session_id, dose_log_id=dose_log_id)
        _live_sessions[session_id] = session

    recent_face = (now_ts - session.last_face_at) <= 2.5
    fa = _analyze_single_frame(
        raw_frame,
        det_model,
        pose_model,
        max_width=640,
        fallback_mouth_center=session.last_mouth_center if recent_face else None,
        fallback_shoulder_width=session.last_shoulder_width if recent_face else None,
        pill_model=pill_model,
    )
    fh, fw = fa.frame.shape[:2]

    session.updated_at = now_ts
    _apply_temporal_tracking(fa, session)
    session.detected_objects.update(fa.detected_names)
    if fa.presence and fa.mouth_center is not None:
        session.last_mouth_center = fa.mouth_center
        session.last_shoulder_width = fa.shoulder_width
        session.last_face_at = now_ts

    face_detected = fa.presence or (recent_face and (fa.hand_to_mouth or fa.vessel_near_mouth))
    vessel_detected = fa.vessel_score >= 0.28
    medicine_detected = fa.medicine_detected
    gesture_detected = fa.hand_to_mouth

    if vessel_detected:
        session.vessel_seen_frames += 1
    if medicine_detected:
        session.medicine_seen_frames += 1
    if fa.vessel_near_mouth:
        session.vessel_near_mouth_frames += 1
    else:
        session.vessel_near_mouth_frames = max(0, session.vessel_near_mouth_frames - 1)

    if face_detected and not gesture_detected and not fa.vessel_near_mouth:
        session.ready_frames += 1

    if fa.left_hand_to_mouth:
        session.left_hand_mouth_frames += 1
    if fa.right_hand_to_mouth:
        session.right_hand_mouth_frames += 1

    if gesture_detected:
        session.consecutive_gesture_frames += 1
        session.total_gesture_frames += 1
        session.hand_to_mouth_duration_ms += 300
        if not session.was_gesture_active:
            session.hand_to_mouth_count += 1
        session.was_gesture_active = True
        if fa.min_wrist_norm_dist <= 0.55:
            session.close_gesture_frames += 1
        else:
            session.close_gesture_frames = max(0, session.close_gesture_frames - 1)
    else:
        session.consecutive_gesture_frames = max(0, session.consecutive_gesture_frames - 1)
        session.close_gesture_frames = max(0, session.close_gesture_frames - 1)
        session.was_gesture_active = False

    vessel_ok = session.vessel_seen_frames >= 2
    medicine_ok = session.medicine_seen_frames >= 1
    left_hand_ok = session.left_hand_mouth_frames >= 2
    right_hand_ok = session.right_hand_mouth_frames >= 2
    both_hands_ok = left_hand_ok and right_hand_ok
    elapsed_sec = now_ts - session.started_at

    if (
        face_detected
        and elapsed_sec >= 2.5
        and session.ready_frames >= 2
        and vessel_ok
        and medicine_ok
        and both_hands_ok
        and session.total_gesture_frames >= 6
    ):
        session.drinking_phase_done = True

    hands_lowered_now = (
        (not fa.left_hand_to_mouth)
        and (not fa.right_hand_to_mouth)
        and (fa.min_wrist_norm_dist > 0.72)
        and (not fa.vessel_near_mouth)
    )
    hand_empty_now = not fa.any_pill_visible

    if session.drinking_phase_done and not session.matched:
        if face_detected and hands_lowered_now and hand_empty_now:
            session.post_drink_clear_frames += 1
        else:
            session.post_drink_clear_frames = 0
        if session.post_drink_clear_frames >= 3:
            session.matched = True

    combined_score = (
        (0.35 if face_detected else 0.0)
        + 0.40 * fa.gesture_score
        + 0.25 * fa.object_score
    )
    if combined_score > session.best_score:
        session.best_score = combined_score
        session.best_frame = fa.frame.copy()
        session.best_boxes = fa.boxes
        session.best_kps = fa.kps

    badge_color = (21, 128, 61) if session.matched else (37, 99, 235)
    badge_txt = "GERAKAN SESUAI" if session.matched else "DETEKSI LANGSUNG"
    annotated_for_video = _draw_frame_annotations(fa.frame, fa.boxes, fa.kps, badge_txt, badge_color)
    session.frames.append(annotated_for_video)
    if len(session.frames) > MAX_LIVE_BUFFER_FRAMES:
        session.frames = session.frames[-MAX_LIVE_BUFFER_FRAMES:]

    if session.matched and not session.annotated_frame_filename:
        frames_dir.mkdir(parents=True, exist_ok=True)
        proof_src = session.best_frame if session.best_frame is not None else fa.frame
        proof_img = _draw_frame_annotations(
            proof_src,
            session.best_boxes or fa.boxes,
            session.best_kps if session.best_kps is not None else fa.kps,
            "STATUS: VERIFIED",
            (21, 128, 61),
        )
        frame_filename = f"live_{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(str(frames_dir / frame_filename), proof_img)
        session.annotated_frame_filename = frame_filename
        vid_stem = f"live_{uuid.uuid4().hex[:12]}"
        expected_vid_name = f"{vid_stem}.mp4"
        session.assembled_video_filename = expected_vid_name
        frames_copy = [fr.copy() for fr in session.frames]
        session.video_encode_future = _video_encode_pool.submit(
            _assemble_video_clip_named, frames_copy, videos_dir, vid_stem
        )

    if session.matched:
        progress = 100
        status_msg = "Verifikasi sempurna! Obat diminum, kedua tangan turun, dan tangan obat kosong."
    elif session.drinking_phase_done:
        progress = min(95, 82 + 6 * session.post_drink_clear_frames)
        if fa.any_pill_visible:
            status_msg = "Obat masih terlihat! Pastikan obat sudah diminum & tunjukkan tangan kosong."
        elif not hands_lowered_now:
            status_msg = "Bagus! Sekarang turunkan kedua tangan dari mulut dan tunjukkan tangan kosong."
        else:
            status_msg = "Pertahankan kedua tangan turun & tangan obat kosong sebentar lagi..."
    else:
        progress_val = 0
        if face_detected:
            progress_val += 12
        if medicine_ok:
            progress_val += 16
        if vessel_ok:
            progress_val += 12
        if left_hand_ok:
            progress_val += 16
        if right_hand_ok:
            progress_val += 16
        if session.total_gesture_frames >= 6 and elapsed_sec >= 2.5:
            progress_val += 8
        progress = min(80, progress_val)

        if not face_detected:
            status_msg = "Posisikan wajah, obat, dan botol/gelas di area panduan."
        elif not medicine_ok:
            status_msg = "Wajah terlihat. Tunjukkan tablet atau kemasan obat ke kamera."
        elif not vessel_ok:
            status_msg = "Obat terlihat. Sekarang tunjukkan botol atau gelas minum ke kamera."
        elif not left_hand_ok and not right_hand_ok:
            status_msg = "Obat & botol siap. Gerakkan kedua tangan ke arah mulut untuk minum obat."
        elif not left_hand_ok:
            status_msg = "Tangan kanan terdeteksi. Sekarang gerakkan tangan kiri ke arah mulut."
        elif not right_hand_ok:
            status_msg = "Tangan kiri terdeteksi. Sekarang gerakkan tangan kanan ke arah mulut."
        else:
            status_msg = "Kedua tangan terdeteksi! Pertahankan gerakan minum sebentar lagi..."

    norm_boxes = [
        {
            "x1": round(x1 / max(fw, 1), 4),
            "y1": round(y1 / max(fh, 1), 4),
            "x2": round(x2 / max(fw, 1), 4),
            "y2": round(y2 / max(fh, 1), 4),
            "label": lbl,
            "kind": kind,
        }
        for (x1, y1, x2, y2, lbl, kind) in fa.boxes
    ]

    norm_kps: list[dict[str, Any]] = []
    if fa.kps is not None and fa.kps_conf is not None:
        kp_names = {
            KP_NOSE: "nose",
            KP_LEFT_SHOULDER: "left_shoulder",
            KP_RIGHT_SHOULDER: "right_shoulder",
            KP_LEFT_ELBOW: "left_elbow",
            KP_RIGHT_ELBOW: "right_elbow",
            KP_LEFT_WRIST: "left_wrist",
            KP_RIGHT_WRIST: "right_wrist",
        }
        for idx, name in kp_names.items():
            if idx in (KP_LEFT_WRIST, KP_RIGHT_WRIST):
                min_conf = 0.48
            elif idx in (KP_LEFT_ELBOW, KP_RIGHT_ELBOW):
                min_conf = 0.30
            else:
                min_conf = 0.25
            if fa.kps_conf[idx] >= min_conf:
                norm_kps.append(
                    {
                        "name": name,
                        "x": round(float(fa.kps[idx][0]) / max(fw, 1), 4),
                        "y": round(float(fa.kps[idx][1]) / max(fh, 1), 4),
                    }
                )
    if fa.mouth_center is not None:
        norm_kps.append(
            {
                "name": "mouth",
                "x": round(float(fa.mouth_center[0]) / max(fw, 1), 4),
                "y": round(float(fa.mouth_center[1]) / max(fh, 1), 4),
            }
        )
    if fa.hand_tip is not None:
        norm_kps.append(
            {
                "name": "hand_tip",
                "x": round(float(fa.hand_tip[0]) / max(fw, 1), 4),
                "y": round(float(fa.hand_tip[1]) / max(fh, 1), 4),
            }
        )

    summary_parts = [
        "Wajah pasien terdeteksi dalam bingkai kamera."
        if face_detected
        else "Wajah pasien belum terdeteksi konsisten pada kamera."
    ]
    if session.hand_to_mouth_count > 0:
        secs = session.hand_to_mouth_duration_ms / 1000.0
        summary_parts.append(
            f"Indikasi gerakan tangan mendekati mulut terdeteksi selama {secs:.1f} detik ({session.hand_to_mouth_count} kali)."
        )
    if vessel_ok or vessel_detected:
        summary_parts.append("Botol/gelas minum terlihat di kamera.")
    if medicine_ok or "pill" in session.detected_objects:
        summary_parts.append("Obat/tablet terdeteksi pada kamera.")
    if both_hands_ok:
        summary_parts.append("Gerakan kedua tangan (kiri dan kanan) ke mulut terekam lengkap.")
    if session.post_drink_clear_frames >= 3:
        summary_parts.append("Kedua tangan terkonfirmasi turun dari mulut dan tangan obat kosong.")
    summary_parts.append("Catatan klinis: Indikasi sistem hanya bersifat pendukung dan wajib ditinjau dokter.")
    vision_summary = " ".join(summary_parts)

    return LiveFrameResult(
        session_id=session_id,
        dose_log_id=dose_log_id,
        face_detected=face_detected,
        vessel_detected=vessel_detected or vessel_ok,
        medicine_detected=medicine_detected or medicine_ok,
        gesture_detected=gesture_detected,
        left_hand_to_mouth=left_hand_ok,
        right_hand_to_mouth=right_hand_ok,
        both_hands_detected=both_hands_ok,
        hands_lowered=session.matched or (session.drinking_phase_done and hands_lowered_now),
        hand_empty_verified=session.post_drink_clear_frames >= 3,
        matched=session.matched,
        progress_percent=progress,
        status_message=status_msg,
        processing_ms=int((time.perf_counter() - t0) * 1000),
        boxes=norm_boxes,
        keypoints=norm_kps,
        hand_to_mouth_count=session.hand_to_mouth_count,
        hand_to_mouth_duration_ms=session.hand_to_mouth_duration_ms,
        vision_summary=vision_summary,
        annotated_frame_filename=session.annotated_frame_filename,
        assembled_video_filename=session.assembled_video_filename,
    )


def verify_intake_media(
    file_bytes: bytes,
    filename: str,
    frames_dir: Path,
) -> VerificationResult:
    """Run YOLO11n + YOLO11n-Pose spatial-temporal intake check and delete raw file immediately."""
    t0 = time.perf_counter()
    ext = Path(filename or "clip.mp4").suffix.lower() or ".mp4"
    is_image = ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    frames_dir.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=ext)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        tmp_path.write_bytes(file_bytes)
        frames = _extract_frames(tmp_path, is_image=is_image)
    finally:
        # Strict privacy rule (PRD 3.2.6): delete raw media immediately after frame extraction
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

    if not frames:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return VerificationResult(
            status="NOT_DETECTED",
            presence_score=0.0,
            gesture_score=0.0,
            object_score=0.0,
            overall_confidence=0.0,
            detected_objects=[],
            annotated_frame_filename=None,
            processing_ms=elapsed_ms,
        )

    det_model, pose_model, pill_model = _load_models()

    presence_frames = 0
    hand_to_mouth_flags: list[bool] = []
    gesture_scores: list[float] = []
    object_scores: list[float] = []
    detected_object_names: set[str] = set()

    best_frame: np.ndarray = frames[0]
    best_frame_score = -1.0
    best_frame_boxes: list[tuple[int, int, int, int, str, str]] = []
    best_frame_kps: np.ndarray | None = None

    for frame in frames:
        fa = _analyze_single_frame(frame, det_model, pose_model, max_width=640, pill_model=pill_model)
        if fa.presence:
            presence_frames += 1
        detected_object_names.update(fa.detected_names)
        hand_to_mouth_flags.append(fa.hand_to_mouth)
        gesture_scores.append(fa.gesture_score)
        object_scores.append(fa.object_score)

        combined = (
            (0.35 if fa.presence else 0.0)
            + 0.40 * fa.gesture_score
            + 0.25 * fa.object_score
        )
        if combined > best_frame_score:
            best_frame_score = combined
            best_frame = fa.frame.copy()
            best_frame_boxes = fa.boxes
            best_frame_kps = fa.kps

    total_frames = len(frames)
    presence_score = round(min(1.0, presence_frames / max(1, total_frames * 0.5)), 3)
    gesture_score = round(max(gesture_scores) if gesture_scores else 0.0, 3)
    object_score = round(max(object_scores) if object_scores else 0.0, 3)

    max_consec = 0
    curr = 0
    for flag in hand_to_mouth_flags:
        if flag:
            curr += 1
            max_consec = max(max_consec, curr)
        else:
            curr = 0

    required_consec = 1 if is_image or total_frames == 1 else 2
    gesture_met = max_consec >= required_consec and gesture_score >= 0.45

    overall_confidence = round(
        0.30 * presence_score + 0.45 * gesture_score + 0.25 * object_score, 3
    )

    if presence_score >= 0.45 and gesture_met and (object_score >= 0.35 or overall_confidence >= 0.58):
        status = "VERIFIED"
    elif presence_score >= 0.35 and (gesture_score >= 0.25 or object_score >= 0.30):
        status = "UNCERTAIN"
    else:
        status = "NOT_DETECTED"

    badge_color = (
        (21, 128, 61)
        if status == "VERIFIED"
        else ((180, 83, 9) if status == "UNCERTAIN" else (185, 28, 28))
    )
    annotated = _draw_frame_annotations(
        best_frame, best_frame_boxes, best_frame_kps, f"STATUS: {status}", badge_color
    )

    frame_filename = f"evidence_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(str(frames_dir / frame_filename), annotated)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return VerificationResult(
        status=status,
        presence_score=presence_score,
        gesture_score=gesture_score,
        object_score=object_score,
        overall_confidence=overall_confidence,
        detected_objects=sorted(detected_object_names),
        annotated_frame_filename=frame_filename,
        processing_ms=elapsed_ms,
    )
