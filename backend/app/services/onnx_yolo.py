from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import onnxruntime as ort


class _NumpyScalar:
    """Minimal scalar wrapper providing .item() compatible with Ultralytics tensor scalars."""

    def __init__(self, val: float) -> None:
        self._val = float(val)

    def item(self) -> float:
        return self._val


class _NumpyArrayAdapter:
    """Minimal tensor-like wrapper supporting .cpu().numpy(), .tolist(), and indexing."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def cpu(self) -> "_NumpyArrayAdapter":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def tolist(self) -> list:
        return self._arr.tolist()

    def __len__(self) -> int:
        return len(self._arr)

    def __getitem__(self, item):
        res = self._arr[item]
        if isinstance(res, np.ndarray):
            return _NumpyArrayAdapter(res)
        return res


class _OnnxBox:
    def __init__(self, cls_id: int, conf: float, xyxy: Sequence[float]) -> None:
        self.cls = _NumpyScalar(float(cls_id))
        self.conf = _NumpyScalar(float(conf))
        arr = np.asarray([[float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])]], dtype=np.float32)
        self.xyxy = _NumpyArrayAdapter(arr)


class _OnnxBoxes:
    def __init__(self, items: list[_OnnxBox]) -> None:
        self._items = items
        if items:
            mat = np.concatenate([b.xyxy.numpy() for b in items], axis=0)
        else:
            mat = np.zeros((0, 4), dtype=np.float32)
        self.xyxy = _NumpyArrayAdapter(mat)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx: int) -> _OnnxBox:
        return self._items[idx]


class _OnnxKeypoints:
    def __init__(self, xy: np.ndarray, conf: np.ndarray) -> None:
        self.xy = _NumpyArrayAdapter(xy)
        self.conf = _NumpyArrayAdapter(conf)


class _OnnxResult:
    def __init__(self, boxes: _OnnxBoxes, keypoints: _OnnxKeypoints | None = None) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


def _letterbox(
    frame: np.ndarray,
    new_h: int,
    new_w: int,
) -> tuple[np.ndarray, float, float, float]:
    fh, fw = frame.shape[:2]
    r = min(new_w / max(fw, 1), new_h / max(fh, 1))
    unpad_w = max(1, int(round(fw * r)))
    unpad_h = max(1, int(round(fh * r)))
    if (fw, fh) != (unpad_w, unpad_h):
        resized = cv2.resize(frame, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame

    dw = (new_w - unpad_w) / 2.0
    dh = (new_h - unpad_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if padded.shape[0] != new_h or padded.shape[1] != new_w:
        padded = cv2.resize(padded, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return blob[None, ...], float(r), float(left), float(top)


class OnnxYoloModel:
    """Zero-PyTorch YOLOv11 detect/pose inference engine powered purely by ONNX Runtime + OpenCV."""

    def __init__(self, model_path: Path | str, task: str = "detect") -> None:
        p = Path(model_path)
        self.ckpt_path = str(p)
        self.model_name = p.name
        self.task = task

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.img_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 480
        self.img_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 480

    def __call__(
        self,
        frame: np.ndarray,
        verbose: bool = False,
        conf: float = 0.25,
        imgsz: int | None = None,
        classes: Iterable[int] | None = None,
        iou: float = 0.45,
    ) -> list[_OnnxResult]:
        del verbose, imgsz
        fh, fw = frame.shape[:2]
        blob, r, pad_x, pad_y = _letterbox(frame, self.img_h, self.img_w)
        raw_out = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(raw_out, axis=0).T  # shape (N, C)

        if self.task == "pose":
            return [self._decode_pose(preds, fw, fh, r, pad_x, pad_y, conf, iou)]
        return [self._decode_detect(preds, fw, fh, r, pad_x, pad_y, conf, iou, classes)]

    def _decode_detect(
        self,
        preds: np.ndarray,
        fw: int,
        fh: int,
        r: float,
        pad_x: float,
        pad_y: float,
        conf_thresh: float,
        iou_thresh: float,
        classes: Iterable[int] | None,
    ) -> _OnnxResult:
        if preds.ndim != 2 or preds.shape[0] == 0 or preds.shape[1] < 5:
            return _OnnxResult(_OnnxBoxes([]), None)

        cls_scores = preds[:, 4:]
        if cls_scores.shape[1] == 1:
            cls_ids = np.zeros(preds.shape[0], dtype=np.int32)
            confs = cls_scores[:, 0]
        else:
            cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
            confs = cls_scores[np.arange(preds.shape[0]), cls_ids]

        mask = confs >= float(conf_thresh)
        if classes is not None:
            cls_filter = np.array(list(classes), dtype=np.int32)
            if len(cls_filter) > 0:
                mask &= np.isin(cls_ids, cls_filter)

        if not np.any(mask):
            return _OnnxResult(_OnnxBoxes([]), None)

        sel = preds[mask]
        sel_cls = cls_ids[mask]
        sel_conf = confs[mask]

        cx = sel[:, 0]
        cy = sel[:, 1]
        bw = sel[:, 2]
        bh = sel[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / r
        y1 = (cy - bh * 0.5 - pad_y) / r
        x2 = (cx + bw * 0.5 - pad_x) / r
        y2 = (cy + bh * 0.5 - pad_y) / r

        x1 = np.clip(x1, 0.0, float(fw))
        y1 = np.clip(y1, 0.0, float(fh))
        x2 = np.clip(x2, 0.0, float(fw))
        y2 = np.clip(y2, 0.0, float(fh))

        xywh_list = [
            [float(x1[i]), float(y1[i]), float(max(0.0, x2[i] - x1[i])), float(max(0.0, y2[i] - y1[i]))]
            for i in range(len(sel))
        ]
        conf_list = [float(c) for c in sel_conf]
        indices = cv2.dnn.NMSBoxes(xywh_list, conf_list, float(conf_thresh), float(iou_thresh))

        items: list[_OnnxBox] = []
        if len(indices) > 0:
            flat_idx = np.asarray(indices).reshape(-1)
            for idx in flat_idx:
                i = int(idx)
                items.append(
                    _OnnxBox(
                        int(sel_cls[i]),
                        float(sel_conf[i]),
                        (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                    )
                )
        return _OnnxResult(_OnnxBoxes(items), None)

    def _decode_pose(
        self,
        preds: np.ndarray,
        fw: int,
        fh: int,
        r: float,
        pad_x: float,
        pad_y: float,
        conf_thresh: float,
        iou_thresh: float,
    ) -> _OnnxResult:
        if preds.ndim != 2 or preds.shape[0] == 0 or preds.shape[1] < 56:
            return _OnnxResult(_OnnxBoxes([]), None)

        confs = preds[:, 4]
        mask = confs >= float(conf_thresh)
        if not np.any(mask):
            return _OnnxResult(_OnnxBoxes([]), None)

        sel = preds[mask]
        sel_conf = confs[mask]

        cx = sel[:, 0]
        cy = sel[:, 1]
        bw = sel[:, 2]
        bh = sel[:, 3]
        x1 = np.clip((cx - bw * 0.5 - pad_x) / r, 0.0, float(fw))
        y1 = np.clip((cy - bh * 0.5 - pad_y) / r, 0.0, float(fh))
        x2 = np.clip((cx + bw * 0.5 - pad_x) / r, 0.0, float(fw))
        y2 = np.clip((cy + bh * 0.5 - pad_y) / r, 0.0, float(fh))

        xywh_list = [
            [float(x1[i]), float(y1[i]), float(max(0.0, x2[i] - x1[i])), float(max(0.0, y2[i] - y1[i]))]
            for i in range(len(sel))
        ]
        conf_list = [float(c) for c in sel_conf]
        indices = cv2.dnn.NMSBoxes(xywh_list, conf_list, float(conf_thresh), float(iou_thresh))
        if len(indices) == 0:
            return _OnnxResult(_OnnxBoxes([]), None)

        flat_idx = [int(i) for i in np.asarray(indices).reshape(-1)]
        items: list[_OnnxBox] = []
        kps_xy_list: list[np.ndarray] = []
        kps_conf_list: list[np.ndarray] = []

        for i in flat_idx:
            items.append(
                _OnnxBox(
                    0,
                    float(sel_conf[i]),
                    (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                )
            )
            raw_kps = sel[i, 5:56].reshape(17, 3)
            kx = np.clip((raw_kps[:, 0] - pad_x) / r, 0.0, float(fw))
            ky = np.clip((raw_kps[:, 1] - pad_y) / r, 0.0, float(fh))
            kc = raw_kps[:, 2]
            kps_xy_list.append(np.stack([kx, ky], axis=1).astype(np.float32))
            kps_conf_list.append(kc.astype(np.float32))

        kps_xy = np.stack(kps_xy_list, axis=0)
        kps_conf = np.stack(kps_conf_list, axis=0)
        return _OnnxResult(_OnnxBoxes(items), _OnnxKeypoints(kps_xy, kps_conf))
