"""ONNX Runtime wrapper for Ultralytics YOLO (v8/11) detection models."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: np.ndarray  # x1, y1, x2, y2 in original frame pixels
    score: float
    cls: int


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh))
    return out, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        ious = iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious < iou_thr]
    return keep


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box `a` (4,) against many boxes `b` (N, 4)."""
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def decode(output: np.ndarray, conf: float, iou_thr: float) -> list[Detection]:
    """Decode raw YOLO output of shape (1, 4 + nc, N) in input-pixel coordinates."""
    preds = output[0].T  # (N, 4 + nc)
    scores_all = preds[:, 4:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(cls)), cls]
    mask = scores >= conf
    preds, cls, scores = preds[mask], cls[mask], scores[mask]
    if not len(preds):
        return []
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    dets = []
    for c in np.unique(cls):  # class-wise NMS
        idx = np.where(cls == c)[0]
        for k in nms(boxes[idx], scores[idx], iou_thr):
            j = idx[k]
            dets.append(Detection(boxes[j], float(scores[j]), int(c)))
    return dets


def tile_windows(h: int, w: int, size: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Overlapping size x size windows (x1, y1, x2, y2) covering an h x w frame.

    Same idea as SAHI (github.com/obss/sahi): small, distant sharks keep their
    pixels instead of being shrunk to fit one model input.
    """

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        step = max(1, int(size * (1 - overlap)))
        out = list(range(0, length - size, step))
        return out + [length - size]  # last window flush with the edge

    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]


def merge(dets: list[Detection], iou_thr: float) -> list[Detection]:
    """Class-wise NMS over detections pooled from several tiles."""
    out = []
    for c in {d.cls for d in dets}:
        group = [d for d in dets if d.cls == c]
        boxes = np.stack([d.box for d in group])
        scores = np.array([d.score for d in group])
        out += [group[k] for k in nms(boxes, scores, iou_thr)]
    return out


class Detector:
    """YOLO ONNX detector.

    tile=True also runs the model on overlapping crops at native resolution
    and merges them with the full-frame pass. Recall on small objects goes up;
    compute goes up with the number of tiles (1280x720 at 640: 6 tiles + 1).
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.35,
        iou_thr: float = 0.5,
        tile: bool = False,
        tile_overlap: float = 0.2,
    ):
        import onnxruntime as ort

        providers = [
            p
            for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        self.session = ort.InferenceSession(model_path, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.conf, self.iou_thr = conf, iou_thr
        self.tile, self.tile_overlap = tile, tile_overlap
        self.last_passes = 1  # model runs for the last frame (for benchmarks)

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        dets = self._predict(frame_bgr)
        h, w = frame_bgr.shape[:2]
        if not self.tile or max(h, w) <= self.size:
            self.last_passes = 1
            return dets
        windows = tile_windows(h, w, self.size, self.tile_overlap)
        for x1, y1, x2, y2 in windows:
            for d in self._predict(frame_bgr[y1:y2, x1:x2]):
                d.box = d.box + np.array([x1, y1, x1, y1])
                dets.append(d)
        self.last_passes = 1 + len(windows)
        return merge(dets, self.iou_thr)

    def _predict(self, frame_bgr: np.ndarray) -> list[Detection]:
        img, r, (dx, dy) = letterbox(frame_bgr, self.size)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0]
        dets = decode(out, self.conf, self.iou_thr)
        for d in dets:  # undo letterbox
            d.box = (d.box - np.array([dx, dy, dx, dy])) / r
        return dets
