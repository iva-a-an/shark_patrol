"""Minimal IoU tracker: links detections across frames so one shark = one track.

Good enough for a skeleton; swap for ByteTrack/BoT-SORT when needed.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection, iou


@dataclass
class Track:
    id: int
    cls: int
    box: np.ndarray
    score: float
    hits: int = 1
    misses: int = 0
    alerted: bool = False
    history: list[float] = field(default_factory=list)


class IoUTracker:
    def __init__(self, iou_thr: float = 0.3, max_misses: int = 10):
        self.iou_thr, self.max_misses = iou_thr, max_misses
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    def update(self, dets: list[Detection]) -> list[Track]:
        unmatched = list(range(len(dets)))
        for t in self.tracks:
            cands = [i for i in unmatched if dets[i].cls == t.cls]
            if cands:
                ious = iou(t.box, np.stack([dets[i].box for i in cands]))
                best = int(ious.argmax())
                if ious[best] >= self.iou_thr:
                    d = dets[cands[best]]
                    t.box, t.score = d.box, d.score
                    t.hits += 1
                    t.misses = 0
                    t.history.append(d.score)
                    unmatched.remove(cands[best])
                    continue
            t.misses += 1
        for i in unmatched:
            d = dets[i]
            self.tracks.append(Track(next(self._ids), d.cls, d.box, d.score, history=[d.score]))
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return [t for t in self.tracks if t.misses == 0]
