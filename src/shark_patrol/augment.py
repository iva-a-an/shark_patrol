"""Synthetic sea-condition effects applied to frames: sun glare, waves, murk."""
from __future__ import annotations

import cv2
import numpy as np


def glare(frame: np.ndarray, t: float, strength: float = 0.6) -> np.ndarray:
    h, w = frame.shape[:2]
    cx = int(w * (0.5 + 0.3 * np.sin(t * 0.3)))
    cy = int(h * 0.3)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.35 * max(h, w))
    mask = np.clip(1 - d, 0, 1) ** 2 * strength
    out = frame.astype(np.float32) + mask[..., None] * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def waves(frame: np.ndarray, t: float, amp: float = 4.0, period: float = 60.0) -> np.ndarray:
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + amp * np.sin(2 * np.pi * yy / period + t * 2)
    map_y = yy + amp * np.cos(2 * np.pi * xx / period + t * 1.5)
    return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def murk(frame: np.ndarray, strength: float = 0.35) -> np.ndarray:
    tint = np.full_like(frame, (90, 110, 60))  # BGR green-brown water
    blurred = cv2.GaussianBlur(frame, (0, 0), 2)
    return cv2.addWeighted(blurred, 1 - strength, tint, strength, 0)


EFFECTS = {"glare": glare, "waves": waves, "murk": lambda f, t: murk(f)}


def apply(frame: np.ndarray, t: float, effects: list[str]) -> np.ndarray:
    for name in effects:
        frame = EFFECTS[name](frame, t)
    return frame
