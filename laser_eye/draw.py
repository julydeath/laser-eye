"""Draw dots on a frame: the Phase 0 stand-in for the laser."""

from __future__ import annotations

import cv2
import numpy as np

GREEN = (60, 220, 60)
RED = (40, 40, 230)
AMBER = (0, 190, 255)


def dots(frame: np.ndarray, points, color=GREEN, label: str = "") -> np.ndarray:
    out = frame
    r = max(6, frame.shape[1] // 300)
    for i, p in enumerate(points):
        x, y = int(p[0]), int(p[1])
        cv2.circle(out, (x, y), r * 3, (0, 0, 0), max(2, r // 2) + 2)
        cv2.circle(out, (x, y), r * 3, color, max(2, r // 2))
        cv2.circle(out, (x, y), r, color, -1)
        if label:
            cv2.putText(out, f"{label} {i + 1}", (x + r * 4, y - r * 2), cv2.FONT_HERSHEY_SIMPLEX, r / 8, color, max(1, r // 4))
    return out


def crosses(frame: np.ndarray, points, color=RED) -> np.ndarray:
    r = max(6, frame.shape[1] // 300) * 3
    for p in points:
        x, y = int(p[0]), int(p[1])
        cv2.line(frame, (x - r, y - r), (x + r, y + r), color, 3)
        cv2.line(frame, (x - r, y + r), (x + r, y - r), color, 3)
    return frame


def banner(frame: np.ndarray, text: str) -> np.ndarray:
    scale = frame.shape[1] / 1600
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(frame, (0, 0), (tw + 40, th + 40), (0, 0, 0), -1)
    cv2.putText(frame, text, (20, th + 20), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return frame


def fit(frame: np.ndarray, max_width: int = 1400) -> np.ndarray:
    if frame.shape[1] <= max_width:
        return frame
    s = max_width / frame.shape[1]
    return cv2.resize(frame, None, fx=s, fy=s)
