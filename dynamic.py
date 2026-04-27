"""Dynamic gesture recognition: swipes, pinches, hold, etc.

Uses a sliding window of recent landmark features and a small set of
geometric rules. Why rules and not an LSTM? With <30 lines of code we get
high precision, no training data needed, and zero latency. An LSTM is
warranted only when the gesture vocabulary grows past ~10 dynamic types.

Output: a single GestureEvent per detected motion, with a cooldown so a
single swipe doesn't fire 5 times.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from landmarks import HandObservation, WRIST


@dataclass
class GestureEvent:
    name: str               # 'swipe_left' | 'swipe_right' | 'pinch'
    confidence: float


class DynamicGestureDetector:
    def __init__(
        self,
        history: int = 12,           # ~0.4 s at 30 FPS
        swipe_dx: float = 0.30,      # min normalized X displacement
        swipe_aspect: float = 2.0,   # |dx| / |dy| must exceed this
        pinch_thresh: float = 0.05,  # thumb-tip ↔ index-tip distance
        cooldown_ms: int = 700,
    ) -> None:
        self.history = history
        self.swipe_dx = swipe_dx
        self.swipe_aspect = swipe_aspect
        self.pinch_thresh = pinch_thresh
        self.cooldown_ms = cooldown_ms

        self._buf: deque = deque(maxlen=history)
        self._last_emit_t = -1e9
        self._was_pinching = False

    def update(self, obs: Optional[HandObservation], t_ms: float) -> Optional[GestureEvent]:
        if obs is None:
            self._buf.clear()
            self._was_pinching = False
            return None

        # Use the wrist trajectory in image coords for swipe detection.
        wrist_xy = obs.landmarks_xyz[WRIST, :2]
        self._buf.append(wrist_xy.copy())

        # Cooldown gate
        if t_ms - self._last_emit_t < self.cooldown_ms:
            return None

        # ---------- pinch (rising-edge) ----------
        thumb_tip = obs.landmarks_xyz[4, :2]
        index_tip = obs.landmarks_xyz[8, :2]
        d = float(np.linalg.norm(thumb_tip - index_tip))
        is_pinching = d < self.pinch_thresh
        if is_pinching and not self._was_pinching:
            self._was_pinching = True
            self._last_emit_t = t_ms
            return GestureEvent("pinch", confidence=float(1.0 - d / self.pinch_thresh))
        if not is_pinching:
            self._was_pinching = False

        # ---------- swipe ----------
        if len(self._buf) < self.history:
            return None
        pts = np.stack(self._buf)             # (T, 2)
        dx = pts[-1, 0] - pts[0, 0]
        dy = pts[-1, 1] - pts[0, 1]
        if abs(dx) > self.swipe_dx and abs(dx) > self.swipe_aspect * abs(dy):
            self._buf.clear()
            self._last_emit_t = t_ms
            name = "swipe_right" if dx > 0 else "swipe_left"
            return GestureEvent(name, confidence=min(abs(dx) / self.swipe_dx, 1.0))

        return None