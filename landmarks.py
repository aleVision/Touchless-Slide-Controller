"""MediaPipe HandLandmarker wrapper + scale/translation-invariant features.

The trick that makes this generalize: we never feed pixel coordinates to the
classifier. Instead we normalize landmarks to be wrist-centered and scaled
by hand size, so the same gesture looks identical regardless of where the
hand is in the frame, how big it is, or which side of the body it's on.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# 21 MediaPipe hand-landmark indices we care about
WRIST = 0
MIDDLE_MCP = 9          # base of the middle finger — used for scale


@dataclass
class HandObservation:
    """One frame of hand detection."""
    landmarks_xyz: np.ndarray       # (21, 3) raw model output, normalized image coords
    handedness: str                 # 'Left' or 'Right'
    score: float                    # confidence

    @property
    def features(self) -> np.ndarray:
        """Translation- and scale-invariant 63-dim feature vector."""
        pts = self.landmarks_xyz.copy()
        # Translate so the wrist is at the origin.
        pts -= pts[WRIST]
        # Scale by distance wrist → middle MCP so hand size is normalized out.
        scale = np.linalg.norm(pts[MIDDLE_MCP]) + 1e-6
        pts /= scale
        # Mirror left hands so the classifier only ever sees one chirality.
        # (We'll set this externally based on handedness.)
        return pts.flatten().astype(np.float32)


class HandTracker:
    """Thin wrapper around MediaPipe Tasks HandLandmarker."""

    def __init__(self, model_path: Optional[str] = None, max_hands: int = 2,
                 min_conf: float = 0.5) -> None:
        # Auto-download default model if no path given.
        if model_path is None:
            model_path = self._download_default_model()

        base_opts = mp_python.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            num_hands=max_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        self._t = 0

    @staticmethod
    def _download_default_model() -> str:
        """Download the official MediaPipe hand_landmarker.task into ./models."""
        import os, urllib.request
        os.makedirs("models", exist_ok=True)
        path = "models/hand_landmarker.task"
        if not os.path.exists(path):
            url = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
        return path

    def detect(self, frame_bgr: np.ndarray) -> List[HandObservation]:
        """Run detection on a BGR frame, return zero or more observations."""
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._t += 33   # fake monotonic timestamps (ms); we just need them to be increasing
        result = self.landmarker.detect_for_video(mp_image, self._t)

        out: List[HandObservation] = []
        for i, lm_list in enumerate(result.hand_landmarks):
            xyz = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
            handed = result.handedness[i][0].category_name      # 'Left'|'Right'
            score = float(result.handedness[i][0].score)

            # Mirror left hands so geometry is canonicalized.
            if handed == "Left":
                xyz[:, 0] = 1.0 - xyz[:, 0]

            out.append(HandObservation(landmarks_xyz=xyz, handedness=handed, score=score))
        return out

    def close(self) -> None:
        self.landmarker.close()