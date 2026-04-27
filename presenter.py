"""Silent Presenter — touchless slide controller.

Combines static gestures (open_palm, fist, ...) and dynamic gestures
(swipe_left, swipe_right, pinch) into a single live demo. Emits keyboard
events that work with any slideshow tool (Keynote, PowerPoint, Google
Slides, PDF viewers — they all use Left/Right arrow + B/W for blank).

Default mapping:
    swipe_right  → Right Arrow   (next slide)
    swipe_left   → Left Arrow    (previous slide)
    pinch        → 'b'           (blank screen toggle)
    open_palm    → 'p'           (resume / play)
    fist         → 'esc'         (exit slideshow)

Pass --no-keys to just visualize without sending keystrokes.
"""
import argparse
import time
from typing import Optional

import cv2
import numpy as np

from landmarks import HandTracker
from dynamic import DynamicGestureDetector

try:
    from classifier import StaticGestureClassifier
    HAS_STATIC = True
except Exception:
    HAS_STATIC = False


# Default action mapping — adjust freely
ACTION_MAP = {
    "swipe_right": "right",
    "swipe_left":  "left",
    "pinch":       "b",
    "open_palm":   "p",
    "fist":        "esc",
}


def send_key(key: str) -> None:
    """Send a single keystroke. Lazily imports pyautogui so the rest of the
    project still works on headless boxes."""
    try:
        import pyautogui
        pyautogui.press(key)
    except Exception as e:
        print(f"  (couldn't send key {key!r}: {e})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=int, default=0)
    ap.add_argument("--ckpt", default="models/static_gesture.pt")
    ap.add_argument("--no-keys", action="store_true",
                    help="Visualize only — don't send keystrokes.")
    ap.add_argument("--static-conf", type=float, default=0.85,
                    help="Min probability before a static gesture fires an action.")
    args = ap.parse_args()

    tracker = HandTracker()
    dynamic = DynamicGestureDetector()

    static: Optional[StaticGestureClassifier] = None
    if HAS_STATIC:
        try:
            static = StaticGestureClassifier(args.ckpt)
            print(f"Loaded static classifier: {static.class_names}")
        except Exception as e:
            print(f"No static classifier ({e}); dynamic-only mode.")

    cap = cv2.VideoCapture(args.src)
    if not cap.isOpened():
        raise RuntimeError(f"Camera {args.src} unavailable")

    last_static_emit, last_static_label = 0.0, None
    HUD_DISPLAY_MS = 1500
    last_event_text, last_event_t = "", 0.0

    print("Press Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        t_ms = time.time() * 1000

        obs_list = tracker.detect(frame)
        primary = obs_list[0] if obs_list else None

        # ----- dynamic gesture (always runs) -----
        ev = dynamic.update(primary, t_ms)
        if ev is not None:
            print(f"[{ev.name}] conf={ev.confidence:.2f}")
            last_event_text = f"{ev.name}  {ev.confidence:.2f}"
            last_event_t = t_ms
            if not args.no_keys and ev.name in ACTION_MAP:
                send_key(ACTION_MAP[ev.name])

        # ----- static gesture (debounced) -----
        if static is not None and primary is not None:
            label, prob = static.predict(primary.features)
            if prob >= args.static_conf:
                same_as_last = (label == last_static_label)
                cooled = (t_ms - last_static_emit) > 1000  # 1 s debounce
                if cooled or not same_as_last:
                    last_static_emit = t_ms
                    last_static_label = label
                    print(f"[{label}] prob={prob:.2f}")
                    last_event_text = f"{label}  {prob:.2f}"
                    last_event_t = t_ms
                    if not args.no_keys and label in ACTION_MAP:
                        send_key(ACTION_MAP[label])

        # ----- HUD -----
        disp = frame.copy()
        if primary is not None:
            draw_landmarks(disp, primary.landmarks_xyz)

        if last_event_text and (t_ms - last_event_t) < HUD_DISPLAY_MS:
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 50), (40, 40, 40), -1)
            cv2.putText(disp, last_event_text, (15, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.putText(disp, "Q to quit", (10, disp.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Silent Presenter", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


def draw_landmarks(img: np.ndarray, xyz: np.ndarray) -> None:
    h, w = img.shape[:2]
    for x, y, _ in xyz:
        cv2.circle(img, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
    # connect the bones for a cleaner look
    bones = [(0,1),(1,2),(2,3),(3,4),
             (0,5),(5,6),(6,7),(7,8),
             (5,9),(9,10),(10,11),(11,12),
             (9,13),(13,14),(14,15),(15,16),
             (13,17),(17,18),(18,19),(19,20),
             (0,17)]
    for a, b in bones:
        pa = (int(xyz[a, 0] * w), int(xyz[a, 1] * h))
        pb = (int(xyz[b, 0] * w), int(xyz[b, 1] * h))
        cv2.line(img, pa, pb, (180, 220, 255), 1)


if __name__ == "__main__":
    main()