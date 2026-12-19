"""Is a photo a good portrait input? Measurements per photo, from the photo alone.

A good input is one clear face: no second face competing with it, sharp, lit, facing the
camera, big enough, and with room around it for the crop.
"""

import cv2
import numpy as np

from .faces import best_face, detect_faces, face_square, yaw

# A good portrait input, tuned on the first review (2026-12-17: 90 judged photos, 24 removed).
# Head angles: yaw (turn), roll (tilt), pitch (chin up/down), all from YuNet's landmarks.
# Strict on purpose: good photos are plentiful, so losing some is cheap; a bad one wastes review
# time or, worse, slips into training. On FairFace it cut bad inputs from 33% to about 8%.
# Front faces only (the user's call): head turn at most 0.15; tilt and pitch catch extremes.
PORTRAIT = {"second_max": 0.5, "sharp_min": 80.0, "contrast_min": 32.0, "yaw_max": 0.15,
            "roll_max": 10.0, "pitch_min": 0.45, "pitch_max": 0.70, "blank_max": 0.02,
            "color_min": 15.0,  # black-and-white photos give gray drawings (FFHQ's least colorful: ~30)
            # One person, nothing on the face (2026-12-18, round5: 11 of 35 removed, mostly these).
            "edge_face_max": 0.5,  # another face in the crop, even cut off at the edge
            "hand_min": 0.25}  # a hand closer to the face box than this many face sizes

# Ages left out of the dataset (the user's call, 2026-12-18: babies and young kids aren't wanted).
SKIP_AGES = {"0-2", "3-9"}


def is_portrait(q: dict | None, rule: dict = PORTRAIT) -> bool:
    """One clear face: no rival face, sharp, with contrast, facing the camera."""
    if not q or q.get("faces", 0) == 0 or "roll" not in q:
        return False
    return (q["second"] < rule["second_max"] and q["sharp"] >= rule["sharp_min"]
            and q["contrast"] >= rule["contrast_min"] and q["yaw"] <= rule["yaw_max"]
            and abs(q["roll"]) <= rule["roll_max"] and rule["pitch_min"] <= q["pitch"] <= rule["pitch_max"]
            and q.get("blank", 1.0) <= rule["blank_max"] and q.get("color", 0.0) >= rule["color_min"]
            and q.get("edge_face", 1.0) <= rule["edge_face_max"] and q.get("hand", 0.0) >= rule["hand_min"])


def needs_measure(q: dict | None) -> bool:
    """Not measured, or measured before the latest checks (edge_face, hand)."""
    return q is None or (q.get("faces", 0) > 0 and "hand" not in q)


# The crop checks look at the crop window at full size: the whole-photo pass runs at 320 px and
# misses a face cut off at the edge.
CROP_PX = 512
NO_HAND = 99.0
_hands = None
HAND_MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def _hand_detector():
    """MediaPipe's hand landmarker (Apache 2.0), downloaded once to data/models."""
    global _hands
    if _hands is None:
        import urllib.request

        from mediapipe.tasks.python import BaseOptions, vision

        from . import store

        path = store.ROOT / "models" / "hand_landmarker.task"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL, path)
        _hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)), num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
    return _hands


def crop_checks(img_bgr: np.ndarray, face, zoom: float) -> dict:
    """Another face anywhere in the crop, and how close a hand comes to the face."""
    import mediapipe as mp

    from .faces import _model_path, crop_face, face_in_crop

    rgb = crop_face(img_bgr, face, CROP_PX, zoom)
    det = cv2.FaceDetectorYN.create(_model_path(), "", (CROP_PX, CROP_PX), score_threshold=0.2)
    _, faces = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    x0, y0, x1, y1 = face_in_crop(img_bgr.shape, face, CROP_PX, zoom)
    fcx, fcy, fs = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0
    # Faces whose center is away from the main face's: everyone else.
    edge = max((float(f[14]) for f in (faces if faces is not None else [])
                if np.hypot(f[0] + f[2] / 2 - fcx, f[1] + f[3] / 2 - fcy) > 0.3 * fs), default=0.0)
    hand = NO_HAND
    res = _hand_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    for lm in res.hand_landmarks:
        pts = np.array([[p.x * CROP_PX, p.y * CROP_PX] for p in lm])
        dx = np.maximum(0, np.maximum(x0 - pts[:, 0], pts[:, 0] - x1))
        dy = np.maximum(0, np.maximum(y0 - pts[:, 1], pts[:, 1] - y1))
        hand = min(hand, float(np.hypot(dx, dy).min() / fs))
    return {"edge_face": round(edge, 3), "hand": round(hand, 3)}


def measure(img_bgr: np.ndarray, zoom: float = 1.9) -> dict:
    """Numbers describing the photo as a portrait input (see the keys)."""
    h, w = img_bgr.shape[:2]
    faces = detect_faces(img_bgr, threshold=0.5)
    main = best_face(faces)
    if main is None:
        return {"faces": 0}
    x, y, fw, fh = (float(v) for v in main[:4])
    size = max(fw, fh)
    # Other faces at least 35% the size of the main one: real people in the shot, not background specks.
    others = [f for f in faces if not np.array_equal(f, main) and max(f[2], f[3]) >= 0.35 * size]
    second = max((float(max(f[2], f[3])) / size for f in others), default=0.0)

    # Sharpness, light and contrast on the face itself, at a fixed scale.
    x0, y0 = max(0, int(x)), max(0, int(y))
    face = img_bgr[y0 : int(y + fh), x0 : int(x + fw)]
    gray = cv2.cvtColor(cv2.resize(face, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # How much of the crop window falls outside the photo (the crop then shifts, off-center).
    side = size * zoom
    cx, cy = x + fw / 2, y + fh / 2
    out_x = max(0, side / 2 - cx) + max(0, cx + side / 2 - w)
    out_y = max(0, side / 2 - cy) + max(0, cy + side / 2 - h)

    # Head angles from YuNet's landmarks: right eye, left eye, nose, right and left mouth corners.
    rex, rey, lex, ley, nx, ny, rmx, rmy, lmx, lmy = (float(v) for v in main[4:14])
    roll = float(np.degrees(np.arctan2(ley - rey, lex - rex)))  # 0 = eyes level
    eye_y, mouth_y = (rey + ley) / 2, (rmy + lmy) / 2
    # Where the nose sits between the eyes and the mouth: ~0.5 facing the camera, lower when the
    # chin is up, higher when it's down.
    pitch = (ny - eye_y) / max(mouth_y - eye_y, 1e-6)

    # Pure black inside the crop window: FairFace's rotation fill, letterboxing, frames.
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    win = img_bgr[y1 : int(min(h, cy + side / 2)), x1 : int(min(w, cx + side / 2))]
    blank = float((win.max(axis=2) < 8).mean()) if win.size else 1.0

    return {
        "faces": 1 + len(others),
        "second": round(second, 3),  # biggest other face / main face (0 = alone)
        "score": round(float(main[14]), 3),  # detector confidence
        "size": round(size, 1),  # main face, pixels
        "yaw": round(float(yaw(main)), 3),  # head turned left/right (0 = facing the camera)
        "roll": round(roll, 1),  # head tilted sideways, degrees
        "pitch": round(float(pitch), 3),  # chin up/down: ~0.5 facing the camera
        "sharp": round(sharp, 1),  # Laplacian variance at 128 px
        "light": round(float(gray.mean()), 1),  # 0-255
        "contrast": round(float(gray.std()), 1),
        "outside": round(max(out_x, out_y) / side, 3),  # share of the crop window off the photo
        "blank": round(blank, 3),  # share of the crop window that's pure black
        # mean saturation (0-255) of the crop window: ~0 for black-and-white photos
        "color": round(float(cv2.cvtColor(win, cv2.COLOR_BGR2HSV)[..., 1].mean()) if win.size else 0.0, 1),
        # another face in the crop (detector score, 0 = none) and the nearest hand (face sizes)
        **crop_checks(img_bgr, face_square(main), zoom),
    }
