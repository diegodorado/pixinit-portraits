"""Face detection (OpenCV YuNet) and square face crops."""

from functools import cache

import cv2
import numpy as np

# YuNet misses faces that fill a large frame: detect on a copy at most this wide.
DETECT_MAX = 320


@cache
def _model_path() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")


def detect_faces(img_bgr: np.ndarray, threshold: float = 0.7) -> np.ndarray:
    """All faces as rows in image pixels: x, y, w, h, 5 landmarks (x, y), score.

    Landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner.
    """
    h, w = img_bgr.shape[:2]
    k = min(1.0, DETECT_MAX / max(h, w))
    small = cv2.resize(img_bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    det = cv2.FaceDetectorYN.create(_model_path(), "", (small.shape[1], small.shape[0]), score_threshold=threshold)
    _, faces = det.detect(small)
    if faces is None:
        return np.zeros((0, 15), np.float32)
    faces = faces.copy()
    faces[:, :14] /= k
    return faces


def best_face(faces: np.ndarray) -> np.ndarray | None:
    """The biggest, most confident face row, or None."""
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[14] * f[2] * f[3])


def face_square(row) -> tuple[float, float, float] | None:
    """(center_x, center_y, size) of a face row."""
    if row is None:
        return None
    x, y, fw, fh = row[:4]
    return float(x + fw / 2), float(y + fh / 2), float(max(fw, fh))


def yaw(row) -> float:
    """How far the head is turned: nose offset from the eyes' midpoint, in eye distances.

    About 0 when facing the camera, 0.3 at a three-quarter view, 0.6+ near profile.
    """
    if row is None:
        return float("inf")
    rex, rey, lex, ley, nx = row[4], row[5], row[6], row[7], row[8]
    eye_dist = max(((lex - rex) ** 2 + (ley - rey) ** 2) ** 0.5, 1e-6)
    return abs(nx - (rex + lex) / 2) / eye_dist


def detect_face(img_bgr: np.ndarray) -> tuple[float, float, float] | None:
    """Most confident face as (center_x, center_y, size), or None."""
    return face_square(best_face(detect_faces(img_bgr)))


def crop_window(shape, face, zoom: float) -> tuple[int, int, int]:
    """(x1, y1, side) of crop_face's square window in the image."""
    h, w = shape[:2]
    if face is None:
        cx, cy, side = w / 2, h / 2, min(h, w)
    else:
        cx, cy, fs = face
        side = min(int(fs * zoom), h, w)
    x1 = int(min(max(cx - side / 2, 0), w - side))
    y1 = int(min(max(cy - side / 2, 0), h - side))
    return x1, y1, side


def face_in_crop(shape, face, size: int, zoom: float) -> tuple[float, float, float, float]:
    """The face square (x0, y0, x1, y1) in the coordinates of a size x size crop_face crop."""
    x1, y1, side = crop_window(shape, face, zoom)
    cx, cy, fs = face
    s = size / side
    return ((cx - fs / 2 - x1) * s, (cy - fs / 2 - y1) * s, (cx + fs / 2 - x1) * s, (cy + fs / 2 - y1) * s)


def crop_face(img_bgr: np.ndarray, face, size: int, zoom: float = 1.9) -> np.ndarray:
    """Square RGB crop `zoom` x the face size around it (center crop if no face).

    The window is shifted, not clipped, at the image edges so the crop stays square.
    """
    x1, y1, side = crop_window(img_bgr.shape, face, zoom)
    crop = img_bgr[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
