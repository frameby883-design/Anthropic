"""Turning a landscape clip into a 9:16 vertical one that keeps the speaker in frame.

Faces are found with OpenCV's YuNet detector on a few frames per second. The
camera then follows the main face with a dead zone and easing, so it holds
still while the speaker moves a little and pans smoothly when they move a lot.
If no model or no face is available, it falls back to a centre crop.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR

log = logging.getLogger(__name__)

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DETECT_WIDTH = 640
SAMPLES_PER_SECOND = 5


def _yunet_path() -> Path | None:
    path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
    if path.exists() and path.stat().st_size > 100_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(YUNET_URL, tmp)
        if tmp.stat().st_size < 100_000:  # an error page, not the model
            tmp.unlink()
            raise RuntimeError("unexpected download")
        tmp.rename(path)
        return path
    except Exception as exc:  # network off, etc.
        log.warning("Face model unavailable (%s); using centre crop", exc)
        return None


class FaceDetector:
    def __init__(self) -> None:
        model = _yunet_path()
        self.net = (
            cv2.FaceDetectorYN.create(str(model), "", (DETECT_WIDTH, 360), 0.6, 0.3, 50)
            if model else None
        )

    def faces(self, frame: np.ndarray) -> list[tuple[float, float, float]]:
        """Return (centre_x, area, score) for each face, in original-frame pixels."""
        if self.net is None:
            return []
        h, w = frame.shape[:2]
        scale = DETECT_WIDTH / w
        small = cv2.resize(frame, (DETECT_WIDTH, int(h * scale)))
        self.net.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.net.detect(small)
        if found is None:
            return []
        out = []
        for f in found:
            x, y, fw, fh, score = f[0], f[1], f[2], f[3], f[-1]
            out.append(((x + fw / 2) / scale, (fw * fh) / scale**2, float(score)))
        return out


def track_centres(video: Path, fps: float, src_w: int, crop_w: int,
                  detector: FaceDetector | None) -> np.ndarray:
    """Per-frame x centre of the crop window for `video`."""
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, int(round(fps / SAMPLES_PER_SECOND)))
    sample_idx: list[int] = []
    sample_x: list[float] = []
    prev: float | None = None
    i = 0
    while detector is not None and detector.net is not None:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                faces = detector.faces(frame)
                if faces:
                    best = max(faces, key=lambda f: f[1] * f[2])
                    target = best[0]
                    if prev is not None:
                        # Stay on the current speaker unless someone else clearly dominates.
                        near = [f for f in faces if abs(f[0] - prev) < 0.15 * src_w]
                        if near:
                            cand = max(near, key=lambda f: f[1] * f[2])
                            if cand[1] * cand[2] >= 0.6 * best[1] * best[2]:
                                target = cand[0]
                    sample_idx.append(i)
                    sample_x.append(target)
                    prev = target
        i += 1
    cap.release()
    n_frames = max(n_frames, i)

    centre = src_w / 2
    if not sample_x:
        return np.full(n_frames, centre)

    raw = np.interp(np.arange(n_frames), sample_idx, sample_x)
    # Median filter (~1.2 s) removes detector jitter and brief false detections.
    win = max(1, int(fps * 1.2)) | 1
    pad = win // 2
    padded = np.pad(raw, pad, mode="edge")
    med = np.array([np.median(padded[k:k + win]) for k in range(n_frames)])

    # Virtual camera: dead zone plus easing.
    dead = 0.06 * crop_w
    cam = np.empty(n_frames)
    pos = med[0]
    moving = False
    for k in range(n_frames):
        diff = med[k] - pos
        if abs(diff) > dead:
            moving = True
        if moving:
            pos += diff * 0.12
            if abs(diff) < 2:
                moving = False
        cam[k] = pos
    half = crop_w / 2
    return np.clip(cam, half, src_w - half)


def crop_geometry(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Size of the crop window in source pixels with the output's aspect ratio."""
    target = out_w / out_h
    if src_w / src_h > target:  # wider than 9:16: crop the sides
        return int(round(src_h * target)) & ~1, src_h & ~1
    return src_w & ~1, int(round(src_w / target)) & ~1  # narrower: crop top/bottom
