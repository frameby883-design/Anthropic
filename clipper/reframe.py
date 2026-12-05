"""Turning a landscape clip into a 9:16 vertical one that keeps the speaker in frame.

Faces are found with OpenCV's YuNet detector on a few frames per second. The
camera then follows the main face with a dead zone and easing, so it holds
still while the speaker moves a little and pans smoothly when they move a lot.
When two people are on camera and too far apart for one vertical crop, the
frame splits: the left-hand speaker on top, the right-hand one below. If no
model or no face is available, it falls back to a centre crop.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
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

    def faces(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Return (centre_x, centre_y, area, score) for each face, in original-frame pixels."""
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
            out.append(((x + fw / 2) / scale, (y + fh / 2) / scale,
                        (fw * fh) / scale**2, float(score)))
        return out


@dataclass
class LayoutPlan:
    """Per-frame framing for one clip.

    In single frames one window of crop_w x crop_h is centred on `cam`. In split
    frames the output is stacked: the left-hand speaker on top and the right-hand
    one below, each a half_w x half_h window centred on (top_x, top_y) and
    (bot_x, bot_y).
    """
    split: np.ndarray
    cam: np.ndarray
    top_x: np.ndarray
    top_y: np.ndarray
    bot_x: np.ndarray
    bot_y: np.ndarray
    half_w: int
    half_h: int

    @property
    def kind(self) -> str:
        if self.split.all():
            return "split"
        return "mixed" if self.split.any() else "single"

    def split_at(self, fps: float):
        """A function telling whether time t (seconds into the clip) is split-screen."""
        return lambda t: bool(self.split[min(max(int(t * fps), 0), len(self.split) - 1)])


def _weight(face) -> float:
    return face[2] * face[3]


def _camera(target: np.ndarray, fps: float, dead: float) -> np.ndarray:
    """Median-filter a target track, then follow it with a dead zone and easing."""
    n = len(target)
    win = max(1, int(fps * 1.2)) | 1  # ~1.2 s removes jitter and brief false detections
    padded = np.pad(target, win // 2, mode="edge")
    med = np.array([np.median(padded[k:k + win]) for k in range(n)])
    cam = np.empty(n)
    pos = med[0]
    moving = False
    for k in range(n):
        diff = med[k] - pos
        if abs(diff) > dead:
            moving = True
        if moving:
            pos += diff * 0.12
            if abs(diff) < 2:
                moving = False
        cam[k] = pos
    return cam


def _hold(flags: np.ndarray, min_len: int) -> np.ndarray:
    """Remove layout runs shorter than min_len frames, so the layout doesn't flicker."""
    flags = flags.copy()
    changed = True
    while changed and len(flags):
        changed = False
        edges = np.flatnonzero(np.diff(flags.astype(np.int8))) + 1
        bounds = [0, *edges.tolist(), len(flags)]
        runs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        if len(runs) < 2:
            break
        # Flip the shortest run that is too short, then look again.
        a, b = min(runs, key=lambda r: r[1] - r[0])
        if b - a < min_len:
            flags[a:b] = not flags[a]
            changed = True
    return flags


def split_geometry(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Size, in source pixels, of each half's window in the split layout."""
    aspect = out_w / (out_h / 2)
    half_w = min(src_w * 0.45, src_h * aspect)
    return int(half_w) & ~1, int(half_w / aspect) & ~1


def plan_layout(video: Path, fps: float, src_w: int, src_h: int, crop_w: int,
                out_w: int, out_h: int, detector: FaceDetector | None,
                layout: str = "auto") -> LayoutPlan:
    """Decide, frame by frame, between one speaker in frame and a two-speaker split."""
    half_w, half_h = split_geometry(src_w, src_h, out_w, out_h)
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, int(round(fps / SAMPLES_PER_SECOND)))

    single_idx: list[int] = []
    single_x: list[float] = []
    sample_idx: list[int] = []   # every sampled frame
    sample_split: list[bool] = []
    pair_idx: list[int] = []
    pairs: list[tuple[float, float, float, float]] = []  # left x, left y, right x, right y
    prev: float | None = None
    i = 0
    while detector is not None and detector.net is not None:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            faces = detector.faces(frame) if ok else []
            is_split = False
            if faces:
                ranked = sorted(faces, key=_weight, reverse=True)
                best = ranked[0]
                target = best[0]
                if prev is not None:
                    # Stay on the current speaker unless someone else clearly dominates.
                    near = [f for f in faces if abs(f[0] - prev) < 0.15 * src_w]
                    if near:
                        cand = max(near, key=_weight)
                        if _weight(cand) >= 0.6 * _weight(best):
                            target = cand[0]
                single_idx.append(i)
                single_x.append(target)
                prev = target
                # Two people of similar size, too far apart to share one vertical crop.
                if len(ranked) >= 2 and ranked[1][2] >= 0.35 * best[2]:
                    a, b = sorted(ranked[:2], key=lambda f: f[0])
                    if b[0] - a[0] > 0.55 * crop_w:
                        is_split = True
                        pair_idx.append(i)
                        pairs.append((a[0], a[1], b[0], b[1]))
            sample_idx.append(i)
            sample_split.append(is_split)
        i += 1
    cap.release()
    n = max(n_frames, i)
    frames = np.arange(n)

    centre = src_w / 2
    if single_x:
        cam = _camera(np.interp(frames, single_idx, single_x), fps, 0.06 * crop_w)
    else:
        cam = np.full(n, centre)
    cam = np.clip(cam, crop_w / 2, src_w - crop_w / 2)

    if layout == "single" or not pairs:
        split = np.zeros(n, dtype=bool)
    elif layout == "split":
        split = np.ones(n, dtype=bool)
    else:
        # Each frame takes the decision of the latest sample, then a ~1.5 s
        # majority vote and a 2 s minimum hold keep the layout steady.
        nearest = np.searchsorted(sample_idx, frames, side="right") - 1
        raw = np.asarray(sample_split, dtype=float)[np.clip(nearest, 0, None)]
        win = max(1, int(fps * 1.5)) | 1
        padded = np.pad(raw, win // 2, mode="edge")
        voted = np.convolve(padded, np.ones(win) / win, mode="valid") > 0.5
        split = _hold(voted, int(fps * 2))

    if pairs:
        p = np.asarray(pairs)
        dead = 0.06 * half_w
        lift = 0.1 * half_h  # put faces a little above the middle of each half
        tracks = [_camera(np.interp(frames, pair_idx, p[:, k]), fps, dead) for k in range(4)]
        top_x, top_y, bot_x, bot_y = tracks
        top_y, bot_y = top_y + lift, bot_y + lift
    else:
        top_x = bot_x = cam
        top_y = bot_y = np.full(n, src_h / 2)
    clip_x = lambda a: np.clip(a, half_w / 2, src_w - half_w / 2)
    clip_y = lambda a: np.clip(a, half_h / 2, src_h - half_h / 2)
    return LayoutPlan(split, cam, clip_x(top_x), clip_y(top_y), clip_x(bot_x), clip_y(bot_y),
                      half_w, half_h)


def track_centres(video: Path, fps: float, src_w: int, crop_w: int,
                  detector: FaceDetector | None) -> np.ndarray:
    """Per-frame x centre of a single crop window (no split-screen)."""
    cap = cv2.VideoCapture(str(video))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    cap.release()
    return plan_layout(video, fps, src_w, src_h, crop_w, 1080, 1920, detector, "single").cam


def crop_geometry(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Size of the crop window in source pixels with the output's aspect ratio."""
    target = out_w / out_h
    if src_w / src_h > target:  # wider than 9:16: crop the sides
        return int(round(src_h * target)) & ~1, src_h & ~1
    return src_w & ~1, int(round(src_w / target)) & ~1  # narrower: crop top/bottom
