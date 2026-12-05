"""Turning a landscape clip into a 9:16 vertical one that keeps the speaker in frame.

Faces are found with OpenCV's YuNet detector on a few frames per second. The
camera then follows the main face with a dead zone and easing, so it holds
still while the speaker moves a little and pans smoothly when they move a lot.
When two people are on camera and too far apart for one vertical crop, it
works out who is talking from mouth movement (YuNet's mouth-corner landmarks)
checked against the audio. It cuts to that person, and splits the frame
(left-hand speaker on top) when both talk or it can't tell. If no model or no
face is available, it falls back to a centre crop.
"""

from __future__ import annotations

import logging
import subprocess
import urllib.request
from dataclasses import dataclass, field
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

    def faces(self, frame: np.ndarray) -> list[tuple]:
        """Return (centre_x, centre_y, area, score, mouth_box, face_box) for each face.

        Coordinates are original-frame pixels; boxes are (x0, y0, x1, y1). The mouth
        box comes from YuNet's two mouth-corner landmarks.
        """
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
            # Landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner.
            mx0, mx1 = sorted((f[10], f[12]))
            my = (f[11] + f[13]) / 2
            mouth = ((mx0 - 0.15 * fw) / scale, (my - 0.12 * fh) / scale,
                     (mx1 + 0.15 * fw) / scale, (my + 0.22 * fh) / scale)
            face = (x / scale, y / scale, (x + fw) / scale, (y + fh) / scale)
            out.append(((x + fw / 2) / scale, (y + fh / 2) / scale,
                        (fw * fh) / scale**2, float(score), mouth, face))
        return out


# Per-frame layout labels.
SINGLE = 0  # one crop following the most prominent face
SPLIT = 1   # two speakers stacked
LEFT = 2    # one crop on the left-hand speaker of a pair (they are talking)
RIGHT = 3   # one crop on the right-hand speaker of a pair
UNKNOWN = -1

# A speaker must move their mouth this much more than the other person...
DOMINANCE = 1.5
# ...and at least this much (mean absolute grey-level change, 0-255).
MIN_MOUTH_MOTION = 1.0
# A speaker decision needs this many samples in a row (~0.6 s) to count.
MIN_EVIDENCE = 3


@dataclass
class LayoutPlan:
    """Per-frame framing for one clip.

    `labels` holds SINGLE, SPLIT, LEFT or RIGHT for each frame. In non-split
    frames one crop_w x crop_h window is centred on `cam`. In split frames the
    output is stacked: the left-hand speaker on top and the right-hand one
    below, each a half_w x half_h window centred on (top_x, top_y) and (bot_x, bot_y).
    """
    labels: np.ndarray
    cam: np.ndarray
    top_x: np.ndarray
    top_y: np.ndarray
    bot_x: np.ndarray
    bot_y: np.ndarray
    half_w: int
    half_h: int
    speaker_sides: dict = field(default_factory=dict)  # diarized speaker -> LEFT/RIGHT
    shot_cuts: list = field(default_factory=list)      # frames where the source cuts to a new shot

    @property
    def split(self) -> np.ndarray:
        return self.labels == SPLIT

    @property
    def kind(self) -> str:
        split = self.split
        if split.all():
            return "split"
        return "mixed" if split.any() else "single"

    @property
    def speaker_cuts(self) -> int:
        """How many times the framing changes (cuts between speakers or layouts)."""
        return int(np.count_nonzero(np.diff(self.labels)))

    def split_at(self, fps: float):
        """A function telling whether time t (seconds into the clip) is split-screen."""
        split = self.split
        return lambda t: bool(split[min(max(int(t * fps), 0), len(split) - 1)])


def _weight(face) -> float:
    return face[2] * face[3]


def _camera(target: np.ndarray, fps: float, dead: float) -> np.ndarray:
    """Median-filter a target track, then follow it with a dead zone and easing."""
    n = len(target)
    if n == 0:
        return target.copy()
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


CUT_THRESHOLD = 0.5  # histogram correlation below this between consecutive frames = a new shot


def _signature(frame: np.ndarray) -> np.ndarray:
    """A tiny luminance histogram for spotting shot changes."""
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0], None, [32], [0, 256])
    return cv2.normalize(hist, hist).flatten()


def is_cut(prev_sig: np.ndarray | None, sig: np.ndarray) -> bool:
    if prev_sig is None:
        return False
    return cv2.compareHist(prev_sig, sig, cv2.HISTCMP_CORREL) < CUT_THRESHOLD


def _segments(labels: np.ndarray, cuts: list[int]) -> list[tuple[int, int]]:
    """Runs of one label, also broken at shot changes."""
    bounds = {0, len(labels)} | {c for c in cuts if 0 < c < len(labels)}
    for a, b in _runs(labels):
        bounds |= {a, b}
    edges = sorted(bounds)
    return list(zip(edges[:-1], edges[1:]))


def _interp_within(frames: np.ndarray, idx: list[int], vals, segments, fallback: np.ndarray) -> np.ndarray:
    """Interpolate samples, using only the samples inside each segment (no blending across cuts)."""
    out = fallback.copy()
    idx_a, vals_a = np.asarray(idx), np.asarray(vals, dtype=float)
    for a, b in segments:
        sel = (idx_a >= a) & (idx_a < b)
        if sel.any():
            out[a:b] = np.interp(frames[a:b], idx_a[sel], vals_a[sel])
    return out


def _runs(labels: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(labels)) + 1
    bounds = [0, *edges.tolist(), len(labels)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _hold(labels: np.ndarray, min_len: int) -> np.ndarray:
    """Remove runs shorter than min_len frames, so the framing doesn't flicker.

    The shortest short run takes the label of its longer neighbour, repeatedly.
    Works on booleans or integer labels.
    """
    labels = labels.copy()
    while len(labels):
        runs = _runs(labels)
        if len(runs) < 2:
            break
        idx = min(range(len(runs)), key=lambda r: runs[r][1] - runs[r][0])
        a, b = runs[idx]
        if b - a >= min_len:
            break
        left = runs[idx - 1] if idx > 0 else None
        right = runs[idx + 1] if idx + 1 < len(runs) else None
        nb = max((r for r in (left, right) if r), key=lambda r: r[1] - r[0])
        labels[a:b] = labels[nb[0]]
    return labels


def _vote(labels: np.ndarray, win: int) -> np.ndarray:
    """Sliding majority vote over integer labels (a categorical median filter)."""
    values = np.unique(labels)
    if len(values) < 2:
        return labels.copy()
    padded = np.pad(labels, win // 2, mode="edge")
    kernel = np.ones(win)
    counts = np.stack([np.convolve(padded == v, kernel, mode="valid") for v in values])
    return values[np.argmax(counts, axis=0)]


def _fill_unknown(labels: np.ndarray, default: int) -> np.ndarray:
    """Unknown samples (silence) keep the previous decision; leading ones take the next."""
    out = labels.copy()
    known = np.flatnonzero(out != UNKNOWN)
    if not len(known):
        out[:] = default
        return out
    out[:known[0]] = out[known[0]]
    for k in range(known[0] + 1, len(out)):
        if out[k] == UNKNOWN:
            out[k] = out[k - 1]
    return out


def _speaker_at(turns, t: float) -> int | None:
    """The single speaker talking at time t, -1 if several overlap, None if nobody."""
    active = {tr.speaker for tr in turns if tr.start <= t < tr.end}
    if not active:
        return None
    return active.pop() if len(active) == 1 else -1


def map_speakers_to_sides(turns, times: np.ndarray, visual: np.ndarray,
                          min_votes: int = 3, agreement: float = 0.7) -> dict[int, int]:
    """Match diarized voices to the left or right face.

    A vote is a moment where lip movement clearly shows one side talking while
    exactly one voice is heard. A voice is matched when it has at least
    min_votes and `agreement` of them point the same way; each side takes the
    voice with the most votes. Off-camera voices stay unmatched.
    """
    votes: dict[int, dict[int, int]] = {}
    for t, lab in zip(times, visual):
        if lab not in (LEFT, RIGHT):
            continue
        spk = _speaker_at(turns, t)
        if spk is None or spk < 0:
            continue
        votes.setdefault(spk, {LEFT: 0, RIGHT: 0})[lab] += 1
    candidates = []
    for spk, v in votes.items():
        total = v[LEFT] + v[RIGHT]
        side = LEFT if v[LEFT] >= v[RIGHT] else RIGHT
        if total >= min_votes and v[side] / total >= agreement:
            candidates.append((v[side], spk, side))
    sides: dict[int, int] = {}
    for _, spk, side in sorted(candidates, reverse=True):
        if side not in sides.values():
            sides[spk] = side
    return sides


def _audio_labels(turns, times: np.ndarray, sides: dict[int, int], visual: np.ndarray,
                  layout: str) -> np.ndarray:
    """Per-sample labels from diarization, falling back to lip movement for unmatched voices."""
    out = np.full(len(times), UNKNOWN)
    for j, t in enumerate(times):
        spk = _speaker_at(turns, t)
        if spk is None:
            continue  # silence: keep the previous decision
        if spk == -1:
            out[j] = SPLIT if layout == "auto" else visual[j]
        elif spk in sides:
            out[j] = sides[spk]
        else:
            out[j] = visual[j]  # a voice we couldn't place: trust the lips
    return out


def _require_evidence(labels: np.ndarray, min_run: int) -> np.ndarray:
    """Forget decisions that hold for fewer than min_run samples in a row.

    One or two samples at the edge of speech, or a quick "yeah", are weak
    evidence; marking them unknown lets the previous speaker carry on.
    """
    out = labels.copy()
    for a, b in _runs(labels):
        if labels[a] != UNKNOWN and b - a < min_run:
            out[a:b] = UNKNOWN
    return out


def _region_motion(prev: np.ndarray, cur: np.ndarray, box) -> float:
    """Mean absolute change between two grey frames inside box (x0, y0, x1, y1)."""
    h, w = cur.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0
    return float(cv2.absdiff(prev[y0:y1, x0:x1], cur[y0:y1, x0:x1]).mean())


def mouth_activity(prev: np.ndarray | None, cur: np.ndarray, face) -> float:
    """How much a face's mouth moved between two consecutive grey frames.

    Motion of the whole face is subtracted, so nodding or a moving camera don't
    count as talking. Faces without landmarks score 0.
    """
    if prev is None or len(face) < 6 or face[4] is None:
        return 0.0
    mouth = _region_motion(prev, cur, face[4])
    head = _region_motion(prev, cur, face[5])
    return max(0.0, mouth - 0.8 * head)


def voiced_at(video: Path, times: np.ndarray, window: float = 0.25) -> np.ndarray:
    """Whether there is speech-level sound around each time (seconds) in `video`.

    If the clip has no audio, everything counts as voiced, so faces alone decide.
    """
    rate = 16000
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(rate),
         "-f", "s16le", "-"],
        capture_output=True,
    )
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768
    if proc.returncode != 0 or len(pcm) < rate // 10:
        return np.ones(len(times), dtype=bool)
    half = int(window * rate)
    rms = np.array([
        np.sqrt(np.mean(pcm[max(0, int(t * rate) - half): int(t * rate) + half] ** 2) + 1e-12)
        for t in times
    ])
    loud = np.percentile(rms, 90)
    return (rms > 0.3 * loud) & (rms > 0.005)


def split_geometry(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Size, in source pixels, of each half's window in the split layout."""
    aspect = out_w / (out_h / 2)
    half_w = min(src_w * 0.45, src_h * aspect)
    return int(half_w) & ~1, int(half_w / aspect) & ~1


def plan_layout(video: Path, fps: float, src_w: int, src_h: int, crop_w: int,
                out_w: int, out_h: int, detector: FaceDetector | None,
                layout: str = "auto", turns: list | None = None) -> LayoutPlan:
    """Decide the framing of every frame.

    layout:
      "auto"    - two people on camera: a single crop on whoever is talking, and
                  split screen when both talk or it is unclear (default).
      "speaker" - like auto, but never split: always cut to the active speaker.
      "split"   - split screen whenever two people are on camera.
      "single"  - always follow the most prominent face; no speaker detection.

    turns: optional speaker turns from diarization (start, end, speaker; seconds
    into this clip). Each voice is matched to the left or right face where lip
    movement is clear; the audio then says who is talking, even when a face is
    turned away, and overlapping voices give a split screen.
    """
    sides: dict[int, int] = {}
    half_w, half_h = split_geometry(src_w, src_h, out_w, out_h)
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, int(round(fps / SAMPLES_PER_SECOND)))
    use_speaker = layout in ("auto", "speaker")

    single_idx: list[int] = []
    single_x: list[float] = []
    sample_idx: list[int] = []    # every sampled frame
    sample_pair: list[bool] = []  # two people far apart on this sample?
    pair_idx: list[int] = []
    pairs: list[tuple[float, float, float, float]] = []  # left x, left y, right x, right y
    mouths: list[tuple[float, float]] = []               # left, right mouth activity
    prev: float | None = None
    prev_grey: np.ndarray | None = None
    prev_sig: np.ndarray | None = None
    cuts: list[int] = []  # frames that start a new shot
    i = 0
    while detector is not None and detector.net is not None:
        if not cap.grab():
            break
        sample = i % step == 0
        before_sample = use_speaker and (i + 1) % step == 0
        ok, frame = cap.retrieve()  # every frame: shot changes are found to the frame
        if not ok:
            i += 1
            continue
        sig = _signature(frame)
        if is_cut(prev_sig, sig):
            cuts.append(i)
            prev = None  # a new shot: no reason to stay on the old position
            prev_grey = None
            if not sample:  # look at the new shot straight away
                sample = True
        prev_sig = sig
        if before_sample and not sample:
            prev_grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if sample:
            faces = detector.faces(frame)
            is_pair = False
            if faces:
                ranked = sorted(faces, key=_weight, reverse=True)
                best = ranked[0]
                target = best[0]
                if prev is not None:
                    # Stay on the current person unless someone else clearly dominates.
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
                        is_pair = True
                        pair_idx.append(i)
                        pairs.append((a[0], a[1], b[0], b[1]))
                        if use_speaker:
                            grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
                            mouths.append((mouth_activity(prev_grey, grey, a),
                                           mouth_activity(prev_grey, grey, b)))
            sample_idx.append(i)
            sample_pair.append(is_pair)
            prev_grey = None
            if before_sample:  # sampling every frame: this frame is the next one's "before"
                prev_grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        i += 1
    cap.release()
    n = max(n_frames, i)
    frames = np.arange(n)

    # One label per sample.
    sample_labels = np.where(np.asarray(sample_pair, dtype=bool), SPLIT, SINGLE).astype(int)
    if layout == "single":
        sample_labels[:] = SINGLE
    elif use_speaker and pairs:
        m = np.asarray(mouths)
        k = 5  # ~1 s of samples, centred, so talking is judged over a moment
        smooth = np.stack([
            np.convolve(np.pad(m[:, j], k // 2, mode="edge"), np.ones(k) / k, mode="valid")
            for j in range(2)
        ], axis=1)
        voiced = voiced_at(video, np.asarray(pair_idx) / fps)
        pair_labels = np.full(len(pairs), UNKNOWN)
        for j, (ml, mr) in enumerate(smooth):
            if not voiced[j]:
                continue  # silence: keep whatever was decided before
            if ml > DOMINANCE * mr and ml > MIN_MOUTH_MOTION:
                pair_labels[j] = LEFT
            elif mr > DOMINANCE * ml and mr > MIN_MOUTH_MOTION:
                pair_labels[j] = RIGHT
            elif layout == "auto":
                pair_labels[j] = SPLIT
        pair_labels = _require_evidence(pair_labels, MIN_EVIDENCE)
        if turns:
            times = np.asarray(pair_idx) / fps
            sides = map_speakers_to_sides(turns, times, pair_labels)
            if sides:
                pair_labels = _audio_labels(turns, times, sides, pair_labels, layout)
                pair_labels = _require_evidence(pair_labels, MIN_EVIDENCE)
        default = SPLIT if layout == "auto" else (LEFT if m[:, 0].sum() >= m[:, 1].sum() else RIGHT)
        pair_labels = _fill_unknown(pair_labels, default)
        lookup = dict(zip(pair_idx, pair_labels))
        sample_labels = np.array([lookup.get(s, SINGLE) for s in sample_idx], dtype=int)

    # Each frame takes the label of the latest sample; a ~1.5 s majority vote and
    # a 2 s minimum hold keep the framing steady.
    if sample_idx:
        nearest = np.clip(np.searchsorted(sample_idx, frames, side="right") - 1, 0, None)
        labels = sample_labels[nearest]
        labels = _hold(_vote(labels, max(1, int(fps * 1.5)) | 1), int(fps * 2))
        # The vote and hold must not carry a framing over a shot change: within
        # each shot, re-derive from that shot's own samples where they disagree.
        for a, b in _segments(np.zeros(n, int), cuts):
            own = [sample_labels[j] for j, s_i in enumerate(sample_idx) if a <= s_i < b]
            if own and labels[a] not in own:
                labels[a:b] = np.where(np.isin(labels[a:b], own), labels[a:b],
                                       max(set(own), key=own.count))
    else:
        labels = np.full(n, SINGLE)
    segments = _segments(labels, cuts)

    # Where the single crop points: the main face, or the active speaker.
    centre = src_w / 2
    target = np.full(n, centre)
    if single_x:
        target = _interp_within(frames, single_idx, single_x, segments, np.interp(frames, single_idx, single_x))
    if pairs:
        p = np.asarray(pairs)
        left_x = _interp_within(frames, pair_idx, p[:, 0], segments, np.interp(frames, pair_idx, p[:, 0]))
        right_x = _interp_within(frames, pair_idx, p[:, 2], segments, np.interp(frames, pair_idx, p[:, 2]))
        target = np.where(labels == LEFT, left_x, np.where(labels == RIGHT, right_x, target))
    # The camera is smoothed within each run of one label and each shot, so a
    # change of speaker or of shot is a clean cut rather than a slow pan.
    cam = np.empty(n)
    for a, b in segments:
        cam[a:b] = _camera(target[a:b], fps, 0.06 * crop_w)
    cam = np.clip(cam, crop_w / 2, src_w - crop_w / 2)

    if pairs:
        dead = 0.06 * half_w
        lift = 0.1 * half_h  # put faces a little above the middle of each half
        tracks = []
        for k in range(4):
            raw = _interp_within(frames, pair_idx, p[:, k], segments, np.interp(frames, pair_idx, p[:, k]))
            out = np.empty(n)
            for a, b in segments:
                out[a:b] = _camera(raw[a:b], fps, dead)
            tracks.append(out)
        top_x, top_y, bot_x, bot_y = tracks
        top_y, bot_y = top_y + lift, bot_y + lift
    else:
        top_x = bot_x = cam
        top_y = bot_y = np.full(n, src_h / 2)
    clip_x = lambda a: np.clip(a, half_w / 2, src_w - half_w / 2)
    clip_y = lambda a: np.clip(a, half_h / 2, src_h - half_h / 2)
    return LayoutPlan(labels, cam, clip_x(top_x), clip_y(top_y), clip_x(bot_x), clip_y(bot_y),
                      half_w, half_h, sides, cuts)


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
