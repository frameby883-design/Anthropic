"""Rendering one finished clip: cut, reframe to vertical, burn captions, encode."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2

from .captions import write_ass
from .config import ClipSettings
from .ingest import probe
from .reframe import FaceDetector, crop_geometry, track_centres
from .transcribe import Word


def cut(source: Path, start: float, end: float, out: Path) -> Path:
    """Frame-accurate cut (re-encoded, so it starts exactly at `start`)."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(source),
         "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "16", "-c:a", "aac", "-b:a", "192k", str(out)],
        check=True,
    )
    return out


def render_clip(source: Path, start: float, end: float, words: list[Word],
                out_dir: Path, name: str, settings: ClipSettings,
                detector: FaceDetector | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    segment = cut(source, start, end, out_dir / f"{name}.segment.mp4")
    info = probe(segment)
    src_w, src_h, fps = info["width"], info["height"], info["fps"]
    crop_w, crop_h = crop_geometry(src_w, src_h, settings.width, settings.height)

    if settings.reframe and crop_w < src_w:
        centres = track_centres(segment, fps, src_w, crop_w, detector or FaceDetector())
    else:
        centres = None

    ass_name = f"{name}.ass"
    if settings.captions:
        write_ass(out_dir / ass_name, words, start, end, settings)

    out_name = f"{name}.mp4"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{settings.width}x{settings.height}", "-r", f"{fps:.5f}", "-i", "-",
        "-i", segment.name,
        "-map", "0:v", "-map", "1:a?",
    ]
    if settings.captions:
        cmd += ["-vf", f"ass={ass_name}"]
    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_name,
    ]
    # Run from out_dir so the subtitle path needs no escaping for the ass filter.
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=out_dir)
    cap = cv2.VideoCapture(str(segment))
    y0 = (src_h - crop_h) // 2
    k = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if centres is not None:
                cx = centres[min(k, len(centres) - 1)]
                x0 = int(round(cx - crop_w / 2))
            else:
                x0 = (src_w - crop_w) // 2
            x0 = max(0, min(src_w - crop_w, x0))
            crop = frame[y0:y0 + crop_h, x0:x0 + crop_w]
            crop = cv2.resize(crop, (settings.width, settings.height),
                              interpolation=cv2.INTER_LANCZOS4 if crop_w < settings.width else cv2.INTER_AREA)
            proc.stdin.write(crop.tobytes())
            k += 1
    finally:
        cap.release()
        proc.stdin.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed while encoding {out_name}")

    thumb = out_dir / f"{name}.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(out_dir / out_name),
         "-frames:v", "1", "-vf", "scale=360:-2", str(thumb)],
        check=False,
    )
    segment.unlink(missing_ok=True)
    return {"video": out_name, "thumbnail": thumb.name if thumb.exists() else None,
            "subtitles": ass_name if settings.captions else None}
