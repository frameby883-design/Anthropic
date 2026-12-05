"""Rendering one finished clip: cut, reframe to vertical, burn captions, encode."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import emphasis, media
from .captions import emoji_anchor, write_ass
from .config import ClipSettings
from .ingest import probe
from .reframe import LEFT, SPLIT, FaceDetector, LayoutPlan, crop_geometry, plan_layout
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
                detector: FaceDetector | None = None, turns: list | None = None,
                names: dict[int, str] | None = None,
                marks: list | None = None, shots: list | None = None,
                music: Path | None = None) -> dict:
    """Render one clip.

    `turns` are diarized speaker turns relative to `start`; `names` maps speaker
    numbers to names for on-screen name tags; `marks` (emphasis.Mark) are the
    emphasised keywords, some with an emoji; `shots` (media.Shot) are B-roll
    cutaways; `music` is a track to mix under the voice.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    segment = cut(source, start, end, out_dir / f"{name}.segment.mp4")
    info = probe(segment)
    src_w, src_h, fps = info["width"], info["height"], info["fps"]
    crop_w, crop_h = crop_geometry(src_w, src_h, settings.width, settings.height)

    plan: LayoutPlan | None = None
    if settings.reframe and crop_w < src_w:
        plan = plan_layout(segment, fps, src_w, src_h, crop_w, settings.width, settings.height,
                           detector or FaceDetector(), settings.layout, turns)

    broll = media.BrollCompositor(shots, settings.width, settings.height) if shots else None
    split_at = plan.split_at(fps) if plan is not None else None
    if split_at is not None and broll is not None:  # captions leave the seam during a cutaway
        plain_split = split_at
        split_at = lambda t: plain_split(t) and not broll.active(t)  # noqa: E731

    ass_name = f"{name}.ass"
    if settings.captions:
        halves = {}
        if plan is not None:
            halves = {spk: "top" if side == LEFT else "bottom"
                      for spk, side in plan.speaker_sides.items()}
        keywords = {m.key for m in marks or []} if settings.keywords else None
        write_ass(out_dir / ass_name, words, start, end, settings, split_at, names, halves, keywords)
    cues = _emoji_cues(marks or [], start, end, settings, split_at)

    out_name = f"{name}.mp4"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{settings.width}x{settings.height}", "-r", f"{fps:.5f}", "-i", "-",
        "-i", segment.name,
    ]
    graph = [f"[0:v]ass={ass_name}[vout]"] if settings.captions else []
    vmap = "[vout]" if settings.captions else "0:v"
    amap = "1:a?"
    if music is not None:
        cmd += ["-stream_loop", "-1", "-i", str(Path(music).resolve())]
        graph.append(media.music_filter(end - start, settings.music_volume, _has_audio(segment)))
        amap = "[aout]"
    if graph:
        cmd += ["-filter_complex", ";".join(graph)]
    cmd += ["-map", vmap, "-map", amap]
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
            if plan is not None:
                j = min(k, len(plan.cam) - 1)
                if plan.labels[j] == SPLIT:
                    out = _split_frame(frame, plan, j, settings.width, settings.height)
                else:
                    out = _window(frame, plan.cam[j], src_h / 2, crop_w, crop_h,
                                  settings.width, settings.height)
            else:
                out = _window(frame, src_w / 2, y0 + crop_h / 2, crop_w, crop_h,
                              settings.width, settings.height)
            if broll is not None:
                out = broll.apply(out, k / fps)
            if cues:
                emphasis.draw_emoji(out, cues, k / fps)
            proc.stdin.write(out.tobytes())
            k += 1
    finally:
        cap.release()
        if broll is not None:
            broll.close()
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
            "subtitles": ass_name if settings.captions else None,
            "layout": plan.kind if plan is not None else "single",
            "cuts": plan.speaker_cuts if plan is not None else 0}


def _has_audio(path: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(out.stdout.strip())


def _emoji_cues(marks: list, start: float, end: float, settings: ClipSettings,
                split_at) -> list[emphasis.EmojiCue]:
    """When and where each emoji shows, in clip time."""
    if not (settings.captions and settings.emojis and marks and emphasis.available()):
        return []
    timed = sorted((float(m.key) - start, m.emoji) for m in marks if m.emoji)
    cues = []
    for i, (t, e) in enumerate(timed):
        t = max(0.0, t)
        nxt = timed[i + 1][0] if i + 1 < len(timed) else end - start
        stop = min(t + emphasis.EMOJI_SECONDS, nxt - 0.05, end - start)
        if stop - t < 0.4 or emphasis.emoji_image(e, 64) is None:
            continue
        cx, bottom, size = emoji_anchor(settings, bool(split_at and split_at(t)))
        cues.append(emphasis.EmojiCue(t, stop, e, cx, bottom, size))
    return cues


def _window(frame, cx: float, cy: float, w: int, h: int, out_w: int, out_h: int):
    """Crop a w x h window centred near (cx, cy), kept inside the frame, scaled to out_w x out_h."""
    fh, fw = frame.shape[:2]
    x0 = max(0, min(fw - w, int(round(cx - w / 2))))
    y0 = max(0, min(fh - h, int(round(cy - h / 2))))
    crop = frame[y0:y0 + h, x0:x0 + w]
    interp = cv2.INTER_LANCZOS4 if w < out_w else cv2.INTER_AREA
    return cv2.resize(crop, (out_w, out_h), interpolation=interp)


def _split_frame(frame, plan: LayoutPlan, j: int, out_w: int, out_h: int):
    """Two speakers stacked: the left-hand one on top, the right-hand one below."""
    half = out_h // 2
    top = _window(frame, plan.top_x[j], plan.top_y[j], plan.half_w, plan.half_h, out_w, half)
    bottom = _window(frame, plan.bot_x[j], plan.bot_y[j], plan.half_w, plan.half_h,
                     out_w, out_h - half)
    stacked = np.vstack([top, bottom])
    seam = max(4, out_h // 240)
    stacked[half - seam // 2: half + (seam + 1) // 2] = 0  # thin dark divider
    return stacked
