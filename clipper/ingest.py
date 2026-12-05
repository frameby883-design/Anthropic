"""Getting the source video: a local file or a URL (via yt-dlp), plus ffprobe helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def fetch(source: str, workdir: Path) -> Path:
    """Return a local path to the source video, downloading it if it is a URL."""
    workdir.mkdir(parents=True, exist_ok=True)
    if not is_url(source):
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    import yt_dlp

    opts = {
        "outtmpl": str(workdir / "source.%(ext)s"),
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        path = Path(ydl.prepare_filename(info))
    mp4 = path.with_suffix(".mp4")
    return mp4 if mp4.exists() else path


def probe(path: Path) -> dict:
    """Width, height, fps and duration of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps if 1 <= fps <= 120 else 30.0,
        "duration": float(data["format"]["duration"]),
    }


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found on PATH; install ffmpeg first")
