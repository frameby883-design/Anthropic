"""The full run: source video -> transcript -> highlights -> rendered vertical clips."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from . import ingest
from .config import ClipSettings
from .highlights import find_highlights
from .reframe import FaceDetector
from .render import render_clip
from .transcribe import transcribe, words_between

Progress = Callable[[str, float], None]  # (stage message, overall fraction 0..1)


def run(source: str, workdir: Path, settings: ClipSettings,
        on_progress: Progress | None = None) -> dict:
    """Process `source` into clips in `workdir`. Returns the manifest (also saved as clips.json)."""
    report = on_progress or (lambda msg, frac: None)
    ingest.require_ffmpeg()
    workdir.mkdir(parents=True, exist_ok=True)

    report("Fetching video", 0.02)
    video = ingest.fetch(source, workdir)
    info = ingest.probe(video)

    report("Transcribing", 0.05)
    segments = transcribe(
        video, workdir, settings.whisper_model, settings.language,
        on_progress=lambda f: report("Transcribing", 0.05 + 0.45 * f),
    )

    report("Finding the best moments with Claude", 0.5)
    highlights = find_highlights(segments, info["duration"], settings)
    if not highlights:
        raise RuntimeError("No clip-worthy moments were found.")

    detector = FaceDetector() if settings.reframe else None
    clips = []
    for i, h in enumerate(highlights, 1):
        report(f"Rendering clip {i} of {len(highlights)}", 0.6 + 0.4 * (i - 1) / len(highlights))
        words = words_between(segments, h.start, h.end)
        files = render_clip(video, h.start, h.end, words, workdir / "clips",
                            f"clip_{i:02d}", settings, detector)
        clips.append({
            **h.to_dict(),
            "duration": round(h.duration, 2),
            "transcript": " ".join(w.text for w in words),
            "layout": files.pop("layout"),
            "cuts": files.pop("cuts"),
            **{k: f"clips/{v}" if v else None for k, v in files.items()},
        })

    manifest = {
        "source": source,
        "duration": info["duration"],
        "created": time.time(),
        "settings": settings.to_dict(),
        "clips": sorted(clips, key=lambda c: c["score"], reverse=True),
    }
    (workdir / "clips.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    report("Done", 1.0)
    return manifest
