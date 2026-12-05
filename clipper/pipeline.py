"""The full run: source video -> transcript -> highlights -> rendered vertical clips."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

from . import ingest
from .config import ClipSettings
from .diarize import clip_turns, diarize, label_words
from .highlights import find_highlights
from .reframe import FaceDetector
from .render import render_clip
from .transcribe import transcribe, words_between

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]  # (stage message, overall fraction 0..1)


def resolve_names(found: dict[int, str], given: list[str]) -> dict[int, str]:
    """Names the user typed (in speaker order) win; Claude's fill the gaps."""
    names = dict(found)
    for k, name in enumerate(given):
        if name.strip():
            names[k] = " ".join(name.split())[:40]
    return names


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
        on_progress=lambda f: report("Transcribing", 0.05 + 0.4 * f),
    )

    turns = []
    if settings.diarize and segments:
        report("Identifying speakers", 0.45)
        try:
            turns = diarize(video, workdir, settings.num_speakers,
                            on_progress=lambda f: report("Identifying speakers", 0.45 + 0.08 * f))
            label_words(segments, turns)
        except Exception as exc:  # optional step: carry on without speaker labels
            log.warning("Speaker diarization failed, continuing without it: %s", exc)
            turns = []

    report("Finding the best moments with Claude", 0.54)
    selection = find_highlights(segments, info["duration"], settings)
    highlights = selection.clips
    names = resolve_names(selection.speaker_names, settings.speaker_names) if turns else {}
    if not highlights:
        raise RuntimeError("No clip-worthy moments were found.")

    detector = FaceDetector() if settings.reframe else None
    clips = []
    for i, h in enumerate(highlights, 1):
        report(f"Rendering clip {i} of {len(highlights)}", 0.6 + 0.4 * (i - 1) / len(highlights))
        words = words_between(segments, h.start, h.end)
        files = render_clip(video, h.start, h.end, words, workdir / "clips",
                            f"clip_{i:02d}", settings, detector,
                            clip_turns(turns, h.start, h.end) if turns else None, names)
        clips.append({
            **h.to_dict(),
            "duration": round(h.duration, 2),
            "transcript": " ".join(w.text for w in words),
            "speakers": len({w.speaker for w in words if w.speaker is not None}),
            "speaker_names": [names[s] for s in sorted({w.speaker for w in words
                                                        if w.speaker in names})],
            "layout": files.pop("layout"),
            "cuts": files.pop("cuts"),
            **{k: f"clips/{v}" if v else None for k, v in files.items()},
        })

    manifest = {
        "source": source,
        "duration": info["duration"],
        "created": time.time(),
        "settings": settings.to_dict(),
        "num_speakers": len({t.speaker for t in turns}),
        "speaker_names": {f"S{k + 1}": v for k, v in sorted(names.items())},
        "clips": sorted(clips, key=lambda c: c["score"], reverse=True),
    }
    (workdir / "clips.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    report("Done", 1.0)
    return manifest
