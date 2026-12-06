"""The full run: source video -> transcript -> highlights -> rendered vertical clips."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

from . import ingest
from .config import ClipSettings
from .diarize import Turn, clip_turns, diarize, label_words
from .highlights import find_highlights
from .reframe import FaceDetector
from .render import render_clip
from . import emphasis, media
from .transcribe import Segment, Word, transcribe, word_key, words_between
from .transcribe import load as load_transcript

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]  # (stage message, overall fraction 0..1)


def resolve_names(found: dict[int, str], given: list[str]) -> dict[int, str]:
    """Names the user typed (in speaker order) win; Claude's fill the gaps."""
    names = dict(found)
    for k, name in enumerate(given):
        if name.strip():
            names[k] = " ".join(name.split())[:40]
    return names


def _throttled(report: Progress, every: float = 0.5) -> Progress:
    """Pass on a progress update when the stage changes, or at most every `every` seconds."""
    last = {"msg": None, "t": 0.0, "frac": -1.0}

    def wrapped(msg: str, frac: float) -> None:
        now = time.monotonic()
        if msg != last["msg"] or frac >= 1.0 or (now - last["t"] >= every and frac > last["frac"]):
            last.update(msg=msg, t=now, frac=frac)
            report(msg, frac)
    return wrapped


def run(source: str, workdir: Path, settings: ClipSettings,
        on_progress: Progress | None = None) -> dict:
    """Process `source` into clips in `workdir`. Returns the manifest (also saved as clips.json)."""
    report = _throttled(on_progress or (lambda msg, frac: None))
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
    library = media.Library.load()
    clips = []
    for i, h in enumerate(highlights, 1):
        report(f"Rendering clip {i} of {len(highlights)}", 0.6 + 0.4 * (i - 1) / len(highlights))
        clips.append(_render_one(video, workdir, f"clip_{i:02d}", 0, h.start, h.end,
                                 h.to_dict(), segments, turns, names, settings, detector, library))

    manifest = {
        "source": source,
        "video": _relative(video, workdir),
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


# --- Rendering one clip, and re-rendering after an edit -----------------------

CORRECTIONS = "corrections.json"
MIN_CLIP, MAX_CLIP = 3.0, 180.0


def _relative(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def apply_corrections(segments: list[Segment], corrections: dict[str, str]) -> list[Segment]:
    """Copies of `segments` with corrected word text; an empty correction hides the word."""
    if not corrections:
        return segments
    out = []
    for seg in segments:
        words = []
        for w in seg.words:
            text = corrections.get(word_key(w.start), w.text)
            if text.strip():
                words.append(Word(w.start, w.end, text.strip(), w.speaker))
        out.append(Segment(seg.start, seg.end, " ".join(w.text for w in words), words))
    return out


def _render_one(video: Path, workdir: Path, clip_id: str, version: int, start: float, end: float,
                meta: dict, segments: list[Segment], turns: list, names: dict[int, str],
                settings: ClipSettings, detector, library: media.Library | None = None) -> dict:
    """Render one clip and return its manifest entry."""
    library = library or media.Library.load()
    words = words_between(segments, start, end)
    name = clip_id if version == 0 else f"{clip_id}.v{version}"
    marks = emphasis.marks_for_clip(words, meta, end - start)
    shots = _shots(meta, marks, words, start, end, settings, library)
    track = _track(meta, settings, library, f"{video.name}/{clip_id}")
    files = render_clip(video, start, end, words, workdir / "clips", name, settings, detector,
                        clip_turns(turns, start, end) if turns else None, names, marks,
                        shots, track.path if track else None)
    speakers = sorted({w.speaker for w in words if w.speaker is not None})
    return {
        **meta,
        "id": clip_id,
        "version": version,
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(end - start, 2),
        "transcript": " ".join(w.text for w in words),
        "speakers": len(speakers),
        "speaker_names": [names[s] for s in speakers if s in names],
        "marks": [m.to_dict() for m in marks],
        "broll_shots": [sh.to_dict(library.root / "broll") for sh in shots],
        "music": track.path.relative_to(library.root / "music").as_posix() if track else None,
        "layout": files.pop("layout"),
        "cuts": files.pop("cuts"),
        **{k: f"clips/{v}" if v else None for k, v in files.items()},
    }


def _shots(meta: dict, marks: list, words: list[Word], start: float, end: float,
           settings: ClipSettings, library: media.Library) -> list[media.Shot]:
    """B-roll for a clip: Claude's cues, or else keywords that the library has footage for."""
    wanted = meta["broll_on"] if meta.get("broll_on") is not None else settings.broll
    if not wanted or not library.broll and not _pexels():
        return []
    cues = meta.get("broll") or media.cues_from_marks(
        marks, {word_key(w.start): w for w in words}, library)
    return media.plan_shots(cues, start, end, library)


def _pexels() -> bool:
    import os
    return bool(os.environ.get("PEXELS_API_KEY"))


def _track(meta: dict, settings: ClipSettings, library: media.Library, seed: str):
    """The music bed for a clip: the clip's choice, the project's track, or one for its mood."""
    choice = meta.get("music_choice")
    if choice == "none":
        return None
    if choice:
        return library.track(choice)
    if not settings.music:
        return None
    if settings.music_track:
        return library.track(settings.music_track)
    mood = settings.music_mood or meta.get("music_mood") or None
    if mood == "none":
        return None
    return library.pick_music(mood, seed)


def load_manifest(workdir: Path) -> dict:
    return json.loads((workdir / "clips.json").read_text())


def _save_manifest(workdir: Path, manifest: dict) -> None:
    tmp = workdir / "clips.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    tmp.replace(workdir / "clips.json")


def clip_id_of(clip: dict) -> str:
    """Manifests from before editing existed have no id: derive it from the file name."""
    return clip.get("id") or Path(clip["video"]).name.split(".")[0]


def find_clip(manifest: dict, clip_id: str) -> dict:
    for clip in manifest["clips"]:
        if clip_id_of(clip) == clip_id:
            return clip
    raise KeyError(clip_id)


def source_video(workdir: Path, manifest: dict) -> Path:
    if manifest.get("video"):
        path = Path(manifest["video"])
        return path if path.is_absolute() else workdir / path
    for pattern in ("source.*", "upload.*"):  # manifests from before "video" was recorded
        found = sorted(workdir.glob(pattern))
        if found:
            return found[0]
    return Path(manifest["source"])


def load_corrections(workdir: Path) -> dict[str, str]:
    path = workdir / CORRECTIONS
    return json.loads(path.read_text()) if path.exists() else {}


def _speech(workdir: Path, manifest: dict) -> tuple[list[Segment], list]:
    """The transcript with speaker labels and the user's corrections, and the speaker turns."""
    segments = load_transcript(workdir / "transcript.json")
    turns = []
    if (workdir / "diarization.json").exists():
        turns = [Turn(**t) for t in json.loads((workdir / "diarization.json").read_text())]
        label_words(segments, turns)
    return apply_corrections(segments, load_corrections(workdir)), turns


def editor_data(workdir: Path, clip_id: str, pad: float = 60.0) -> dict:
    """What the clip editor shows: the clip, and the transcript around it."""
    manifest = load_manifest(workdir)
    clip = find_clip(manifest, clip_id)
    raw = load_transcript(workdir / "transcript.json")
    corrections = load_corrections(workdir)
    turns = []
    if (workdir / "diarization.json").exists():
        turns = [Turn(**t) for t in json.loads((workdir / "diarization.json").read_text())]
        label_words(raw, turns)
    lo, hi = clip["start"] - pad, clip["end"] + pad
    words = [
        {"key": word_key(w.start), "start": w.start, "end": w.end, "speaker": w.speaker,
         "original": w.text, "text": corrections.get(word_key(w.start), w.text)}
        for seg in raw for w in seg.words if w.end > lo and w.start < hi
    ]
    return {
        "clip": clip,
        "video": _relative(source_video(workdir, manifest), workdir),
        "duration": manifest["duration"],
        "words": words,
        "speaker_names": manifest.get("speaker_names", {}),
    }


def rerender(workdir: Path, clip_id: str, start: float, end: float, *, title: str | None = None,
             caption_style: str | None = None, layout: str | None = None,
             corrections: dict[str, str] | None = None,
             marks: list[dict] | None = None, broll: str | None = None,
             music: str | None = None) -> dict:
    """Re-render one clip after an edit and update the manifest. Returns the new clip entry.

    Corrections are saved for the whole video, so they also apply to clips
    rendered later. caption_style and layout override the project's settings
    for this clip only ("" goes back to the project's). `marks`
    ([{"key", "emoji"}]) replaces the clip's emphasised words and emoji;
    without it they are worked out again for the new range, unless they were
    edited by hand before. `broll` ("on", "off", or "" for the project's
    setting) turns B-roll on or off for this clip;
    `music` picks its bed: a track under library/music, "none", or "" for
    the automatic choice.
    """
    manifest = load_manifest(workdir)
    clip = find_clip(manifest, clip_id)
    duration = manifest["duration"]
    start, end = max(0.0, float(start)), min(duration, float(end))
    if not MIN_CLIP <= end - start <= MAX_CLIP:
        raise ValueError(f"A clip must be between {MIN_CLIP:.0f} and {MAX_CLIP:.0f} seconds long")

    if corrections:
        saved = load_corrections(workdir)
        saved.update(corrections)
        (workdir / CORRECTIONS).write_text(json.dumps(saved, indent=2, ensure_ascii=False))

    settings = ClipSettings.from_dict(manifest["settings"])
    if caption_style is not None:
        clip["caption_style"] = caption_style or None
    if layout is not None:
        clip["layout_mode"] = layout or None
    if clip.get("caption_style"):
        settings.caption_style = clip["caption_style"]
    if clip.get("layout_mode"):
        settings.layout = clip["layout_mode"]

    segments, turns = _speech(workdir, manifest)
    names = {int(k[1:]) - 1: v for k, v in manifest.get("speaker_names", {}).items()}
    keep = ("title", "hook", "score", "reason", "hashtags", "emphasis", "broll", "music_mood",
            "caption_style", "layout_mode", "broll_on", "music_choice")
    meta = {k: clip[k] for k in keep if k in clip}
    if marks is not None:
        meta["marks"] = [{"key": m["key"], "emoji": m.get("emoji", "")} for m in marks]
        meta["marks_edited"] = True
    elif clip.get("marks_edited"):
        meta["marks"], meta["marks_edited"] = clip.get("marks", []), True
    if broll is not None:
        meta["broll_on"] = {"on": True, "off": False}.get(broll)
    if music is not None:
        meta["music_choice"] = music or None
    if title is not None and title.strip():
        meta["title"] = " ".join(title.split())[:100]
    meta["edited"] = True
    old_files = [clip.get(k) for k in ("video", "thumbnail", "subtitles")]
    version = clip.get("version", 0) + 1
    detector = FaceDetector() if settings.reframe else None
    new = _render_one(source_video(workdir, manifest), workdir, clip_id, version, start, end,
                      meta, segments, turns, names, settings, detector)

    # Re-read in case another edit finished meanwhile, then swap this clip in.
    manifest = load_manifest(workdir)
    manifest["clips"] = [new if clip_id_of(c) == clip_id else c for c in manifest["clips"]]
    _save_manifest(workdir, manifest)
    for rel in old_files:  # new files have new names, so nothing half-written is ever served
        if rel and rel not in (new.get("video"), new.get("thumbnail"), new.get("subtitles")):
            (workdir / rel).unlink(missing_ok=True)
    return new
