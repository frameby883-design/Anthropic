"""Command line: `python -m clipper VIDEO_OR_URL [options]` or `python -m clipper serve`."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from .config import DATA_DIR, LAYOUTS, ClipSettings
from .media import MOODS
from .styles import PRESETS


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "serve":
        return serve(argv[1:])
    if argv and argv[0] == "publish-due":
        return publish_due(argv[1:])

    d = ClipSettings()
    p = argparse.ArgumentParser(prog="clipper", description="Turn a long video into short vertical clips.")
    p.add_argument("source", help="Path to a video file, or a URL (YouTube etc.)")
    p.add_argument("-o", "--out", type=Path, help="Output folder (default: data/jobs/<hash>)")
    p.add_argument("-n", "--num-clips", type=int, default=d.num_clips)
    p.add_argument("--min", dest="min_duration", type=float, default=d.min_duration, help="Min clip length (s)")
    p.add_argument("--max", dest="max_duration", type=float, default=d.max_duration, help="Max clip length (s)")
    p.add_argument("--whisper-model", default=d.whisper_model, help="tiny, base, small, medium, large-v3")
    p.add_argument("--language", default=None, help="Spoken language code, e.g. en (default: detect)")
    p.add_argument("--speakers", dest="num_speakers", type=int, default=None,
                   help="Number of people talking, if known (default: work it out)")
    p.add_argument("--no-diarize", action="store_true", help="Skip speaker diarization")
    p.add_argument("--names", default="",
                   help='Speaker names in order of first appearance, e.g. "Dana Reyes,Sam" '
                        "(leave one empty, as in \",Sam\", to let Claude find it)")
    p.add_argument("--no-names", action="store_true", help="Don't show speaker name tags")
    p.add_argument("--prompt", dest="extra_instructions", default="", help="Extra direction for picking clips")
    p.add_argument("--no-reframe", action="store_true", help="Centre crop instead of following faces")
    p.add_argument("--layout", choices=LAYOUTS, default=d.layout,
                   help="auto: cut to the active speaker, split when both talk (default); "
                        "speaker: never split; split: always split; single: no speaker detection")
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--style", dest="caption_style", choices=list(PRESETS), default=d.caption_style,
                   help="Caption style preset: " + "; ".join(f"{k}: {v.label.split(': ', 1)[1]}"
                                                             for k, v in PRESETS.items()))
    p.add_argument("--font", dest="caption_font", default=None, help="Caption font (default: the style's)")
    p.add_argument("--highlight", dest="caption_highlight", default=None,
                   help="Active-word colour (speaker 1's colour when several speakers talk)")
    p.add_argument("--no-speaker-colors", action="store_true",
                   help="Use one highlight colour for everyone instead of one per speaker")
    p.add_argument("--no-keywords", action="store_true", help="Don't emphasise keywords in the captions")
    p.add_argument("--no-emoji", action="store_true", help="Don't add emoji above the captions")
    p.add_argument("--no-broll", action="store_true", help="Don't add B-roll cutaways")
    p.add_argument("--no-music", action="store_true", help="Don't add a music bed")
    p.add_argument("--music-mood", choices=[*MOODS, "none"], default=None,
                   help="Mood of the music bed for every clip (default: Claude picks per clip)")
    p.add_argument("--music-track", default=None,
                   help="Use this track (path under the library's music folder) for every clip")
    p.add_argument("--music-volume", type=float, default=d.music_volume,
                   help="Level of the music bed before ducking, 0-1 (default %(default)s)")
    p.add_argument("--keyword-color", dest="caption_keyword", default=None,
                   help="Colour of emphasised keywords (default: the style's)")
    a = p.parse_args(argv)

    settings = ClipSettings(
        num_clips=a.num_clips, min_duration=a.min_duration, max_duration=a.max_duration,
        whisper_model=a.whisper_model, language=a.language, extra_instructions=a.extra_instructions,
        diarize=not a.no_diarize, num_speakers=a.num_speakers,
        reframe=not a.no_reframe, layout=a.layout, captions=not a.no_captions,
        caption_style=a.caption_style, caption_font=a.caption_font,
        caption_highlight=a.caption_highlight,
        speaker_colors=not a.no_speaker_colors,
        broll=not a.no_broll, music=not a.no_music, music_mood=a.music_mood,
        music_track=a.music_track, music_volume=a.music_volume,
        keywords=not a.no_keywords, emojis=not a.no_emoji, caption_keyword=a.caption_keyword,
        show_names=not a.no_names, speaker_names=[n.strip() for n in a.names.split(",")] if a.names else [],
    )
    out = a.out or DATA_DIR / "jobs" / hashlib.sha1(a.source.encode()).hexdigest()[:12]

    from .pipeline import run

    def progress(msg: str, frac: float) -> None:
        print(f"\r[{frac * 100:5.1f}%] {msg:<45}", end="", flush=True)

    manifest = run(a.source, out, settings, progress)
    print()
    for c in manifest["clips"]:
        print(f"  {c['score']:>3}  {c['duration']:5.1f}s  [{c['layout']}]  {c['title']}\n       {out / c['video']}")
    return 0


def publish_due(argv: list[str]) -> int:
    """Publish scheduled posts that are due (for cron, when the web server isn't running)."""
    argparse.ArgumentParser(prog="clipper publish-due", description=publish_due.__doc__).parse_args(argv)
    from . import publish
    posts = publish.run_due(DATA_DIR / "jobs")
    for p in posts:
        print(f"  {p['status']:<10} {p['platform']:<9} {p['label']}  {p.get('url') or p.get('error') or ''}")
    if not posts:
        print("Nothing is due.")
    return 1 if any(p["status"] == "failed" for p in posts) else 0


def serve(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="clipper serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    import uvicorn
    uvicorn.run("clipper.server:app", host=a.host, port=a.port)
    return 0
