"""Word-by-word animated captions, written as an ASS subtitle file for ffmpeg to burn in."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .config import SPEAKER_COLORS, ClipSettings
from .transcribe import Word


def _ass_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


def _ts(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def chunk_words(words: list[Word], max_words: int) -> list[list[Word]]:
    """Group words into short caption lines, breaking on punctuation, pauses and speaker changes."""
    chunks: list[list[Word]] = []
    current: list[Word] = []
    for i, w in enumerate(words):
        current.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        ends_sentence = w.text.endswith((".", "?", "!", ","))
        long_pause = nxt is not None and nxt.start - w.end > 0.6
        new_speaker = nxt is not None and nxt.speaker != w.speaker
        if len(current) >= max_words or ends_sentence or long_pause or new_speaker or nxt is None:
            chunks.append(current)
            current = []
    return chunks


def speaker_palette(settings: ClipSettings) -> list[str]:
    """Highlight colours by speaker number: speaker 1 gets caption_highlight."""
    first = settings.caption_highlight.upper()
    return [first, *(c for c in SPEAKER_COLORS if c.upper() != first)]


def build_ass(words: list[Word], clip_start: float, clip_end: float,
              settings: ClipSettings,
              split_at: Callable[[float], bool] | None = None,
              names: dict[int, str] | None = None,
              speaker_half: dict[int, str] | None = None) -> str:
    """Return ASS subtitle text for the words of one clip (times relative to clip_start).

    `split_at(t)` says whether the frame is split-screen at time t; captions then
    sit on the seam between the two speakers instead of in the lower third.
    `names` maps speaker numbers to names: a name tag appears when that speaker
    starts talking. `speaker_half` ("top"/"bottom") puts the tag in the speaker's
    half of a split screen.
    """
    w, h = settings.width, settings.height
    base = _ass_color(settings.caption_color)
    hi = _ass_color(settings.caption_highlight)
    margin_v = int(h * 0.28)  # captions sit in the lower third, clear of platform UI
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{settings.caption_font},{settings.caption_size},{base},{base},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,{margin_v},1
Style: Name,{settings.caption_font},{int(settings.caption_size * 0.6)},&H00141414,&H00141414,{hi},&H00000000,-1,0,0,0,100,100,1,0,3,14,0,2,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    clip_words = [
        Word(max(wd.start, clip_start) - clip_start, min(wd.end, clip_end) - clip_start, wd.text,
             wd.speaker)
        for wd in words if wd.end > clip_start and wd.start < clip_end
    ]
    palette = [_ass_color(c) for c in speaker_palette(settings)]
    events: list[str] = []
    chunks = chunk_words(clip_words, settings.caption_words_per_line)
    for ci, chunk in enumerate(chunks):
        next_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else None
        chunk_end = chunk[-1].end
        if next_start is not None and next_start - chunk_end < 0.5:
            chunk_end = next_start  # no flicker between lines that follow each other
        line_hi = hi
        if settings.speaker_colors and chunk[0].speaker is not None:
            line_hi = palette[chunk[0].speaker % len(palette)]
        for wi, word in enumerate(chunk):
            start = word.start
            end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
            if end <= start:
                continue
            parts = []
            for wj, other in enumerate(chunk):
                text = _escape(other.text.upper() if settings.caption_uppercase else other.text)
                if wj == wi:
                    parts.append(f"{{\\c{line_hi}\\fscx110\\fscy110}}{text}{{\\c{base}\\fscx100\\fscy100}}")
                else:
                    parts.append(text)
            pop = "{\\t(0,80,\\fscx104\\fscy104)\\t(80,160,\\fscx100\\fscy100)}" if wi == 0 else ""
            pos = f"{{\\an5\\pos({w // 2},{h // 2})}}" if split_at and split_at(start) else ""
            events.append(
                f"Dialogue: 0,{_ts(start)},{_ts(end)},Caption,,0,0,0,,{pos}{pop}{' '.join(parts)}"
            )
    if settings.show_names and names:
        events += _name_tags(chunks, names, speaker_half or {}, split_at, palette, hi,
                             clip_end - clip_start, margin_v, settings)
    return header + "\n".join(events) + "\n"


def _name_tags(chunks: list[list[Word]], names: dict[int, str], speaker_half: dict[int, str],
               split_at, palette: list[str], hi: str, duration: float, margin_v: int,
               settings: ClipSettings) -> list[str]:
    """A name tag for name_seconds whenever a named speaker starts talking."""
    w, h, size = settings.width, settings.height, settings.caption_size
    tags = []
    prev = None
    starts = [c[0].start for c in chunks]
    for ci, chunk in enumerate(chunks):
        spk = chunk[0].speaker
        if spk is None or spk == prev:
            continue
        prev = spk
        name = names.get(spk)
        if not name:
            continue
        start = chunk[0].start
        # Until the tag times out, the next speaker starts, or the clip ends.
        nxt = next((starts[k] for k in range(ci + 1, len(chunks)) if chunks[k][0].speaker != spk),
                   duration)
        end = min(start + settings.name_seconds, nxt, duration)
        if end - start < 0.4:
            continue
        split = bool(split_at and split_at(start))
        half = speaker_half.get(spk) if split else None
        if half == "top":
            pos = f"\\an8\\pos({w // 2},{int(h * 0.06)})"
        elif half == "bottom":
            pos = f"\\an2\\pos({w // 2},{int(h * 0.90)})"
        elif split:  # above the captions on the seam
            pos = f"\\an2\\pos({w // 2},{h // 2 - int(size * 0.9)})"
        else:        # just above the captions in the lower third
            pos = f"\\an2\\pos({w // 2},{h - margin_v - int(size * 1.4)})"
        box = palette[spk % len(palette)] if settings.speaker_colors else hi
        tags.append(f"Dialogue: 1,{_ts(start)},{_ts(end)},Name,,0,0,0,,"
                    f"{{{pos}\\3c{box}\\fad(150,200)}}{_escape(name)}")
    return tags


def write_ass(path: Path, words: list[Word], clip_start: float, clip_end: float,
              settings: ClipSettings,
              split_at: Callable[[float], bool] | None = None,
              names: dict[int, str] | None = None,
              speaker_half: dict[int, str] | None = None) -> Path:
    path.write_text(build_ass(words, clip_start, clip_end, settings, split_at, names, speaker_half),
                    encoding="utf-8")
    return path
