"""Settings for a clipping run. Every field can be overridden from the CLI or the web UI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

DATA_DIR = Path(os.environ.get("CLIPPER_DATA_DIR", Path.cwd() / "data"))
MODELS_DIR = Path(os.environ.get("CLIPPER_MODELS_DIR", DATA_DIR / "models"))
LAYOUTS = ("auto", "speaker", "split", "single")
SPEAKER_COLORS = ("#3DD5FF", "#FF5FA2", "#7CFF6B", "#FF9F1C", "#B98CFF")


@dataclass
class ClipSettings:
    # How many clips to ask for, and how long each may be (seconds).
    num_clips: int = 5
    min_duration: float = 20.0
    max_duration: float = 60.0

    # Speech-to-text (faster-whisper). "small" is a good CPU default; use
    # "medium" or "large-v3" on a GPU for better accuracy.
    whisper_model: str = os.environ.get("CLIPPER_WHISPER_MODEL", "small")
    language: str | None = None  # None = auto-detect

    # Speaker diarization (who speaks when). Labels the transcript for Claude
    # and helps the framing follow the active speaker.
    diarize: bool = True
    num_speakers: int | None = None  # None = work it out

    # Highlight selection with Claude.
    claude_model: str = os.environ.get("CLIPPER_CLAUDE_MODEL", "claude-opus-5-5")
    effort: str = "high"
    extra_instructions: str = ""  # e.g. "focus on the funny moments"

    # Output video.
    width: int = 1080
    height: int = 1920
    reframe: bool = True  # follow faces; False = plain center crop
    # With two people on camera, too far apart for one crop:
    #   "auto"    cut to whoever is talking; split screen when both talk or unclear
    #   "speaker" always cut to the active speaker, never split
    #   "split"   always split screen
    #   "single"  follow the most prominent face, no speaker detection
    layout: str = "auto"

    # Captions. caption_style names a preset (see styles.py: bold, marker,
    # karaoke, minimal, neon, word); the options below override it when set,
    # and None means "as the preset says".
    captions: bool = True
    caption_style: str = "bold"
    caption_font: str | None = None
    caption_size: int | None = None
    caption_words_per_line: int | None = None
    caption_color: str | None = None
    caption_highlight: str | None = None
    caption_uppercase: bool | None = None
    # Colour the emphasised word by speaker when diarization found several:
    # speaker 1 uses the style's highlight, the others take SPEAKER_COLORS in turn.
    speaker_colors: bool = True
    # Keyword emphasis: the words that carry each clip (chosen by Claude, or by a
    # built-in word list) stay in the style's keyword colour and a little larger.
    # Emoji: some keywords also get an emoji that pops up above the captions.
    keywords: bool = True
    emojis: bool = True
    caption_keyword: str | None = None  # keyword colour; None = the style's

    # B-roll: full-screen cutaways from the media library (and Pexels when
    # PEXELS_API_KEY is set) while the speaker describes something visual.
    broll: bool = True
    # Music bed: a library track chosen by mood, ducked under the voice.
    music: bool = True
    music_volume: float = 0.18          # level of the bed before ducking (1.0 = as recorded)
    music_mood: str | None = None       # force a mood for every clip; None = Claude's pick
    music_track: str | None = None      # force one track (path under library/music)

    # Name tags shown when a speaker starts talking. Names come from
    # speaker_names (in speaker order; "" = let Claude find it) or, where the
    # video makes them clear, from Claude.
    show_names: bool = True
    speaker_names: list[str] = field(default_factory=list)
    name_seconds: float = 2.5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClipSettings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
