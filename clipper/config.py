"""Settings for a clipping run. Every field can be overridden from the CLI or the web UI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

DATA_DIR = Path(os.environ.get("CLIPPER_DATA_DIR", Path.cwd() / "data"))
MODELS_DIR = Path(os.environ.get("CLIPPER_MODELS_DIR", DATA_DIR / "models"))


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

    # Highlight selection with Claude.
    claude_model: str = os.environ.get("CLIPPER_CLAUDE_MODEL", "claude-opus-5-5")
    effort: str = "high"
    extra_instructions: str = ""  # e.g. "focus on the funny moments"

    # Output video.
    width: int = 1080
    height: int = 1920
    reframe: bool = True  # follow faces; False = plain center crop
    # "auto" splits the screen when two people are on camera and too far apart
    # for one crop; "single" never splits; "split" always does when two are found.
    layout: str = "auto"

    # Captions.
    captions: bool = True
    caption_font: str = "Inter Display"
    caption_size: int = 84
    caption_words_per_line: int = 3
    caption_color: str = "#FFFFFF"
    caption_highlight: str = "#FFE600"
    caption_uppercase: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ClipSettings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
