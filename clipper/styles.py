"""Caption style presets.

A preset sets every caption choice at once; any caption option set explicitly
in ClipSettings (font, size, colours, case, words per line) overrides it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CaptionStyle:
    label: str              # shown in the web app
    font: str
    size: int
    color: str              # text colour
    highlight: str          # emphasis colour (speaker 1's when colouring by speaker)
    uppercase: bool
    words_per_line: int
    outline: float = 6      # outline width in pixels
    outline_color: str = "#000000"
    shadow: float = 3
    # How the word being spoken stands out:
    #   "color"   - it turns the highlight colour
    #   "marker"  - dark text on a block of the highlight colour
    #   "karaoke" - words light up as they are spoken; upcoming ones are dimmed
    #   "none"    - no emphasis
    mode: str = "color"
    active_scale: int = 110  # % size of the spoken word
    pop: bool = True         # each new line pops in
    glow: int = 0            # blur radius of a glow in the highlight colour; 0 = none
    dim: str = "#8A8F99"     # colour of upcoming words in karaoke mode
    position: float = 0.28   # distance from the bottom, as a fraction of the height
    keyword: str = "#3DFF6E" # colour of emphasised keywords (they stay coloured and larger)


PRESETS: dict[str, CaptionStyle] = {
    "bold": CaptionStyle(
        "Bold: big uppercase, spoken word in colour",
        font="Inter Display", size=84, color="#FFFFFF", highlight="#FFE600",
        uppercase=True, words_per_line=3),
    "marker": CaptionStyle(
        "Marker: spoken word on a colour block",
        font="Inter Display", size=80, color="#FFFFFF", highlight="#FFE600",
        uppercase=True, words_per_line=3, outline=5, shadow=0, mode="marker", active_scale=104),
    "karaoke": CaptionStyle(
        "Karaoke: words light up as they're said",
        font="Inter Display", size=74, color="#FFFFFF", highlight="#FFE600",
        uppercase=False, words_per_line=4, outline=5, shadow=2, mode="karaoke", active_scale=106),
    "minimal": CaptionStyle(
        "Minimal: classic subtitles",
        font="Inter", size=60, color="#FFFFFF", highlight="#FFFFFF",
        uppercase=False, words_per_line=7, outline=3, shadow=2, mode="none", active_scale=100,
        pop=False, position=0.18, keyword="#FFE600"),
    "neon": CaptionStyle(
        "Neon: glowing text",
        font="Inter Display", size=86, color="#FFFFFF", highlight="#39FF9C",
        uppercase=True, words_per_line=2, outline=4, outline_color="#0B0B0B", shadow=0,
        glow=10, active_scale=112, keyword="#FF5FD2"),
    "word": CaptionStyle(
        "One word: a single big word at a time",
        font="Inter Display", size=124, color="#FFFFFF", highlight="#FFE600",
        uppercase=True, words_per_line=1, outline=8, shadow=4, mode="none", active_scale=100,
        position=0.33, keyword="#FFE600"),
}
DEFAULT_PRESET = "bold"


def resolve(settings) -> CaptionStyle:
    """The preset named by settings.caption_style with explicit caption options applied."""
    style = PRESETS.get(settings.caption_style, PRESETS[DEFAULT_PRESET])
    overrides = {
        "font": settings.caption_font,
        "size": settings.caption_size,
        "color": settings.caption_color,
        "highlight": settings.caption_highlight,
        "uppercase": settings.caption_uppercase,
        "words_per_line": settings.caption_words_per_line,
        "keyword": getattr(settings, "caption_keyword", None),
    }
    return replace(style, **{k: v for k, v in overrides.items() if v is not None})
