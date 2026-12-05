"""Keyword emphasis and emoji in captions.

Claude marks the words that carry each clip (numbers, names, strong verbs,
the punchline) and suggests an emoji for some of them. Those phrases are
matched to the clip's words and stored by word key, so the clip editor can
change them. When Claude gave none (or the clip came from an older run), a
small built-in lexicon picks keywords and emoji instead.

Emoji are drawn with Pillow from a colour emoji font (Noto Color Emoji,
Apple Color Emoji, Segoe UI Emoji or CLIPPER_EMOJI_FONT) and composited onto
the frames, because libass can't draw colour emoji.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .transcribe import Word, word_key

log = logging.getLogger(__name__)

MAX_EMOJI_PER_10S = 2       # keep it tasteful
EMOJI_SECONDS = 1.4         # how long one emoji stays up
MIN_EMOJI_GAP = 1.8         # seconds between two emoji
MAX_KEYWORDS_PER_10S = 4

# Word stem -> emoji, for the fallback when Claude gave no emphasis.
LEXICON: dict[str, str] = {
    "money": "💰", "cash": "💵", "dollar": "💵", "rich": "🤑", "million": "💰", "billion": "💰",
    "profit": "📈", "growth": "📈", "grow": "📈", "invest": "📈", "revenue": "📈", "sales": "📈",
    "crash": "📉", "loss": "📉", "broke": "💸", "debt": "💸",
    "fire": "🔥", "hot": "🔥", "insane": "🤯", "crazy": "🤯", "mind": "🧠", "brain": "🧠",
    "smart": "🧠", "think": "🤔", "idea": "💡", "secret": "🤫", "truth": "💯",
    "love": "❤️", "heart": "❤️", "hate": "😤", "angry": "😡", "sad": "😢", "cry": "😭",
    "happy": "😄", "laugh": "😂", "funny": "😂", "joke": "😂", "scared": "😱", "fear": "😱",
    "shock": "😱", "wow": "😮", "win": "🏆", "winner": "🏆", "champion": "🏆", "best": "🏆",
    "goal": "🎯", "focus": "🎯", "target": "🎯", "success": "🏆", "fail": "❌", "wrong": "❌",
    "mistake": "❌", "never": "🚫", "stop": "🛑", "right": "✅", "yes": "✅", "correct": "✅",
    "time": "⏰", "fast": "⚡", "speed": "⚡", "energy": "⚡", "power": "💪", "strong": "💪",
    "work": "💼", "job": "💼", "business": "💼", "boss": "😎", "cool": "😎",
    "rocket": "🚀", "launch": "🚀", "startup": "🚀", "scale": "🚀",
    "world": "🌍", "everyone": "🌍", "home": "🏠", "house": "🏠", "family": "👨‍👩‍👧",
    "friend": "🤝", "deal": "🤝", "partner": "🤝", "food": "🍔", "eat": "🍽️", "coffee": "☕",
    "sleep": "😴", "tired": "😴", "health": "🩺", "gym": "🏋️", "run": "🏃", "phone": "📱",
    "computer": "💻", "code": "💻", "ai": "🤖", "robot": "🤖", "data": "📊", "book": "📚",
    "read": "📚", "learn": "📚", "school": "🎓", "music": "🎵", "song": "🎵", "game": "🎮",
    "car": "🚗", "travel": "✈️", "trip": "✈️", "question": "❓", "why": "❓", "danger": "⚠️",
    "warning": "⚠️", "risk": "⚠️", "magic": "✨", "dream": "✨", "gift": "🎁", "party": "🎉",
    "celebrate": "🎉", "birthday": "🎂", "baby": "👶", "dog": "🐶", "cat": "🐱",
}
# Words never emphasised on their own, however Claude quotes them.
STOPWORDS = set("""a an the and or but so to of in on at for with is are was were be been
it its it's this that i you he she we they me my your our their um uh like just really
very do does did have has had not no""".split())

_NUMBER = re.compile(r"^[$€£]?\d[\d,.]*(%|k|m|bn|x)?$", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^\w%$€£']", "", text.lower()).strip("'")


def _stem(word: str) -> str:
    for suffix in ("ing", "ers", "er", "ed", "es", "s", "y"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if base in LEXICON:
                return base
    return word


def _emoji_ok(e: str) -> str:
    """Keep one emoji-looking token of at most 8 code points (ZWJ sequences included)."""
    e = (e or "").strip()
    if not e or len(e) > 8 or any(ch.isalnum() or ch.isspace() for ch in e):
        return ""
    return e


@dataclass
class Mark:
    key: str        # word key (see transcribe.word_key)
    text: str       # the word as transcribed
    emoji: str = ""

    def to_dict(self) -> dict:
        return {"key": self.key, "text": self.text, "emoji": self.emoji}


def match_phrases(words: list[Word], phrases: list[dict]) -> list[Mark]:
    """Mark the words of `phrases` ({"text", "emoji"}) where they occur in `words`.

    Every occurrence is emphasised; the emoji goes on the first word of the
    first occurrence only.
    """
    norm = [_norm(w.text) for w in words]
    marks: dict[str, Mark] = {}
    for ph in phrases:
        tokens = [t for t in (_norm(x) for x in str(ph.get("text", "")).split()) if t]
        if not tokens or all(t in STOPWORDS for t in tokens):
            continue
        emoji = _emoji_ok(ph.get("emoji", ""))
        for i in range(len(words) - len(tokens) + 1):
            if norm[i:i + len(tokens)] != tokens:
                continue
            for j in range(i, i + len(tokens)):
                if norm[j] in STOPWORDS:
                    continue
                key = word_key(words[j].start)
                marks.setdefault(key, Mark(key, words[j].text))
            if emoji:
                marks[word_key(words[i].start)].emoji = emoji
                emoji = ""
    return sorted(marks.values(), key=lambda m: float(m.key))


def auto_marks(words: list[Word]) -> list[Mark]:
    """Fallback without Claude: numbers and lexicon words, with the lexicon's emoji."""
    marks = []
    for w in words:
        n = _norm(w.text)
        if not n or n in STOPWORDS:
            continue
        if _NUMBER.match(n):
            marks.append(Mark(word_key(w.start), w.text))
        elif _stem(n) in LEXICON:
            marks.append(Mark(word_key(w.start), w.text, LEXICON[_stem(n)]))
    return marks


def thin(marks: list[Mark], duration: float) -> list[Mark]:
    """Cap keywords and emoji per 10 s, and space the emoji out."""
    max_kw = max(1, round(MAX_KEYWORDS_PER_10S * duration / 10))
    max_emoji = max(1, round(MAX_EMOJI_PER_10S * duration / 10))
    out, last_emoji, n_emoji = [], -1e9, 0
    for m in marks:
        t = float(m.key)
        e = m.emoji
        if e and (t - last_emoji < MIN_EMOJI_GAP or n_emoji >= max_emoji):
            e = ""
        if e:
            last_emoji, n_emoji = t, n_emoji + 1
        out.append(Mark(m.key, m.text, e))
    if len(out) > max_kw:  # keep every emoji word, then the earliest others
        keep = {id(m) for m in out if m.emoji}
        keep |= {id(m) for m in [m for m in out if not m.emoji][: max(0, max_kw - len(keep))]}
        out = [m for m in out if id(m) in keep]
    return out


def marks_for_clip(words: list[Word], clip: dict, duration: float) -> list[Mark]:
    """The clip's emphasis: kept from an edit, else Claude's phrases, else the fallback."""
    keys = {word_key(w.start): w for w in words}
    if "marks" in clip:  # resolved earlier, possibly edited by hand: keep as is
        return [Mark(m["key"], keys[m["key"]].text, _emoji_ok(m.get("emoji", "")))
                for m in clip["marks"] if m.get("key") in keys]
    marks = match_phrases(words, clip.get("emphasis") or [])
    if not marks:
        marks = auto_marks(words)
    return thin(marks, duration)


# --- Drawing emoji ------------------------------------------------------------

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",
    "/usr/share/fonts/google-noto-emoji/NotoColorEmoji.ttf",
    "/System/Library/Fonts/Apple Color Emoji.ttc",
    "C:/Windows/Fonts/seguiemj.ttf",
]


@lru_cache(maxsize=1)
def _font():
    try:
        from PIL import ImageFont
    except ImportError:
        log.warning("Pillow is not installed, so emoji are skipped (pip install pillow)")
        return None
    paths = [os.environ.get("CLIPPER_EMOJI_FONT", "")] + FONT_CANDIDATES
    for path in paths:
        if not path or not Path(path).exists():
            continue
        for size in (109, 137, 160, 96, 64):  # bitmap emoji fonts only load at their own sizes
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    log.warning("No colour emoji font found, so emoji are skipped (set CLIPPER_EMOJI_FONT)")
    return None


def available() -> bool:
    return _font() is not None


@lru_cache(maxsize=64)
def emoji_image(emoji: str, size: int) -> np.ndarray | None:
    """The emoji as a size x size BGRA image, or None if it can't be drawn."""
    font = _font()
    if font is None:
        return None
    from PIL import Image, ImageDraw
    big = font.size * 2
    im = Image.new("RGBA", (big, big))
    ImageDraw.Draw(im).text((big // 2, big // 2), emoji, font=font, embedded_color=True, anchor="mm")
    box = im.getbbox()
    if box is None:
        return None
    im = im.crop(box)
    scale = size / max(im.size)
    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                   Image.LANCZOS)
    rgba = np.asarray(im)
    return np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])


@dataclass
class EmojiCue:
    start: float     # seconds from the start of the clip
    end: float
    emoji: str
    cx: int          # centre x of the emoji, in output pixels
    bottom: int      # bottom edge, in output pixels
    size: int


def _pop(t: float, length: float) -> tuple[float, float, float]:
    """Scale, opacity and upward drift (fraction of size) `t` seconds into a cue."""
    if t < 0.12:
        scale = 0.4 + 0.75 * (t / 0.12)
    elif t < 0.24:
        scale = 1.15 - 0.15 * ((t - 0.12) / 0.12)
    else:
        scale = 1.0
    fade = min(1.0, max(0.0, (length - t) / 0.25))
    return scale, fade, 0.08 * t / max(length, 1e-6)


def draw_emoji(frame: np.ndarray, cues: list[EmojiCue], t: float) -> None:
    """Composite the emoji visible at time `t` onto `frame` (BGR, in place)."""
    for cue in cues:
        if not cue.start <= t < cue.end:
            continue
        scale, alpha, drift = _pop(t - cue.start, cue.end - cue.start)
        size = max(4, int(cue.size * scale))
        img = emoji_image(cue.emoji, cue.size)
        if img is None or alpha <= 0:
            continue
        h0, w0 = img.shape[:2]
        f = size / max(h0, w0)
        img = cv2.resize(img, (max(1, int(w0 * f)), max(1, int(h0 * f))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        x0 = cue.cx - w // 2
        y0 = cue.bottom - h - int(cue.size * drift)
        _blend(frame, img, x0, y0, alpha)


def _blend(frame: np.ndarray, img: np.ndarray, x0: int, y0: int, alpha: float) -> None:
    fh, fw = frame.shape[:2]
    h, w = img.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(fw, x0 + w), min(fh, y0 + h)
    if xa >= xb or ya >= yb:
        return
    src = img[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32)
    a = src[..., 3:4] / 255.0 * alpha
    dst = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (src[..., :3] * a + dst * (1 - a)).astype(np.uint8)
