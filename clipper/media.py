"""B-roll and music beds.

B-roll are short cutaways (video or still images) shown full screen while
the speaker describes something visual. Claude suggests where they go and
what they should show (a short search query); the query is matched against
a local library, and against Pexels stock video when PEXELS_API_KEY is set.
Where Claude gave none, the clip's keywords are matched against the library.

Music beds are tracks from the library, chosen by mood, mixed under the
voice and ducked whenever someone speaks.

Library layout (under CLIPPER_LIBRARY_DIR, default data/library):

    broll/   video clips and images; tags come from the file name
             ("city-night-traffic.mp4") and from an optional tags.json
             ({"clip.mp4": ["city", "traffic"]}) in the same folder
    music/   audio tracks; the mood comes from the folder (music/upbeat/x.mp3),
             a mood word in the file name, or tags.json ({"x.mp3": "chill"})

Only use footage and music you have the rights to.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR

log = logging.getLogger(__name__)

LIBRARY_DIR = Path(os.environ.get("CLIPPER_LIBRARY_DIR", DATA_DIR / "library"))
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac", ".opus"}
MOODS = ("upbeat", "chill", "inspiring", "dramatic", "funny", "emotional", "tense")

# B-roll pacing.
MIN_SHOT, MAX_SHOT = 1.2, 4.0   # seconds
HOOK_FREE = 1.5                  # never cover the opening hook
MIN_GAP = 2.0                    # seconds of speaker between cutaways
MAX_COVER = 0.4                  # at most this share of a clip is B-roll
FADE = 0.15                      # crossfade in and out, seconds

_STOP = set("a an the of and or in on at to for with by from is are was were be this that".split())


def tokens(text: str) -> list[str]:
    """Lower-case words with a plural 's' removed, minus stopwords."""
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass
class Item:
    path: Path
    tags: set[str]
    kind: str  # "video", "image" or "audio"
    mood: str | None = None


@dataclass
class Library:
    root: Path = field(default_factory=lambda: LIBRARY_DIR)
    broll: list[Item] = field(default_factory=list)
    music: list[Item] = field(default_factory=list)
    used: dict[Path, int] = field(default_factory=dict)  # times each B-roll item was used this run

    @classmethod
    def load(cls, root: Path | None = None) -> "Library":
        lib = cls(root or LIBRARY_DIR)
        lib.scan()
        return lib

    def scan(self) -> None:
        self.broll, self.music = [], []
        for path in sorted((self.root / "broll").rglob("*")):
            ext = path.suffix.lower()
            if ext in VIDEO_EXT | IMAGE_EXT and path.is_file():
                tags = set(tokens(path.stem)) | _sidecar_tags(path)
                self.broll.append(Item(path, tags, "video" if ext in VIDEO_EXT else "image"))
        for path in sorted((self.root / "music").rglob("*")):
            if path.suffix.lower() in AUDIO_EXT and path.is_file():
                tags = set(tokens(path.stem)) | _sidecar_tags(path)
                tags |= {p.lower() for p in path.relative_to(self.root / "music").parts[:-1]}
                mood = next((m for m in MOODS if m in tags), None)
                self.music.append(Item(path, tags, "audio", mood))

    # --- B-roll -----------------------------------------------------------
    def find_broll(self, query: str, exclude: set[Path] = frozenset()) -> Item | None:
        """The best library match for `query`, preferring footage not used yet."""
        want = tokens(query)
        if not want:
            return None
        best, best_score = None, 0.0
        for item in self.broll:
            if item.path in exclude:
                continue
            hits = sum(1 for t in want if t in item.tags)
            if not hits:
                continue
            score = hits / len(want) + (0.1 if item.kind == "video" else 0) - 0.3 * self.used.get(item.path, 0)
            if score > best_score:
                best, best_score = item, score
        if best is None and os.environ.get("PEXELS_API_KEY"):
            best = self._from_pexels(query, exclude)
        if best is not None:
            self.used[best.path] = self.used.get(best.path, 0) + 1
        return best

    def _from_pexels(self, query: str, exclude: set[Path]) -> Item | None:
        try:
            path = pexels_download(query, self.root / "broll" / "pexels", exclude)
        except Exception as exc:  # stock footage is optional: carry on without it
            log.warning("Pexels search for %r failed: %s", query, exc)
            return None
        if path is None:
            return None
        item = Item(path, set(tokens(query)), "video")
        self.broll.append(item)
        return item

    # --- Music ------------------------------------------------------------
    def pick_music(self, mood: str | None, seed: str) -> Item | None:
        """A track for `mood` (any track when none fits), the same one for the same seed."""
        if not self.music:
            return None
        pool = [m for m in self.music if mood and m.mood == mood] or self.music
        h = int(hashlib.sha1(seed.encode()).hexdigest(), 16)
        return pool[h % len(pool)]

    def track(self, name: str) -> Item | None:
        """A track by its path relative to music/."""
        for m in self.music:
            if m.path.relative_to(self.root / "music").as_posix() == name:
                return m
        return None

    def describe(self) -> dict:
        return {
            "broll": [{"file": i.path.relative_to(self.root / "broll").as_posix(), "kind": i.kind,
                       "tags": sorted(i.tags)} for i in self.broll],
            "music": [{"file": i.path.relative_to(self.root / "music").as_posix(), "mood": i.mood}
                      for i in self.music],
        }


def _sidecar_tags(path: Path) -> set[str]:
    side = path.parent / "tags.json"
    if not side.exists():
        return set()
    try:
        value = json.loads(side.read_text()).get(path.name, [])
    except (ValueError, AttributeError):
        return set()
    if isinstance(value, str):
        value = [value]
    return {t for v in value for t in tokens(str(v))}


def add_tags(path: Path, tags: list[str]) -> None:
    """Record tags for a library file in its folder's tags.json."""
    side = path.parent / "tags.json"
    data = {}
    if side.exists():
        try:
            data = json.loads(side.read_text())
        except ValueError:
            data = {}
    data[path.name] = tags
    side.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def pexels_download(query: str, folder: Path, exclude: set[Path] = frozenset()) -> Path | None:
    """Download the best portrait stock video for `query` from Pexels (cached by video id)."""
    key = os.environ["PEXELS_API_KEY"]
    url = "https://api.pexels.com/videos/search?" + urllib.parse.urlencode(
        {"query": query, "orientation": "portrait", "per_page": 10, "size": "medium"})
    req = urllib.request.Request(url, headers={"Authorization": key, "User-Agent": "clipper"})
    with urllib.request.urlopen(req, timeout=20) as r:
        videos = json.loads(r.read()).get("videos", [])
    folder.mkdir(parents=True, exist_ok=True)
    for video in videos:
        dest = folder / f"pexels-{video['id']}.mp4"
        if dest in exclude:
            continue
        if dest.exists():
            return dest
        files = [f for f in video.get("video_files", []) if f.get("file_type") == "video/mp4"
                 and (f.get("height") or 0) >= 720]
        if not files:
            continue
        best = min(files, key=lambda f: abs((f.get("height") or 0) - 1920))
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(best["link"], timeout=60) as r, tmp.open("wb") as fh:
            while chunk := r.read(1 << 16):
                fh.write(chunk)
        tmp.replace(dest)
        add_tags(dest, [query, f"pexels:{video.get('url', '')}"])
        return dest
    return None


# --- Choosing shots for a clip ----------------------------------------------

@dataclass
class Shot:
    start: float   # seconds from the clip's start
    end: float
    query: str
    path: Path
    kind: str      # "video" or "image"

    def to_dict(self, root: Path) -> dict:
        try:
            rel = self.path.relative_to(root).as_posix()
        except ValueError:
            rel = str(self.path)
        return {"start": round(self.start, 2), "end": round(self.end, 2), "query": self.query, "file": rel}


def plan_shots(cues: list[dict], clip_start: float, clip_end: float, library: Library) -> list[Shot]:
    """Turn cues ({"start", "end", "query"}, video time) into shots that fit the pacing rules."""
    length = clip_end - clip_start
    budget = MAX_COVER * length
    shots: list[Shot] = []
    used: set[Path] = set()
    for cue in sorted(cues, key=lambda c: c["start"]):
        s = max(cue["start"] - clip_start, HOOK_FREE)
        e = min(cue["end"] - clip_start, s + MAX_SHOT, length - 0.5)
        if e - s < MIN_SHOT or (shots and s - shots[-1].end < MIN_GAP):
            continue
        if sum(x.end - x.start for x in shots) + (e - s) > budget:
            break
        item = library.find_broll(cue.get("query", ""), used)
        if item is None:
            continue
        used.add(item.path)
        shots.append(Shot(round(s, 2), round(e, 2), cue["query"], item.path, item.kind))
    return shots


def cues_from_marks(marks: list, words_by_key: dict, library: Library, shot: float = 2.5) -> list[dict]:
    """Fallback cues: keywords that have a library match, shown for `shot` seconds."""
    cues = []
    for m in marks:
        w = words_by_key.get(m.key)
        if w is None or not tokens(w.text):
            continue
        query = " ".join(tokens(w.text))
        if any(t in item.tags for item in library.broll for t in tokens(query)):
            cues.append({"start": w.start - 0.1, "end": w.start - 0.1 + shot, "query": query})
    return cues


# --- Drawing B-roll frames --------------------------------------------------

def _cover(img: np.ndarray, w: int, h: int, zoom: float = 1.0) -> np.ndarray:
    """Scale to cover w x h (times `zoom`) and crop the centre."""
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih) * zoom
    rw, rh = max(w, int(round(iw * scale))), max(h, int(round(ih * scale)))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    x0, y0 = (rw - w) // 2, (rh - h) // 2
    return resized[y0:y0 + h, x0:x0 + w]


class ShotReader:
    """Frames of one shot at output size: video plays (and loops); images slowly zoom in."""

    def __init__(self, shot: Shot, w: int, h: int):
        self.shot, self.w, self.h = shot, w, h
        self.cap = None
        self.image = None
        self.frame = None
        if shot.kind == "image":
            self.image = cv2.imread(str(shot.path))
            if self.image is None:
                raise ValueError(f"Can't read image {shot.path}")
        else:
            self._open()

    def _open(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.shot.path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.pos = 0  # frames read since (re)opening
        self.offset = getattr(self, "offset", 0.0)  # shot time at which it was (re)opened

    def at(self, t: float) -> np.ndarray:
        """The frame `t` seconds into the shot."""
        if self.image is not None:
            zoom = 1.0 + 0.08 * t / max(self.shot.end - self.shot.start, 0.1)
            return _cover(self.image, self.w, self.h, zoom)
        target = int((t - self.offset) * self.fps)
        while self.frame is None or self.pos <= target:
            ok, frame = self.cap.read()
            if not ok:
                if self.pos == 0:
                    raise ValueError(f"Can't read video {self.shot.path}")
                self._open()  # a short clip loops
                self.offset, target = t, 0
                continue
            self.frame = _cover(frame, self.w, self.h)
            self.pos += 1
        return self.frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class BrollCompositor:
    """Swaps B-roll in over the speaker during each shot, with short crossfades."""

    def __init__(self, shots: list[Shot], w: int, h: int):
        self.shots, self.w, self.h = shots, w, h
        self.readers: dict[int, ShotReader] = {}

    def active(self, t: float) -> bool:
        return any(s.start <= t < s.end for s in self.shots)

    def apply(self, frame: np.ndarray, t: float) -> np.ndarray:
        for i, shot in enumerate(self.shots):
            if not shot.start <= t < shot.end:
                if i in self.readers and t >= shot.end:
                    self.readers.pop(i).close()
                continue
            if i not in self.readers:
                try:
                    self.readers[i] = ShotReader(shot, self.w, self.h)
                except ValueError as exc:
                    log.warning("Skipping B-roll: %s", exc)
                    shot.end = shot.start  # never try again
                    return frame
            broll = self.readers[i].at(t - shot.start)
            a = min(1.0, (t - shot.start) / FADE, (shot.end - t) / FADE)
            if a >= 1.0:
                return broll.copy()
            return cv2.addWeighted(broll, a, frame, 1 - a, 0)
        return frame

    def close(self) -> None:
        for r in self.readers.values():
            r.close()
        self.readers.clear()


# --- Music --------------------------------------------------------------------

def music_filter(duration: float, volume: float, has_voice: bool) -> str:
    """ffmpeg filtergraph mixing input 2 (music) under input 1 (voice) into [aout].

    The music loops (input opened with -stream_loop -1), fades in and out, and
    ducks under the voice through a sidechain compressor.
    """
    fade_out = max(0.0, duration - 1.5)
    bed = (f"[2:a]aresample=48000,aformat=channel_layouts=stereo,volume={volume:.3f},"
           f"afade=t=in:d=0.8,afade=t=out:st={fade_out:.2f}:d=1.5,atrim=0:{duration:.3f}[bed]")
    if not has_voice:
        return bed.replace("[bed]", "[aout]")
    return (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[voice][key];{bed};"
            "[bed][key]sidechaincompress=threshold=0.015:ratio=10:attack=15:release=450:makeup=1[duck];"
            "[voice][duck]amix=inputs=2:duration=first:normalize=0[aout]")
