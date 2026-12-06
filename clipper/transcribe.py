"""Speech-to-text with word-level timestamps, using faster-whisper locally."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

from .config import MODELS_DIR


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: int | None = None  # set by diarization


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]


def extract_audio(video: Path, out: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    return out


def read_wav(path: Path):
    """16-bit PCM WAV -> float32 samples in [-1, 1]."""
    import wave
    import numpy as np
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM audio")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return data.astype(np.float32) / 32768.0


def transcribe(video: Path, workdir: Path, model_size: str = "small",
               language: str | None = None, on_progress=None) -> list[Segment]:
    """Transcribe `video`, caching the result in workdir/transcript.json."""
    cache = workdir / "transcript.json"
    if cache.exists():
        return load(cache)

    from faster_whisper import WhisperModel

    audio = extract_audio(video, workdir / "audio.wav")
    try:
        import ctranslate2
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        device = "cpu"
    model = WhisperModel(
        model_size, device=device,
        compute_type="float16" if device == "cuda" else "int8",
        download_root=str(MODELS_DIR / "whisper"),
    )
    # Hand Whisper the samples ffmpeg already decoded, rather than a path:
    # its own decoder (PyAV) breaks whenever PyAV and faster-whisper versions drift apart.
    raw_segments, info = model.transcribe(
        read_wav(audio), language=language, word_timestamps=True, vad_filter=True,
    )
    segments: list[Segment] = []
    for seg in raw_segments:
        words = [Word(w.start, w.end, w.word.strip()) for w in (seg.words or []) if w.word.strip()]
        segments.append(Segment(seg.start, seg.end, seg.text.strip(), words))
        if on_progress and info.duration:
            on_progress(min(seg.end / info.duration, 1.0))

    cache.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False))
    audio.unlink(missing_ok=True)
    return segments


def load(path: Path) -> list[Segment]:
    data = json.loads(path.read_text())
    return [
        Segment(s["start"], s["end"], s["text"], [Word(**w) for w in s["words"]])
        for s in data
    ]


def word_key(start: float) -> str:
    """Stable id of a transcript word: its start time to the hundredth of a second."""
    return f"{start:.2f}"


def all_words(segments: list[Segment]) -> list[Word]:
    return [w for s in segments for w in s.words]


def words_between(segments: list[Segment], start: float, end: float) -> list[Word]:
    return [w for w in all_words(segments) if w.end > start and w.start < end]
