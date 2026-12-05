"""Speaker diarization: who speaks when, from the audio alone.

Uses sherpa-onnx with the pyannote segmentation-3.0 model and a WeSpeaker
ResNet34 voice-embedding model, both ONNX, so no PyTorch or Hugging Face token
is needed. The models (about 33 MB) are downloaded on first use.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import MODELS_DIR
from .transcribe import Segment

log = logging.getLogger(__name__)

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_URL = f"{RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = f"{RELEASES}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
SAMPLE_RATE = 16000


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


def _download(url: str, dest: Path, min_size: int) -> Path:
    if dest.exists() and dest.stat().st_size >= min_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < min_size:
        tmp.unlink()
        raise RuntimeError(f"download of {url} looks incomplete")
    tmp.rename(dest)
    return dest


def model_paths() -> tuple[Path, Path]:
    """Download the models if needed; return (segmentation, embedding) paths."""
    root = MODELS_DIR / "diarization"
    seg = root / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    if not seg.exists():
        archive = _download(SEGMENTATION_URL, root / "segmentation.tar.bz2", 1_000_000)
        with tarfile.open(archive) as tar:
            member = tar.getmember("sherpa-onnx-pyannote-segmentation-3-0/model.onnx")
            tar.extractall(root, members=[member], filter="data")
        archive.unlink()
    emb = _download(EMBEDDING_URL, root / "wespeaker_en_voxceleb_resnet34.onnx", 10_000_000)
    return seg, emb


def load_audio(video: Path) -> np.ndarray:
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768


def diarize(video: Path, workdir: Path, num_speakers: int | None = None,
            on_progress=None) -> list[Turn]:
    """Speaker turns for `video`, cached in workdir/diarization.json.

    num_speakers fixes the number of voices when known; otherwise it is found
    by clustering. Speakers are numbered 0, 1, ... in order of first appearance.
    """
    cache = workdir / "diarization.json"
    if cache.exists():
        return [Turn(**t) for t in json.loads(cache.read_text())]

    import sherpa_onnx as so

    seg_model, emb_model = model_paths()
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
            num_threads=2,
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(emb_model), num_threads=2),
        clustering=so.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("invalid diarization configuration")
    engine = so.OfflineSpeakerDiarization(config)
    audio = load_audio(video)

    def callback(done: int, total: int) -> int:
        if on_progress and total:
            on_progress(done / total)
        return 0

    result = engine.process(audio, callback=callback).sort_by_start_time()
    order: dict[int, int] = {}
    turns = []
    for s in result:
        spk = order.setdefault(s.speaker, len(order))
        turns.append(Turn(round(s.start, 3), round(s.end, 3), spk))
    cache.write_text(json.dumps([asdict(t) for t in turns]))
    return turns


def label_words(segments: list[Segment], turns: list[Turn]) -> None:
    """Set each word's `speaker` to the speaker whose turns overlap it most."""
    for seg in segments:
        for w in seg.words:
            best, best_overlap = None, 0.0
            for tr in turns:
                if tr.end <= w.start:
                    continue
                if tr.start >= w.end:
                    break
                overlap = min(w.end, tr.end) - max(w.start, tr.start)
                if overlap > best_overlap:
                    best, best_overlap = tr.speaker, overlap
            if best is None:  # in a gap between turns: take the nearest turn
                near = min(turns, key=lambda tr: min(abs(tr.start - w.end), abs(tr.end - w.start)),
                           default=None)
                best = near.speaker if near else None
            w.speaker = best


def clip_turns(turns: list[Turn], start: float, end: float) -> list[Turn]:
    """Turns inside [start, end], with times relative to start."""
    return [Turn(max(t.start, start) - start, min(t.end, end) - start, t.speaker)
            for t in turns if t.end > start and t.start < end]
