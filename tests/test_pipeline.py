"""Tests that run without network access: Whisper and Claude are replaced with fakes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipper import captions, highlights, pipeline, reframe, render
from clipper.config import ClipSettings
from clipper.highlights import ClipChoice, ClipChoices, Highlight
from clipper.transcribe import Segment, Word

SENTENCE = "Most people think success is about talent. It is not. It is about showing up every day."


def make_segments(duration: float = 7.0) -> list[Segment]:
    tokens = SENTENCE.split()
    step = duration / len(tokens)
    words = [Word(round(i * step, 2), round(i * step + step * 0.9, 2), t) for i, t in enumerate(tokens)]
    return [Segment(words[0].start, words[-1].end, SENTENCE, words)]


@pytest.fixture(scope="session")
def video(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("src") / "talk.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=8",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=8",
         "-shortest", "-c:v", "libx264", "-c:a", "aac", str(out)],
        check=True,
    )
    return out


def test_chunk_words_breaks_on_punctuation_and_length():
    words = make_segments()[0].words
    chunks = captions.chunk_words(words, 3)
    assert all(len(c) <= 3 for c in chunks)
    assert [w.text for w in chunks[1]] == ["success", "is", "about"]
    assert [w.text for w in chunks[2]] == ["talent."]
    assert sum(len(c) for c in chunks) == len(words)


def test_ass_has_one_event_per_word_and_valid_times():
    words = make_segments()[0].words
    text = captions.build_ass(words, 1.0, 5.0, ClipSettings())
    events = [l for l in text.splitlines() if l.startswith("Dialogue:")]
    in_clip = [w for w in words if w.end > 1.0 and w.start < 5.0]
    assert len(events) == len(in_clip)
    assert "0:00:00.00" in events[0] or events[0].split(",")[1] >= "0:00:00.00"
    assert "PlayResY: 1920" in text
    assert "&H0000E6FF" in text  # #FFE600 in ASS BGR order


def test_refine_snaps_to_words_and_drops_overlaps():
    segs = make_segments()
    s = ClipSettings(num_clips=3, min_duration=2, max_duration=6)
    clips = [
        Highlight(0.3, 4.1, "A", "", 90, "", []),
        Highlight(0.5, 4.0, "dup", "", 80, "", []),   # overlaps A
        Highlight(4.6, 6.9, "B", "", 70, "", []),
    ]
    out = highlights.refine(clips, segs, 7.5, s)
    assert [c.title for c in out] == ["A", "B"]
    word_starts = {w.start for w in segs[0].words}
    assert round(out[0].start + 0.15, 2) in word_starts


def test_find_highlights_uses_structured_output():
    parsed = ClipChoices(clips=[ClipChoice(start=0.0, end=4.0, title="Talent is a myth", hook="Most people think",
                                           score=88, reason="Contrarian hook", hashtags=["#success", "mindset"])])
    calls = {}

    def parse(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    out = highlights.find_highlights(make_segments(), 7.5, ClipSettings(min_duration=2), client)
    assert out[0].title == "Talent is a myth" and out[0].hashtags == ["success", "mindset"]
    assert calls["model"] == "claude-opus-5-5"
    assert calls["output_format"] is ClipChoices
    assert "[0.0-" in calls["messages"][0]["content"]


def test_refusal_raises():
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(
        parse=lambda **k: SimpleNamespace(stop_reason="refusal", parsed_output=None))))
    with pytest.raises(RuntimeError, match="declined"):
        highlights.find_highlights(make_segments(), 7.5, ClipSettings(), client)


def test_crop_geometry():
    assert reframe.crop_geometry(1920, 1080, 1080, 1920) == (608, 1080)
    assert reframe.crop_geometry(1080, 1920, 1080, 1920) == (1080, 1920)


class MovingFace:
    """Fake detector: one face that jumps from the left third to the right third halfway through."""
    net = True

    def __init__(self, width):
        self.width, self.calls = width, 0

    def faces(self, frame):
        self.calls += 1
        x = self.width * (0.25 if self.calls < 20 else 0.75)
        return [(x, 5000.0, 0.9)]


def test_camera_follows_face_smoothly(video):
    crop_w = 404
    cam = reframe.track_centres(video, 30.0, 1280, crop_w, MovingFace(1280))
    assert len(cam) >= 239
    assert abs(cam[30] - 320) < 5          # settled on the left face
    assert abs(cam[-1] - 960) < 10         # moved to the right face
    assert np.max(np.abs(np.diff(cam))) < 60  # eased, not a hard cut
    assert cam.min() >= crop_w / 2 and cam.max() <= 1280 - crop_w / 2


def test_render_clip_outputs_vertical_video(video, tmp_path):
    words = [Word(w.start + 1, w.end + 1, w.text) for w in make_segments(5.0)[0].words]
    s = ClipSettings(width=540, height=960, caption_size=42)
    files = render.render_clip(video, 1.0, 5.0, words, tmp_path, "clip_01", s, detector=MovingFace(1280))
    out = tmp_path / files["video"]
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
         "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)
    v = next(st for st in info["streams"] if st["codec_type"] == "video")
    assert (v["width"], v["height"]) == (540, 960)
    assert any(st["codec_type"] == "audio" for st in info["streams"])
    assert abs(float(info["format"]["duration"]) - 4.0) < 0.3
    assert (tmp_path / files["thumbnail"]).exists()
    assert not (tmp_path / "clip_01.segment.mp4").exists()


def test_full_pipeline_with_fakes(video, tmp_path, monkeypatch):
    segs = make_segments()
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: segs)
    monkeypatch.setattr(pipeline, "find_highlights", lambda segments, dur, settings: [
        Highlight(0.0, 3.5, "First", "Most people", 81, "Hook", ["a"]),
        Highlight(3.8, 7.0, "Second", "It is not", 64, "Payoff", ["b"]),
    ])
    monkeypatch.setattr(pipeline, "FaceDetector", lambda: MovingFace(1280))
    stages = []
    s = ClipSettings(width=360, height=640, caption_size=30)
    manifest = pipeline.run(str(video), tmp_path, s, lambda m, f: stages.append((m, f)))
    assert [c["title"] for c in manifest["clips"]] == ["First", "Second"]
    for c in manifest["clips"]:
        assert (tmp_path / c["video"]).exists()
    assert json.loads((tmp_path / "clips.json").read_text())["clips"][0]["score"] == 81
    assert stages[-1] == ("Done", 1.0)
    fracs = [f for _, f in stages]
    assert fracs == sorted(fracs)
