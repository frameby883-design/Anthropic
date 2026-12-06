"""Tests that run without network access: Whisper and Claude are replaced with fakes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from clipper import captions, diarize, highlights, pipeline, reframe, render
from clipper.config import ClipSettings
from clipper.highlights import BrollCue, ClipChoice, ClipChoices, Emphasis, Highlight, Selection, SpeakerName
from clipper.transcribe import Segment, Word

SENTENCE = "Most people think success is about talent. It is not. It is about showing up every day."


def make_segments(duration: float = 7.0) -> list[Segment]:
    tokens = SENTENCE.split()
    step = duration / len(tokens)
    words = [Word(round(i * step, 2), round(i * step + step * 0.9, 2), t) for i, t in enumerate(tokens)]
    return [Segment(words[0].start, words[-1].end, SENTENCE, words)]


@pytest.fixture(autouse=True)
def empty_library(tmp_path_factory, monkeypatch):
    """Each test sees its own empty media library (never data/library)."""
    from clipper import media
    root = tmp_path_factory.mktemp("library")
    monkeypatch.setattr(media, "LIBRARY_DIR", root)
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    # ...and its own accounts and schedule, with no background publisher.
    from clipper import publish
    monkeypatch.setattr(publish, "ACCOUNTS_FILE", root / "accounts.json")
    monkeypatch.setattr(publish, "SCHEDULE_FILE", root / "schedule.json")
    monkeypatch.setenv("CLIPPER_SCHEDULER", "0")
    return root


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
                                           score=88, reason="Contrarian hook", hashtags=["#success", "mindset"],
                                           emphasis=[Emphasis(text=" talent ", emoji="🎯"),
                                                     Emphasis(text="", emoji="")],
                                           broll=[BrollCue(start=1.0, end=3.0, query=" city  traffic "),
                                                  BrollCue(start=2.0, end=2.0, query="bad")],
                                           music_mood=" Upbeat ")],
                         speakers=[SpeakerName(label="S1", name="  Dana   Reyes "), SpeakerName(label="S2", name=""),
                                   SpeakerName(label="speaker", name="Bogus")])
    calls = {}

    def parse(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    sel = highlights.find_highlights(make_segments(), 7.5, ClipSettings(min_duration=2), client)
    out = sel.clips
    assert sel.speaker_names == {0: "Dana Reyes"}   # empty and malformed entries are dropped
    assert out[0].title == "Talent is a myth" and out[0].hashtags == ["success", "mindset"]
    assert out[0].emphasis == [{"text": "talent", "emoji": "🎯"}]
    assert out[0].broll == [{"start": 1.0, "end": 3.0, "query": "city traffic"}]
    assert out[0].music_mood == "upbeat"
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
        return [(x, 360.0, 5000.0, 0.9)]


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
    monkeypatch.setattr(pipeline, "diarize", lambda *a, **k: [diarize.Turn(0.0, 3.6, 0), diarize.Turn(3.7, 7.5, 1)])
    monkeypatch.setattr(pipeline, "find_highlights", lambda segments, dur, settings: Selection([
        Highlight(0.0, 3.5, "First", "Most people", 81, "Hook", ["a"]),
        Highlight(3.8, 7.0, "Second", "It is not", 64, "Payoff", ["b"]),
    ], {0: "Dana"}))
    monkeypatch.setattr(pipeline, "FaceDetector", lambda: MovingFace(1280))
    stages = []
    s = ClipSettings(width=360, height=640, caption_size=30, speaker_names=["", "Sam Lee"])
    manifest = pipeline.run(str(video), tmp_path, s, lambda m, f: stages.append((m, f)))
    assert [c["title"] for c in manifest["clips"]] == ["First", "Second"]
    for c in manifest["clips"]:
        assert (tmp_path / c["video"]).exists()
    assert json.loads((tmp_path / "clips.json").read_text())["clips"][0]["score"] == 81
    assert stages[-1] == ("Done", 1.0)
    assert manifest["speaker_names"] == {"S1": "Dana", "S2": "Sam Lee"}
    assert "Dana" in (tmp_path / "clips" / "clip_01.ass").read_text()
    assert manifest["num_speakers"] == 2 and manifest["clips"][0]["speakers"] >= 1
    fracs = [f for _, f in stages]
    assert fracs == sorted(fracs)


class TwoThenOne:
    """Fake detector: two speakers far apart for the first `n_two` samples, then just one."""
    net = True

    def __init__(self, width, n_two=20, flicker=False):
        self.width, self.n_two, self.flicker, self.calls = width, n_two, flicker, 0

    def faces(self, frame):
        self.calls += 1
        left = (self.width * 0.2, 300.0, 6000.0, 0.9)
        right = (self.width * 0.8, 340.0, 5000.0, 0.9)
        if self.flicker and self.calls % 2 == 0:
            return [left]  # second face missed on every other sample
        return [left, right] if self.calls <= self.n_two else [left]


def test_hold_removes_short_runs():
    flags = np.array([0] * 30 + [1] * 5 + [0] * 30 + [1] * 60, dtype=bool)
    held = reframe._hold(flags, 20)
    assert not held[:65].any() and held[65:].all()


def test_plan_splits_when_two_speakers_are_far_apart(video):
    plan = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920, TwoThenOne(1280))
    assert plan.kind == "mixed"
    assert plan.split[:90].all()          # first ~4 s: both on camera
    assert not plan.split[-60:].any()     # last 2 s: one speaker
    # Left speaker on top; windows are clamped to stay inside the frame.
    assert plan.top_x[60] == plan.half_w / 2 and plan.bot_x[60] == 1280 - plan.half_w / 2
    assert np.count_nonzero(np.diff(plan.split.astype(int))) == 1  # one clean switch


def test_plan_ignores_flicker_and_respects_forced_layouts(video):
    plan = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920,
                               TwoThenOne(1280, n_two=999, flicker=True))
    assert np.count_nonzero(np.diff(plan.split.astype(int))) <= 1
    single = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920, TwoThenOne(1280), "single")
    assert single.kind == "single"
    forced = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920, TwoThenOne(1280), "split")
    assert forced.kind == "mixed"  # split while both are on camera, single after
    always = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920,
                                 TwoThenOne(1280, n_two=999), "split")
    assert always.kind == "split"
    alone = reframe.plan_layout(video, 30.0, 1280, 720, 404, 1080, 1920, MovingFace(1280), "split")
    assert alone.kind == "single"  # never split with only one person on camera


def test_split_captions_sit_on_the_seam():
    words = make_segments()[0].words
    text = captions.build_ass(words, 0.0, 7.0, ClipSettings(), split_at=lambda t: t < 3.0)
    events = [l for l in text.splitlines() if l.startswith("Dialogue:")]
    assert "\\pos(540,960)" in events[0]
    assert "\\pos(" not in events[-1]


def test_render_split_clip(video, tmp_path):
    s = ClipSettings(width=540, height=960, captions=False)
    files = render.render_clip(video, 0.0, 6.0, [], tmp_path, "split", s, detector=TwoThenOne(1280))
    assert files["layout"] == "mixed"
    frame = tmp_path / "f.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "1", "-i", str(tmp_path / files["video"]),
                    "-frames:v", "1", str(frame)], check=True)
    import cv2
    img = cv2.imread(str(frame))
    assert img.shape[:2] == (960, 540)
    assert img[479:481].mean() < 30      # dark divider on the seam
    assert files["cuts"] == 1
    assert img[200].mean() > 20 and img[700].mean() > 20


# --- Active-speaker detection -------------------------------------------------

W, H, FPS = 640, 360, 30
LEFT_MOUTH, RIGHT_MOUTH = (100, 220, 160, 250), (480, 220, 540, 250)


def talking_video(path: Path, who, seconds: float = 8.0, silent=None) -> Path:
    """Two still 'faces'; who(t) returns which mouths move at time t: a set of 'L'/'R'.

    silent(t) -> True mutes the audio at time t.
    """
    rng = np.random.default_rng(0)
    n = int(seconds * FPS)
    base = np.full((H, W, 3), 90, np.uint8)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}",
         "-af", f"volume='if({silent},0,1)':eval=frame" if silent else "anull",
         "-shortest", "-c:v", "libx264", "-qp", "0", "-c:a", "aac", str(path)],
        stdin=subprocess.PIPE)
    for k in range(n):
        frame = base.copy()
        talking = who(k / FPS)
        for side, (x0, y0, x1, y1) in (("L", LEFT_MOUTH), ("R", RIGHT_MOUTH)):
            if side in talking:
                frame[y0:y1, x0:x1] = rng.integers(0, 255, (y1 - y0, x1 - x0, 1), dtype=np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


class TwoFaces:
    """Fake detector: two faces with mouth boxes, always on camera."""
    net = True

    def faces(self, frame):
        def face(mouth):
            x0, y0, x1, y1 = mouth
            cx = (x0 + x1) / 2
            return (cx, 200.0, 120.0 * 150, 0.9, mouth, (cx - 60, 120, cx + 60, 270))
        return [face(LEFT_MOUTH), face(RIGHT_MOUTH)]


def plan_for(path, layout="auto"):
    return reframe.plan_layout(path, FPS, W, H, 202, 1080, 1920, TwoFaces(), layout)


def test_cuts_to_whoever_is_talking(tmp_path):
    v = talking_video(tmp_path / "turns.mp4", lambda t: {"L"} if t < 4 else {"R"})
    plan = plan_for(v)
    assert plan.kind == "single"                       # one person talks at a time: no split
    assert (plan.labels[:100] == reframe.LEFT).all()
    assert (plan.labels[-80:] == reframe.RIGHT).all()
    assert plan.speaker_cuts == 1
    switch = int(np.flatnonzero(np.diff(plan.labels))[0])
    assert abs(switch - 4 * FPS) < FPS                 # within a second of the real change
    assert abs(plan.cam[50] - 130) < 3 and abs(plan.cam[-30] - 510) < 3
    assert abs(plan.cam[switch + 1] - plan.cam[switch]) > 300  # a cut, not a pan


def test_splits_when_both_talk_unless_speaker_mode(tmp_path):
    v = talking_video(tmp_path / "both.mp4", lambda t: {"L", "R"})
    assert plan_for(v).kind == "split"
    speaker = plan_for(v, "speaker")
    assert speaker.kind == "single" and speaker.speaker_cuts == 0


def test_silence_keeps_the_last_speaker(tmp_path):
    # Left talks, then silence with lips still moving on the right (e.g. chewing), then left again.
    v = talking_video(tmp_path / "pause.mp4",
                      lambda t: {"L"} if t < 3 or t >= 5.5 else {"R"},
                      silent="between(t,3,5.5)")
    plan = plan_for(v)
    assert (plan.labels == reframe.LEFT).all()


def test_fill_unknown():
    U, L, R = reframe.UNKNOWN, reframe.LEFT, reframe.RIGHT
    out = reframe._fill_unknown(np.array([U, U, L, U, R, U]), reframe.SPLIT)
    assert out.tolist() == [L, L, L, L, R, R]
    assert reframe._fill_unknown(np.array([U, U]), reframe.SPLIT).tolist() == [reframe.SPLIT] * 2


def test_mouth_activity_ignores_head_motion():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (100, 100), dtype=np.uint8)
    b = np.roll(a, 3, axis=1)  # the whole head moved
    face = (50, 50, 1, 1, (30, 60, 70, 80), (10, 10, 90, 90))
    assert reframe.mouth_activity(a, b, face) < 0.3 * reframe._region_motion(a, b, face[4])
    lips = a.copy()
    lips[60:80, 30:70] = rng.integers(0, 255, (20, 40), dtype=np.uint8)
    assert reframe.mouth_activity(a, lips, face) > 20


# --- Speaker diarization -------------------------------------------------------

T = diarize.Turn


def test_label_words_and_speaker_tagged_transcript():
    segs = make_segments()          # 14 words, 0.5 s apart
    diarize.label_words(segs, [T(0.0, 2.9, 0), T(3.1, 7.0, 1)])
    speakers = [w.speaker for w in segs[0].words]
    assert speakers[:5] == [0] * 5 and speakers[-5:] == [1] * 5
    text = highlights.format_transcript(segs)
    lines = text.splitlines()
    assert len(lines) == 2 and lines[0].split("] ")[1].startswith("S1: Most")
    assert lines[1].split("] ")[1].startswith("S2: ")


def test_transcript_without_speakers_is_unchanged():
    assert highlights.format_transcript(make_segments()).count("S1:") == 0


def test_clip_turns_are_relative_and_trimmed():
    out = diarize.clip_turns([T(0, 5, 0), T(5, 10, 1), T(12, 14, 0)], 4.0, 11.0)
    assert [(t.start, t.end, t.speaker) for t in out] == [(0.0, 1.0, 0), (1.0, 6.0, 1)]


def test_map_speakers_to_sides():
    L, R, S = reframe.LEFT, reframe.RIGHT, reframe.SPLIT
    turns = [T(0, 4, 0), T(4, 8, 1), T(8, 10, 2)]   # speaker 2 is off camera
    times = np.arange(0, 10, 0.5)
    visual = np.array([L] * 8 + [R] * 8 + [S] * 4)
    assert reframe.map_speakers_to_sides(turns, times, visual) == {0: L, 1: R}
    # Too little evidence: nothing is mapped.
    assert reframe.map_speakers_to_sides(turns, times[:2], visual[:2]) == {}


def test_diarization_follows_a_speaker_who_turns_away(tmp_path):
    # Left talks (lips visible), then right, then left again but turned away: no lip movement.
    who = lambda t: {"L"} if t < 3 else ({"R"} if t < 6 else set())
    v = talking_video(tmp_path / "away.mp4", who, seconds=9.0)
    visual_only = plan_for(v)
    assert visual_only.labels[-30] != reframe.LEFT        # lips alone can't tell
    turns = [T(0.0, 3.0, 0), T(3.0, 6.0, 1), T(6.0, 9.0, 0)]
    plan = reframe.plan_layout(v, FPS, W, H, 202, 1080, 1920, TwoFaces(), "auto", turns)
    assert plan.speaker_sides == {0: reframe.LEFT, 1: reframe.RIGHT}
    assert plan.labels[-30] == reframe.LEFT
    assert plan.speaker_cuts == 2


def test_overlapping_voices_split_the_screen(tmp_path):
    v = talking_video(tmp_path / "overlap.mp4", lambda t: {"L"} if t < 3 else {"R"} if t < 6 else set(),
                      seconds=9.0)
    turns = [T(0.0, 3.0, 0), T(3.0, 6.0, 1), T(6.0, 9.0, 0), T(6.0, 9.0, 1)]
    plan = reframe.plan_layout(v, FPS, W, H, 202, 1080, 1920, TwoFaces(), "auto", turns)
    assert plan.labels[-30] == reframe.SPLIT
    speaker = reframe.plan_layout(v, FPS, W, H, 202, 1080, 1920, TwoFaces(), "speaker", turns)
    assert reframe.SPLIT not in speaker.labels


@pytest.mark.skipif(not __import__("os").environ.get("CLIPPER_NETWORK_TESTS"),
                    reason="downloads the diarization models; set CLIPPER_NETWORK_TESTS=1")
def test_real_diarization_on_two_voices(tmp_path):
    lines = [("awb", "I have been building companies for twenty years and the lesson is simple."),
             ("slt", "That sounds harsh though. Do you really believe that?"),
             ("awb", "Absolutely. Keeping the wrong person hurts everyone else on the team."),
             ("slt", "Okay, so how do you know when it is time to let someone go?")]
    parts = []
    for k, (voice, text) in enumerate(lines):
        part = tmp_path / f"{k}.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"flite=text='{text}':voice={voice}",
                        "-ar", "16000", "-ac", "1", str(part)], check=True)
        parts.append(part)
    (tmp_path / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    audio = tmp_path / "convo.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i",
                    str(tmp_path / "list.txt"), str(audio)], check=True)
    turns = diarize.diarize(audio, tmp_path)
    assert len({t.speaker for t in turns}) == 2
    assert [t.speaker for t in turns] == [0, 1, 0, 1]
    assert (tmp_path / "diarization.json").exists()


# --- Per-speaker caption colours ---------------------------------------------

def two_speaker_words():
    words = make_segments()[0].words
    for k, w in enumerate(words):
        w.speaker = 0 if k < 5 else 1   # "Most people think success is" | "about talent. ..."
    return words


def highlight_colours(ass_text):
    import re
    return [re.search(r"\\c(&H[0-9A-F]{8})\\fscx110", l).group(1)
            for l in ass_text.splitlines() if l.startswith("Dialogue:")]


def test_caption_lines_break_at_speaker_changes():
    chunks = captions.chunk_words(two_speaker_words(), 3)
    assert all(len({w.speaker for w in c}) == 1 for c in chunks)
    assert [w.text for w in chunks[1]] == ["success", "is"]   # cut short by the speaker change


def test_each_speaker_gets_their_own_highlight_colour():
    s = ClipSettings()
    colours = highlight_colours(captions.build_ass(two_speaker_words(), 0, 7.5, s))
    yellow, cyan = captions._ass_color("#FFE600"), captions._ass_color("#3DD5FF")
    assert colours[:5] == [yellow] * 5 and set(colours[5:]) == {cyan}


def test_speaker_colours_can_be_turned_off_and_follow_the_chosen_highlight():
    words = two_speaker_words()
    off = highlight_colours(captions.build_ass(words, 0, 7.5, ClipSettings(speaker_colors=False)))
    assert set(off) == {captions._ass_color("#FFE600")}
    # Choosing cyan for speaker 1 must not give speaker 2 the same colour.
    s = ClipSettings(caption_highlight="#3DD5FF")
    assert captions.speaker_palette(s)[:2] == ["#3DD5FF", "#FF5FA2"]
    unlabelled = make_segments()[0].words      # no diarization: the single highlight colour
    assert set(highlight_colours(captions.build_ass(unlabelled, 0, 7.5, s))) == {captions._ass_color("#3DD5FF")}


# --- Speaker name tags -------------------------------------------------------

def name_events(ass_text):
    return [l for l in ass_text.splitlines() if l.startswith("Dialogue: 1,")]


def test_name_tag_when_each_named_speaker_starts():
    words = two_speaker_words()                # speaker 0, then speaker 1 from the sixth word
    change = captions._ts(words[5].start)
    tags = name_events(captions.build_ass(words, 0, 7.5, ClipSettings(), names={0: "Dana", 1: "Sam"}))
    assert len(tags) == 2
    assert tags[0].startswith(f"Dialogue: 1,0:00:00.00,{change},Name") and tags[0].endswith("Dana")
    assert tags[1].split(",")[1] == change and tags[1].split(",")[2] == captions._ts(words[5].start + 2.5)
    assert tags[1].endswith("Sam")
    assert captions._ass_color("#3DD5FF") in tags[1]      # Sam's box takes Sam's colour


def test_name_tags_only_for_known_names_and_can_be_hidden():
    words = two_speaker_words()
    only_sam = name_events(captions.build_ass(words, 0, 7.5, ClipSettings(), names={1: "Sam"}))
    assert len(only_sam) == 1 and only_sam[0].endswith("Sam")
    hidden = captions.build_ass(words, 0, 7.5, ClipSettings(show_names=False), names={0: "Dana"})
    assert not name_events(hidden)
    assert not name_events(captions.build_ass(make_segments()[0].words, 0, 7.5, ClipSettings(),
                                              names={0: "Dana"}))  # no diarization, no tags


def test_name_tags_sit_in_the_speakers_half_of_a_split_screen():
    words = two_speaker_words()
    text = captions.build_ass(words, 0, 7.5, ClipSettings(), split_at=lambda t: True,
                              names={0: "Dana", 1: "Sam"}, speaker_half={0: "top", 1: "bottom"})
    dana, sam = name_events(text)
    assert "\\an8\\pos(540,115)" in dana and "\\an2\\pos(540,1728)" in sam


def test_resolve_names_prefers_typed_names():
    assert pipeline.resolve_names({0: "Dana", 1: "Sam"}, ["", " Samuel   L "]) == {0: "Dana", 1: "Samuel L"}


# --- Caption style presets ----------------------------------------------------

from clipper import styles


def dialogue(ass_text, layer=0):
    return [l for l in ass_text.splitlines() if l.startswith(f"Dialogue: {layer},")]


def test_every_preset_renders_valid_captions():
    words = make_segments()[0].words
    for name, preset in styles.PRESETS.items():
        text = captions.build_ass(words, 0, 7.5, ClipSettings(caption_style=name))
        events = dialogue(text)
        assert len(events) == len(words), name
        style_line = next(l for l in text.splitlines() if l.startswith("Style: Caption,"))
        assert style_line.split(",")[1:3] == [preset.font, str(preset.size)], name


def test_explicit_options_override_the_preset():
    s = ClipSettings(caption_style="minimal", caption_font="DejaVu Sans", caption_highlight="#FF0000",
                     caption_words_per_line=2)
    st = styles.resolve(s)
    assert (st.font, st.highlight, st.words_per_line, st.size) == ("DejaVu Sans", "#FF0000", 2, 60)
    assert styles.resolve(ClipSettings(caption_style="nope")) == styles.PRESETS["bold"]


def test_preset_emphasis_modes():
    words = make_segments()[0].words
    build = lambda name: dialogue(captions.build_ass(words, 0, 7.5, ClipSettings(caption_style=name)))
    yellow = captions._ass_color("#FFE600")
    assert "\\bord16" in build("marker")[0] and "\\3c" + yellow in build("marker")[0]
    karaoke = build("karaoke")[1]                  # second word of the first line is being spoken
    assert captions._ass_color("#8A8F99") in karaoke and karaoke.count("\\c") == 4
    assert all("\\c&H" not in e and "\\t(" not in e for e in build("minimal"))  # no emphasis, no pop
    assert all(" " not in e.rsplit("}", 1)[-1] for e in build("word"))   # one word per line
    assert "\\blur10" in build("neon")[0]
    assert "}Most " in build("karaoke")[0] and "MOST" in build("bold")[0]   # case follows the style


def test_speaker_colours_apply_to_each_mode():
    words = two_speaker_words()
    cyan = captions._ass_color("#3DD5FF")
    for name in ("bold", "marker", "karaoke", "neon"):
        events = dialogue(captions.build_ass(words, 0, 7.5, ClipSettings(caption_style=name)))
        assert cyan in events[-1] and cyan not in events[0], name


def test_server_validates_styles(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import clipper.server as server
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    with TestClient(server.app) as c:
        ids = [s["id"] for s in c.get("/api/styles").json()]
        assert ids == list(styles.PRESETS)
        r = c.post("/api/jobs", data={"url": "https://example.com/v", "caption_style": "fancy"})
        assert r.status_code == 400 and "caption_style" in r.json()["detail"]
        r = c.post("/api/jobs", data={"url": "https://example.com/v", "caption_highlight": "red"})
        assert r.status_code == 400


# --- Clip editor ------------------------------------------------------------

def test_apply_corrections_fixes_and_hides_words():
    segs = make_segments()
    w = segs[0].words
    fixed = pipeline.apply_corrections(segs, {pipeline.word_key(w[0].start): "Many",
                                              pipeline.word_key(w[1].start): ""})
    assert fixed[0].words[0].text == "Many" and fixed[0].text.startswith("Many think")
    assert len(fixed[0].words) == len(w) - 1
    assert segs[0].words[0].text == "Most"  # originals untouched


@pytest.fixture
def finished_job(video, tmp_path, monkeypatch):
    """A finished run in tmp_path (transcript saved, as the real transcribe step does)."""
    segs = make_segments()
    (tmp_path / "transcript.json").write_text(json.dumps([
        {"start": s.start, "end": s.end, "text": s.text,
         "words": [{"start": w.start, "end": w.end, "text": w.text} for w in s.words]} for s in segs]))
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: make_segments())
    monkeypatch.setattr(pipeline, "find_highlights", lambda segments, dur, settings: Selection([
        Highlight(0.0, 3.5, "First", "Most people", 81, "Hook", ["a"]),
        Highlight(3.8, 7.0, "Second", "It is not", 64, "Payoff", ["b"]),
    ], {}))
    monkeypatch.setattr(pipeline, "FaceDetector", lambda: MovingFace(1280))
    s = ClipSettings(width=360, height=640, caption_size=30, diarize=False)
    pipeline.run(str(video), tmp_path, s)
    return tmp_path


def test_rerender_trims_retitles_and_corrects(finished_job):
    wd = finished_job
    old = pipeline.find_clip(pipeline.load_manifest(wd), "clip_01")
    data = pipeline.editor_data(wd, "clip_01")
    assert data["clip"]["id"] == "clip_01" and data["words"][0]["original"] == "Most"
    assert (wd / data["video"]).exists() or Path(data["video"]).exists()
    key = data["words"][1]["key"]  # "people"

    new = pipeline.rerender(wd, "clip_01", 0.2, 4.0, title="  New   title ",
                            caption_style="minimal", corrections={key: "folks"})
    assert new["version"] == 1 and new["edited"] and new["title"] == "New title"
    assert new["video"].endswith("clip_01.v1.mp4") and (wd / new["video"]).exists()
    assert not (wd / old["video"]).exists() and not (wd / old["thumbnail"]).exists()
    assert new["start"] == 0.2 and new["end"] == 4.0 and new["score"] == 81
    assert new["caption_style"] == "minimal"
    assert "folks" in new["transcript"] and "people" not in new["transcript"]
    assert "folks" in (wd / new["subtitles"]).read_text().lower()
    assert pipeline.find_clip(pipeline.load_manifest(wd), "clip_01")["version"] == 1
    # Corrections are kept for the whole video, and shown in the editor.
    assert pipeline.load_corrections(wd) == {key: "folks"}
    assert pipeline.editor_data(wd, "clip_01")["words"][1]["text"] == "folks"
    # The style override sticks across edits until cleared with "".
    again = pipeline.rerender(wd, "clip_01", 0.2, 4.0)
    assert again["caption_style"] == "minimal" and again["version"] == 2
    cleared = pipeline.rerender(wd, "clip_01", 0.2, 4.0, caption_style="")
    assert cleared.get("caption_style") is None
    # The other clip is untouched.
    assert pipeline.find_clip(pipeline.load_manifest(wd), "clip_02")["version"] == 0


def test_rerender_rejects_bad_lengths(finished_job):
    with pytest.raises(ValueError):
        pipeline.rerender(finished_job, "clip_01", 2.0, 3.0)
    with pytest.raises(KeyError):
        pipeline.rerender(finished_job, "clip_99", 0.0, 4.0)


def test_server_clip_editing(finished_job, tmp_path_factory, monkeypatch):
    from fastapi.testclient import TestClient
    import clipper.server as server
    jobs = tmp_path_factory.mktemp("jobs")
    monkeypatch.setattr(server, "JOBS_DIR", jobs)
    job_dir = jobs / "abc123"
    job_dir.parent.mkdir(exist_ok=True)
    import shutil
    shutil.copytree(finished_job, job_dir)
    manifest = pipeline.load_manifest(job_dir)
    job = {"id": "abc123", "created": 1.0, "source": "x", "label": "x", "status": "done",
           "stage": "Done", "progress": 1.0, "settings": manifest["settings"],
           "clips": manifest["clips"], "error": None}
    (job_dir / "job.json").write_text(json.dumps(job))
    edits = []
    monkeypatch.setattr(server._queue, "put", edits.append)  # don't render in the worker
    with TestClient(server.app) as c:
        r = c.get("/api/jobs/abc123/clips/clip_01/editor")
        assert r.status_code == 200 and r.json()["clip"]["title"] == "First"
        assert c.get("/api/jobs/abc123/clips/nope/editor").status_code == 404
        bad = [
            {"start": 0, "end": 1},                                  # too short
            {"start": 0, "end": 4, "caption_style": "fancy"},
            {"start": 0, "end": 4, "layout": "diagonal"},
            {"start": 0, "end": 4, "corrections": {"abc": "x"}},
            {"start": 0, "end": 4, "corrections": {"1.00": "x" * 61}},
            {"start": 0, "end": 4, "marks": [{"key": "one", "emoji": ""}]},
            {"start": 0, "end": 4, "marks": [{"key": "1.00", "emoji": "x" * 17}]},
            {"start": 0, "end": 4, "music": "nope.wav"},
            {"start": 0, "end": 4, "broll": "maybe"},
        ]
        for body in bad:
            assert c.post("/api/jobs/abc123/clips/clip_01", json=body).status_code in (400, 422), body
        assert c.post("/api/jobs/abc123/clips/nope", json={"start": 0, "end": 4}).status_code == 404
        body = {"start": 0.5, "end": 4, "title": "T", "caption_style": "neon", "layout": "",
                "corrections": {"0.00": "Many"}}
        r = c.post("/api/jobs/abc123/clips/clip_01", json=body)
        assert r.status_code == 200 and r.json() == {"status": "rendering"}
        assert edits[0][:3] == ("edit", "abc123", "clip_01") and edits[0][3]["caption_style"] == "neon"
        clip = next(x for x in c.get("/api/jobs/abc123").json()["clips"] if x["id"] == "clip_01")
        assert clip["rendering"] is True
        assert c.post("/api/jobs/abc123/clips/clip_01", json=body).status_code == 409  # already busy
        # The worker step itself: renders, swaps the clip into job.json, clears the flag.
        server._edit_clip("abc123", "clip_01", edits[0][3])
        clip = next(x for x in c.get("/api/jobs/abc123").json()["clips"] if x["id"] == "clip_01")
        assert clip["version"] == 1 and not clip.get("rendering") and clip["title"] == "T"
        assert c.get(f"/api/jobs/abc123/files/{clip['video']}").status_code == 200
        # Errors in the worker are reported on the clip.
        server._edit_clip("abc123", "clip_01", {**edits[0][3], "start": 0, "end": 1})
        clip = next(x for x in c.get("/api/jobs/abc123").json()["clips"] if x["id"] == "clip_01")
        assert "between" in clip["edit_error"] and not clip["rendering"]
    # Editing waits for the run to finish.
    job["status"] = "running"
    (job_dir / "job.json").write_text(json.dumps(job))
    with TestClient(server.app) as c:
        assert c.post("/api/jobs/abc123/clips/clip_01", json={"start": 0, "end": 4}).status_code == 409


# --- Keyword emphasis and emoji -------------------------------------------------

from clipper import emphasis


def test_match_phrases_marks_every_occurrence_and_one_emoji():
    words = make_segments()[0].words  # "Most people think success is about talent. It is not. ..."
    marks = emphasis.match_phrases(words, [{"text": "Talent", "emoji": "🎯"},
                                           {"text": "showing up", "emoji": "💪"},
                                           {"text": "it is", "emoji": "❌"},      # only stopwords
                                           {"text": "nowhere", "emoji": "🚀"}])   # not in the clip
    texts = [m.text for m in marks]
    assert texts == ["talent.", "showing", "up"]
    assert [m.emoji for m in marks] == ["🎯", "💪", ""]
    assert emphasis.match_phrases(words, [{"text": "about", "emoji": "not an emoji"}])[0].emoji == ""


def test_auto_marks_and_thinning():
    words = [Word(i * 1.0, i * 1.0 + 0.8, t) for i, t in
             enumerate("We made 3 million dollars, I was crying and laughing so much money".split())]
    marks = emphasis.auto_marks(words)
    got = {m.text: m.emoji for m in marks}
    assert got["3"] == "" and got["million"] == "💰" and got["laughing"] == "😂" and got["crying"] == "😭"
    assert "We" not in got and "so" not in got
    thinned = emphasis.thin(marks, 12.0)
    emoji_times = [float(m.key) for m in thinned if m.emoji]
    assert all(b - a >= emphasis.MIN_EMOJI_GAP for a, b in zip(emoji_times, emoji_times[1:]))
    assert len(emoji_times) <= 2 and len(thinned) <= 5


def test_marks_for_clip_prefers_edits_then_claude_then_lexicon():
    words = make_segments()[0].words
    key = emphasis.word_key(words[3].start)  # "success"
    assert [m.text for m in emphasis.marks_for_clip(words, {"marks": [{"key": key, "emoji": "🏆"},
                                                                     {"key": "99.99"}]}, 7)] == ["success"]
    claude = emphasis.marks_for_clip(words, {"emphasis": [{"text": "every day", "emoji": ""}]}, 7)
    assert [m.text for m in claude] == ["every", "day."]
    fallback = emphasis.marks_for_clip(words, {"emphasis": []}, 7)
    assert [(m.text, m.emoji) for m in fallback] == [("think", "🤔"), ("success", "")]  # one emoji per 7 s clip


def test_keywords_stay_coloured_in_captions():
    words = make_segments()[0].words
    s = ClipSettings(caption_style="bold")
    green = captions._ass_color(styles.PRESETS["bold"].keyword)
    kw = {emphasis.word_key(words[1].start)}  # "people"
    ass = captions.build_ass(words, 0.0, 7.5, s, keywords=kw)
    events = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    # "MOST PEOPLE THINK": the keyword is coloured while every word of its line is spoken.
    for line in events[:3]:
        assert f"\\c{green}\\fscx{captions.KEYWORD_SCALE}" in line or f"\\c{green}\\fscx118" in line
        assert "PEOPLE" in line
    assert green not in events[3]
    assert green not in captions.build_ass(words, 0.0, 7.5, s)
    s.caption_keyword = "#FF0000"
    assert "&H000000FF" in captions.build_ass(words, 0.0, 7.5, s, keywords=kw)


@pytest.mark.skipif(not emphasis.available(), reason="no colour emoji font")
def test_render_draws_emoji_above_captions(video, tmp_path):
    words = make_segments()[0].words
    marks = [emphasis.Mark(emphasis.word_key(words[1].start), "people", "💰")]
    s = ClipSettings(width=360, height=640, caption_size=30, reframe=False, show_names=False)
    plain = render.render_clip(video, 0.0, 4.0, words, tmp_path, "plain", s, marks=[])
    fancy = render.render_clip(video, 0.0, 4.0, words, tmp_path, "fancy", s, marks=marks)
    cx, bottom, size = captions.emoji_anchor(s, False)

    def frame_at(name, t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(tmp_path / name),
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(640, 360, 3).astype(int)

    t = words[1].start + 0.6
    box = (slice(bottom - size, bottom), slice(cx - size // 2, cx + size // 2))
    diff = np.abs(frame_at(fancy["video"], t)[box] - frame_at(plain["video"], t)[box]).mean()
    assert diff > 20  # the emoji is there
    later = words[1].start + emphasis.EMOJI_SECONDS + 0.5
    assert np.abs(frame_at(fancy["video"], later)[box] - frame_at(plain["video"], later)[box]).mean() < 4


def test_rerender_keeps_hand_edited_marks(finished_job):
    wd = finished_job
    clip = pipeline.find_clip(pipeline.load_manifest(wd), "clip_01")
    assert clip["marks"] and not clip.get("marks_edited")  # lexicon picked some
    words = pipeline.editor_data(wd, "clip_01")["words"]
    key = words[5]["key"]  # "about"
    new = pipeline.rerender(wd, "clip_01", 0.0, 4.0, marks=[{"key": key, "emoji": "🔥"}])
    assert new["marks"] == [{"key": key, "text": "about", "emoji": "🔥"}] and new["marks_edited"]
    again = pipeline.rerender(wd, "clip_01", 0.0, 4.5)
    assert again["marks"] == new["marks"]
    none = pipeline.rerender(wd, "clip_01", 0.0, 4.5, marks=[])
    assert none["marks"] == []


# --- B-roll and music beds ------------------------------------------------------

from clipper import media


def solid_video(path: Path, colour: str, seconds: float = 2.0, size: str = "640x360") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"color=c={colour}:s={size}:r=30:d={seconds}", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def tone(path: Path, freq: int, seconds: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:duration={seconds}:sample_rate=48000", str(path)], check=True)
    return path


def test_library_scan_matching_and_music(empty_library):
    root = empty_library
    solid_video(root / "broll" / "city-night-traffic.mp4", "blue")
    solid_video(root / "broll" / "money2.mp4", "green")
    cv2.imwrite(str(root / "broll" / "stack.jpg"), np.full((300, 300, 3), 200, np.uint8))
    media.add_tags(root / "broll" / "money2.mp4", ["counting money", "cash"])
    media.add_tags(root / "broll" / "stack.jpg", ["money"])
    tone(root / "music" / "upbeat" / "a.wav", 500, 1)
    tone(root / "music" / "calm-chill-loop.wav", 500, 1)
    tone(root / "music" / "c.wav", 500, 1)
    media.add_tags(root / "music" / "c.wav", "dramatic")
    lib = media.Library.load()
    assert {i.path.name: i.kind for i in lib.broll} == {
        "city-night-traffic.mp4": "video", "money2.mp4": "video", "stack.jpg": "image"}
    assert {i.path.name: i.mood for i in lib.music} == {"a.wav": "upbeat", "calm-chill-loop.wav": "chill",
                                                        "c.wav": "dramatic"}
    assert lib.find_broll("busy city streets").path.name == "city-night-traffic.mp4"
    first = lib.find_broll("money")
    assert first.path.name == "money2.mp4"            # video beats image on a tie
    assert lib.find_broll("money").path.name == "stack.jpg"  # then unused footage first
    assert lib.find_broll("the of a") is None and lib.find_broll("volcano") is None
    assert lib.pick_music("chill", "x").path.name == "calm-chill-loop.wav"
    assert lib.pick_music("funny", "seed") == lib.pick_music("funny", "seed")  # stable, any track
    assert lib.track("upbeat/a.wav").mood == "upbeat" and lib.track("nope.wav") is None
    assert media.Library.load(root / "missing").describe() == {"broll": [], "music": []}


def test_pexels_fills_gaps(empty_library, monkeypatch, tmp_path):
    clip = solid_video(empty_library / "broll" / "pexels" / "pexels-1.mp4", "red")
    calls = []
    monkeypatch.setenv("PEXELS_API_KEY", "dummy")
    monkeypatch.setattr(media, "pexels_download", lambda q, folder, exclude: calls.append(q) or clip)
    lib = media.Library(empty_library)  # not scanned: as if the folder were empty
    item = lib.find_broll("ocean waves")
    assert item.path == clip and calls == ["ocean waves"] and item in lib.broll
    monkeypatch.setattr(media, "pexels_download", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert lib.find_broll("volcano") is None  # a failed search is skipped


def test_plan_shots_pacing(empty_library):
    for name in ("dog", "cat", "car", "boat"):
        solid_video(empty_library / "broll" / f"{name}.mp4", "red", 1)
    lib = media.Library.load()
    cues = [{"start": 10.2, "end": 13.0, "query": "dog"},     # inside the hook: pushed to 1.5 s in
            {"start": 12.5, "end": 15.0, "query": "cat"},     # too close to the first
            {"start": 15.0, "end": 25.0, "query": "car"},     # trimmed to MAX_SHOT
            {"start": 21.0, "end": 21.5, "query": "boat"},    # too short
            {"start": 27.0, "end": 29.5, "query": "volcano"}]  # nothing in the library
    shots = media.plan_shots(cues, 10.0, 30.0, lib)
    assert [(s.query, s.start, s.end) for s in shots] == [("dog", 1.5, 3.0), ("car", 5.0, 9.0)]
    assert sum(s.end - s.start for s in shots) <= media.MAX_COVER * 20


@pytest.mark.parametrize("kind", ["video", "image"])
def test_render_cuts_to_broll(video, tmp_path, kind):
    if kind == "video":
        path = solid_video(tmp_path / "b" / "red.mp4", "red", 0.7)  # shorter than the shot: loops
    else:
        path = tmp_path / "red.png"
        cv2.imwrite(str(path), np.dstack([np.zeros((200, 300)), np.zeros((200, 300)),
                                          np.full((200, 300), 255)]).astype(np.uint8))
    shot = media.Shot(1.5, 3.2, "red", path, kind)
    s = ClipSettings(width=360, height=640, reframe=False, captions=False, music=False)
    out = render.render_clip(video, 0.0, 4.0, [], tmp_path, f"b_{kind}", s, shots=[shot])

    def frame_at(t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(tmp_path / out["video"]),
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(640, 360, 3).astype(int)

    for t in (2.0, 2.9):  # 2.9 s is past the 0.7 s video's end, so it looped
        r, g, b = frame_at(t).reshape(-1, 3).mean(0)
        assert r > 200 and g < 40 and b < 40, (t, r, g, b)
    r, g, b = frame_at(0.8).reshape(-1, 3).mean(0)
    assert not (r > 200 and g < 40 and b < 40)


def _band(samples: np.ndarray, rate: int, freq: float) -> float:
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    f = np.fft.rfftfreq(len(samples), 1 / rate)
    return float(spec[(f > freq - 15) & (f < freq + 15)].max())


def test_music_bed_ducks_under_voice(tmp_path):
    src = tmp_path / "talk.mp4"  # silence for 4 s, then a 300 Hz "voice"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30:d=8",
                    "-f", "lavfi", "-i", "aevalsrc='if(gte(t,4),0.5*sin(2*PI*300*t),0)':s=48000:d=8",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src)], check=True)
    bed = tone(tmp_path / "bed.wav", 1000, 3)  # shorter than the clip: loops
    s = ClipSettings(width=360, height=640, reframe=False, captions=False, music_volume=0.3)
    out = render.render_clip(src, 0.0, 8.0, [], tmp_path, "m", s, music=bed)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / out["video"]), "-ac", "1",
                          "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    quiet, talking = audio[48000 * 1:48000 * 3], audio[int(48000 * 5):int(48000 * 7)]
    assert _band(quiet, 48000, 1000) > 3 * _band(talking, 48000, 1000)  # ducked under the voice
    assert _band(talking, 48000, 300) > 10 * _band(quiet, 48000, 300)   # the voice is still there
    assert _band(audio[48000 * 3:48000 * 4], 48000, 1000) > 0.3 * _band(quiet, 48000, 1000)  # looped
    assert len(audio) / 48000 == pytest.approx(8.0, abs=0.15)


def test_pipeline_adds_and_edits_broll_and_music(finished_job, empty_library):
    wd = finished_job
    clip = pipeline.find_clip(pipeline.load_manifest(wd), "clip_01")
    assert clip["broll_shots"] == [] and clip["music"] is None  # the library was empty
    solid_video(empty_library / "broll" / "success.mp4", "red", 2)
    tone(empty_library / "music" / "upbeat" / "song.wav", 600, 4)
    new = pipeline.rerender(wd, "clip_01", 0.0, 7.5)
    # No Claude cues, so the keyword "success" found footage in the library.
    assert new["broll_shots"] == [{"start": 1.5, "end": 3.64, "query": "success", "file": "success.mp4"}]
    assert new["music"] == "upbeat/song.wav"
    off = pipeline.rerender(wd, "clip_01", 0.0, 7.5, broll="off", music="none")
    assert off["broll_shots"] == [] and off["music"] is None and off["broll_on"] is False
    kept = pipeline.rerender(wd, "clip_01", 0.0, 7.5)  # overrides stick
    assert kept["broll_shots"] == [] and kept["music"] is None
    back = pipeline.rerender(wd, "clip_01", 0.0, 7.5, broll="", music="")
    assert back["broll_shots"] and back["music"] == "upbeat/song.wav" and back.get("broll_on") is None
    # Claude's cues win over keywords; Claude's "none" mood means no music.
    m = pipeline.load_manifest(wd)
    for c in m["clips"]:
        if c["id"] == "clip_01":
            c["broll"] = [{"start": 4.0, "end": 6.0, "query": "success story"}]
            c["music_mood"] = "none"
    pipeline._save_manifest(wd, m)
    claude = pipeline.rerender(wd, "clip_01", 0.0, 7.5)
    assert [(b["start"], b["end"]) for b in claude["broll_shots"]] == [(4.0, 6.0)] and claude["music"] is None


def test_server_media_library(empty_library, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import clipper.server as server
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(server._queue, "put", lambda task: None)
    clip = solid_video(tmp_path / "beach.mp4", "yellow", 1)
    song = tone(tmp_path / "song.wav", 400, 1)
    with TestClient(server.app) as c:
        assert c.get("/api/library").json()["broll"] == []
        r = c.post("/api/library/broll", files={"file": ("Beach Day!.mp4", clip.read_bytes())},
                   data={"tags": "beach, ocean waves"})
        assert r.status_code == 200
        assert r.json()["broll"] == [{"file": "Beach Day.mp4", "kind": "video",
                                      "tags": ["beach", "day", "ocean", "wave"]}]
        r = c.post("/api/library/music", files={"file": ("song.wav", song.read_bytes())}, data={"tags": "chill"})
        assert r.json()["music"] == [{"file": "song.wav", "mood": "chill"}]
        assert c.post("/api/library/music", files={"file": ("x.wav", b"x")}, data={"tags": "sleepy"}).status_code == 400
        assert c.post("/api/library/broll", files={"file": ("x.exe", b"x")}).status_code == 400
        assert c.post("/api/library/fonts", files={"file": ("x.ttf", b"x")}).status_code == 404
        assert c.delete("/api/library/broll/%2E%2E/music/song.wav").status_code == 404
        assert (empty_library / "music" / "song.wav").exists()
        assert c.delete("/api/library/broll/Beach Day.mp4").json()["broll"] == []
        base = {"url": "https://example.com/v"}
        assert c.post("/api/jobs", data={**base, "music_mood": "sleepy"}).status_code == 400
        assert c.post("/api/jobs", data={**base, "music_track": "nope.wav"}).status_code == 400
        job = c.post("/api/jobs", data={**base, "music_mood": "chill", "music_track": "song.wav",
                                        "broll": "false"}).json()
        assert job["settings"]["music_track"] == "song.wav" and job["settings"]["broll"] is False


# --- Scheduled publishing -----------------------------------------------------------

import os
import shutil
import time
import httpx
from clipper import publish


class FakePlatforms:
    """Just enough of the YouTube, TikTok and Instagram APIs, recording every request."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.fail: dict[str, httpx.Response] = {}   # path -> canned failure (used once)
        self.tiktok_privacy = ["PUBLIC_TO_EVERYONE", "SELF_ONLY"]
        self.polls = 0

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        path = req.url.path
        if path in self.fail:
            return self.fail.pop(path)
        host = req.url.host
        j = lambda body, **kw: httpx.Response(200, json=body, **kw)  # noqa: E731
        ok = {"code": "ok", "message": ""}
        if host == "oauth2.googleapis.com":
            return j({"access_token": "yt-access", "refresh_token": "yt-refresh", "expires_in": 3600})
        if path == "/youtube/v3/channels":
            return j({"items": [{"id": "UC1", "snippet": {"title": "Dana Talks"}}]})
        if path == "/upload/youtube/v3/videos":
            return httpx.Response(200, headers={"Location": "https://www.googleapis.com/upload/session/1"})
        if path == "/upload/session/1":
            return j({"id": "abc123"})
        if path == "/v2/oauth/token/":
            return j({"access_token": "tt-access", "refresh_token": "tt-refresh", "expires_in": 86400,
                      "refresh_expires_in": 31536000, "open_id": "open1"})
        if path == "/v2/user/info/":
            return j({"data": {"user": {"display_name": "dana"}}, "error": ok})
        if path == "/v2/post/publish/creator_info/query/":
            return j({"data": {"privacy_level_options": self.tiktok_privacy}, "error": ok})
        if path == "/v2/post/publish/video/init/":
            return j({"data": {"publish_id": "p1", "upload_url": "https://open-upload.tiktokapis.com/up/1"},
                      "error": ok})
        if host == "open-upload.tiktokapis.com":
            return httpx.Response(201)
        if path == "/v2/post/publish/status/fetch/":
            self.polls += 1
            st = "PROCESSING_UPLOAD" if self.polls < 2 else "PUBLISH_COMPLETE"
            return j({"data": {"status": st, "publicaly_available_post_id": [777]}, "error": ok})
        if path == "/oauth/access_token":
            return j({"access_token": "ig-short", "user_id": 42})
        if path == "/access_token":
            return j({"access_token": "ig-long", "expires_in": 5184000})
        if path == "/v21.0/me":
            return j({"user_id": 42, "username": "dana.ig"})
        if path == "/v21.0/42/media":
            return j({"id": "c9", "uri": "https://rupload.facebook.com/ig-api-upload/v21.0/c9"})
        if host == "rupload.facebook.com":
            return j({"success": True})
        if path == "/v21.0/c9":
            self.polls += 1
            return j({"status_code": "IN_PROGRESS" if self.polls < 2 else "FINISHED"})
        if path == "/v21.0/42/media_publish":
            return j({"id": "m5"})
        if path == "/v21.0/m5":
            return j({"permalink": "https://www.instagram.com/reel/XYZ/"})
        return httpx.Response(404, json={"error": {"message": f"unexpected {req.method} {req.url}"}})

    def find(self, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]


@pytest.fixture
def platforms(monkeypatch):
    for p in publish.PLATFORMS.values():
        monkeypatch.setenv(p.id_env, f"{p.id}-id")
        monkeypatch.setenv(p.secret_env, f"{p.id}-secret")
    monkeypatch.setattr(publish, "_sleep", lambda s: None)
    fake = FakePlatforms()
    monkeypatch.setattr(publish, "_client", fake.client)
    return fake


def connect_all(fake):
    for pid in publish.PLATFORMS:
        url = publish.auth_url(pid, f"https://clipper.example/api/accounts/{pid}/callback")
        state = dict(httpx.URL(url).params)["state"]
        assert publish.check_state(pid, state) and not publish.check_state(pid, state)  # one use only
        publish.connect(pid, "code", "https://clipper.example/cb", fake.client())


def test_connect_accounts(platforms, empty_library):
    yt = httpx.URL(publish.auth_url("youtube", "https://x/cb")).params
    assert yt["access_type"] == "offline" and "youtube.upload" in yt["scope"] and yt["client_id"] == "youtube-id"
    assert httpx.URL(publish.auth_url("tiktok", "https://x/cb")).params["client_key"] == "tiktok-id"
    assert not publish.check_state("tiktok", "forged")
    connect_all(platforms)
    status = {a["id"]: a for a in publish.accounts_status()}
    assert {k: v["name"] for k, v in status.items()} == {"youtube": "Dana Talks", "tiktok": "dana",
                                                        "instagram": "dana.ig"}
    assert "access_token" not in json.dumps(status)  # tokens never leave the server
    assert publish.load_accounts()["instagram"]["access_token"] == "ig-long"  # the long-lived one
    assert oct(os.stat(publish.ACCOUNTS_FILE).st_mode & 0o777) == "0o600"
    os.environ.pop("CLIPPER_TIKTOK_CLIENT_KEY")
    with pytest.raises(publish.PublishError, match="CLIPPER_TIKTOK_CLIENT_KEY"):
        publish.auth_url("tiktok", "https://x/cb")


def test_expired_tokens_are_refreshed(platforms, empty_library):
    connect_all(platforms)
    acc = publish.load_accounts()["youtube"]
    acc.update(access_token="old", expires_at=time.time() - 10)
    publish.save_account("youtube", acc)
    assert publish.token("youtube", platforms.client())["access_token"] == "yt-access"
    assert publish.load_accounts()["youtube"]["expires_at"] > time.time() + 3000
    tt = publish.load_accounts()["tiktok"]
    tt.update(expires_at=0, refresh_expires_at=0)
    publish.save_account("tiktok", tt)
    with pytest.raises(publish.PublishError, match="connect the account again") as e:
        publish.token("tiktok", platforms.client())
    assert not e.value.retry
    publish.save_account("tiktok", None)
    with pytest.raises(publish.PublishError, match="No TikTok account"):
        publish.token("tiktok", platforms.client())


def test_publishers(platforms, empty_library, tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(os.urandom(3500))
    post = {"caption": "Talent is a myth\n\n#success #mindset", "title": "Talent is a myth",
            "hashtags": ["success", "mindset"]}
    connect_all(platforms)
    c = platforms.client()
    accs = publish.load_accounts()

    assert publish.publish_youtube(c, accs["youtube"], video, post) == "https://youtube.com/shorts/abc123"
    meta = json.loads(platforms.find("/upload/youtube/v3/videos")[0].content)
    assert meta["snippet"]["title"] == "Talent is a myth #Shorts" and meta["status"]["privacyStatus"] == "public"
    assert len(platforms.find("/upload/session/1")[0].content) == 3500

    monkeypatch.setattr(publish, "TIKTOK_CHUNK", 1000)  # 3500 bytes: chunks of 1000, 1000, 1500
    url = publish.publish_tiktok(c, accs["tiktok"], video, post)
    assert url == "https://www.tiktok.com/@dana/video/777"
    init = json.loads(platforms.find("/v2/post/publish/video/init/")[0].content)
    assert init["source_info"] == {"source": "FILE_UPLOAD", "video_size": 3500, "chunk_size": 1000,
                                   "total_chunk_count": 3}
    ups = platforms.find("/up/1")
    assert [r.headers["content-range"] for r in ups] == ["bytes 0-999/3500", "bytes 1000-1999/3500",
                                                         "bytes 2000-3499/3500"]
    assert b"".join(r.content for r in ups) == video.read_bytes()
    platforms.tiktok_privacy, platforms.polls = ["SELF_ONLY"], 0  # an app TikTok hasn't audited
    assert publish.publish_tiktok(c, accs["tiktok"], video, post).endswith("#private")
    assert json.loads(platforms.find("/v2/post/publish/video/init/")[-1].content)[
        "post_info"]["privacy_level"] == "SELF_ONLY"

    platforms.polls = 0
    assert publish.publish_instagram(c, accs["instagram"], video, post) == "https://www.instagram.com/reel/XYZ/"
    up = [r for r in platforms.requests if r.url.host == "rupload.facebook.com"][0]
    assert up.headers["authorization"] == "OAuth ig-long" and up.headers["file_size"] == "3500"
    assert dict(platforms.find("/v21.0/42/media")[0].url.params)["media_type"] == "REELS"


def make_job(finished_job, jobs: Path, job_id="abc123", status="done") -> dict:
    shutil.copytree(finished_job, jobs / job_id)
    manifest = pipeline.load_manifest(jobs / job_id)
    job = {"id": job_id, "created": 1.0, "source": "x", "label": "x", "status": status, "stage": "Done",
           "progress": 1.0, "settings": manifest["settings"], "clips": manifest["clips"], "error": None}
    (jobs / job_id / "job.json").write_text(json.dumps(job))
    return job


def test_run_due_publishes_retries_and_gives_up(platforms, empty_library, finished_job, tmp_path_factory):
    jobs = tmp_path_factory.mktemp("jobs")
    job = make_job(finished_job, jobs)
    connect_all(platforms)
    clip = {**job["clips"][0], "id": job["clips"][0]["id"]}
    later = publish.add_posts("abc123", [clip], ["youtube"], time.time() + 3600)
    posts = publish.add_posts("abc123", [clip], ["youtube", "tiktok", "instagram"], 0)
    assert posts[0]["caption"] == "First\n\n#a" and all(p["next_try"] <= time.time() for p in posts)
    platforms.fail["/v2/post/publish/video/init/"] = httpx.Response(503, text="busy")
    platforms.fail["/v21.0/42/media"] = httpx.Response(400, json={"error": {"message": "Bad caption"}})
    done = {p["platform"]: p for p in publish.run_due(jobs, client=platforms.client())}
    assert done["youtube"]["status"] == "published" and done["youtube"]["url"].startswith("https://youtube.com/")
    assert done["tiktok"]["status"] == "scheduled" and done["tiktok"]["next_try"] > time.time() + 60
    assert "503" in done["tiktok"]["error"] and done["tiktok"]["attempts"] == 1
    assert done["instagram"]["status"] == "failed" and "Bad caption" in done["instagram"]["error"]
    assert {p["id"] for p in publish.load_schedule() if p["status"] == "scheduled"} == {
        later[0]["id"], done["tiktok"]["id"]}  # the later post wasn't touched
    # Retried when due, it goes out; the uploaded file is the clip's current version.
    publish.update_post(done["tiktok"]["id"], next_try=0)
    again = publish.run_due(jobs, client=platforms.client())
    assert [p["status"] for p in again] == ["published"] and again[0]["attempts"] == 2
    # Network errors are retried up to MAX_ATTEMPTS, then the post fails.
    post = publish.add_posts("abc123", [clip], ["youtube"], 0)[0]
    broken = httpx.Client(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down"))))
    for _ in range(publish.MAX_ATTEMPTS):
        publish.update_post(post["id"], next_try=0)
        result = publish.run_due(jobs, client=broken)[0]
    assert result["status"] == "failed" and result["attempts"] == publish.MAX_ATTEMPTS
    # A clip being re-rendered waits without using up an attempt.
    j = json.loads((jobs / "abc123" / "job.json").read_text())
    j["clips"][0]["rendering"] = True
    (jobs / "abc123" / "job.json").write_text(json.dumps(j))
    post = publish.add_posts("abc123", [clip], ["youtube"], 0)[0]
    waiting = publish.run_due(jobs, client=platforms.client())[0]
    assert waiting["status"] == "scheduled" and waiting["attempts"] == 0
    # After a crash mid-upload, the post isn't retried on its own (it may have gone out).
    publish.update_post(post["id"], status="publishing")
    publish.recover()
    stuck = [p for p in publish.load_schedule() if p["id"] == post["id"]][0]
    assert stuck["status"] == "failed" and "posted twice" in stuck["error"]


def test_add_posts_spreads_clips(empty_library):
    clips = [{"id": f"clip_0{i}", "title": f"T{i}", "hashtags": ["x"]} for i in range(3)]
    t0 = time.time() + 7200
    posts = publish.add_posts("j", clips, ["youtube", "tiktok"], t0, every_hours=24, caption="ignored")
    assert [(p["clip_id"], p["platform"]) for p in posts][:3] == [
        ("clip_00", "youtube"), ("clip_00", "tiktok"), ("clip_01", "youtube")]
    assert posts[2]["publish_at"] == pytest.approx(t0 + 86400) and posts[4]["publish_at"] == pytest.approx(t0 + 172800)
    assert posts[0]["caption"] == "T0\n\n#x"  # with several clips, each keeps its own caption


def test_server_publishing(platforms, empty_library, finished_job, tmp_path_factory, monkeypatch):
    from fastapi.testclient import TestClient
    import clipper.server as server
    jobs = tmp_path_factory.mktemp("jobs")
    monkeypatch.setattr(server, "JOBS_DIR", jobs)
    make_job(finished_job, jobs)
    make_job(finished_job, jobs, "busy1", status="running")
    monkeypatch.setattr(server._queue, "put", lambda task: None)
    with TestClient(server.app, follow_redirects=False) as c:
        accts = c.get("/api/accounts").json()
        assert [a["connected"] for a in accts] == [False] * 3 and all(a["configured"] for a in accts)
        r = c.get("/api/accounts/youtube/connect")
        assert r.status_code == 307 and r.headers["location"].startswith("https://accounts.google.com/")
        loc = httpx.URL(r.headers["location"])
        assert loc.params["redirect_uri"] == "http://testserver/api/accounts/youtube/callback"
        assert c.get("/api/accounts/youtube/callback?code=x&state=forged").status_code == 400
        r = c.get(f"/api/accounts/youtube/callback?code=x&state={loc.params['state']}")
        assert r.status_code == 200 and "Dana Talks" in r.text
        assert c.get("/api/accounts/myspace/connect").status_code == 404

        when = "2027-03-02T18:00:00+01:00"
        base = {"job_id": "abc123", "clips": ["clip_01"], "platforms": ["youtube"], "publish_at": when}
        assert c.post("/api/schedule", json={**base, "job_id": "busy1"}).status_code == 409
        assert c.post("/api/schedule", json={**base, "publish_at": "2031-01-01T00:00:00Z"}).status_code == 400
        assert c.post("/api/schedule", json={**base, "clips": ["clip_99"]}).status_code == 404
        assert c.post("/api/schedule", json={**base, "platforms": ["tiktok"]}).status_code == 400  # not connected
        assert c.post("/api/schedule", json={**base, "publish_at": "2027-03-02T18:00:00"}).status_code == 400
        r = c.post("/api/schedule", json={**base, "caption": "Hi #there", "title": "My title"})
        assert r.status_code == 200, r.text
        posts = r.json()
        assert posts[0]["publish_at"] == pytest.approx(1804006800) and posts[0]["caption"] == "Hi #there"
        pid = posts[0]["id"]
        moved = c.patch(f"/api/schedule/{pid}", json={"publish_at": "2027-03-03T09:00:00Z"}).json()
        assert moved["publish_at"] == pytest.approx(1804064400) and moved["next_try"] == moved["publish_at"]
        assert c.delete(f"/api/schedule/{pid}").json()["status"] == "cancelled"
        assert c.patch(f"/api/schedule/{pid}", json={"caption": "x"}).status_code == 409
        assert c.post(f"/api/schedule/{pid}/retry").json()["status"] == "scheduled"
        assert c.delete("/api/schedule/nope").status_code == 404
        assert [p["id"] for p in c.get("/api/schedule").json()] == [pid]
        assert c.delete("/api/accounts/youtube").json()[0]["connected"] is False


# --- Fixes from the first real end-to-end run ---------------------------------------

class FaceByBrightness:
    """Fake detector: one face on the left in dark shots, on the right in bright ones."""
    net = True

    def faces(self, frame):
        x = 300.0 if frame.mean() < 100 else 980.0
        return [(x, 360.0, 9000.0, 0.9)]


def test_camera_jumps_at_a_shot_change(tmp_path):
    clip = tmp_path / "cut.mp4"
    frames = np.concatenate([np.full((90, 720, 1280, 3), 40, np.uint8),     # 3 s dark shot
                             np.full((90, 720, 1280, 3), 200, np.uint8)])   # hard cut to a bright one
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(clip)], input=frames.tobytes(), check=True)
    plan = reframe.plan_layout(clip, 30.0, 1280, 720, 404, 1080, 1920, FaceByBrightness(), "single")
    assert plan.shot_cuts == [90]
    assert abs(plan.cam[85] - 300) < 5           # on the first face until the cut...
    assert abs(plan.cam[90] - 980) < 5           # ...and on the new one from the very first frame after it
    assert np.all(np.abs(np.diff(plan.cam[:90])) < 1) and np.all(np.abs(np.diff(plan.cam[91:])) < 1)
    assert reframe.is_cut(None, reframe._signature(frames[0])) is False


def test_progress_is_throttled(monkeypatch):
    calls, now = [], [0.0]
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: now[0])
    report = pipeline._throttled(lambda m, f: calls.append((m, f)), every=0.5)
    for k in range(100):          # 100 updates in 1 s
        now[0] = k / 100
        report("Identifying speakers", 0.45 + k / 1000)
    report("Rendering clip 1 of 3", 0.6)   # a new stage always gets through
    report("Done", 1.0)
    assert 2 <= len([c for c in calls if c[0] == "Identifying speakers"]) <= 3
    assert calls[-2:] == [("Rendering clip 1 of 3", 0.6), ("Done", 1.0)]


def test_lexicon_skips_negations():
    words = [Word(i * 1.0, i * 1.0 + 0.8, t) for i, t in enumerate("we never failed at success".split())]
    assert [(m.text, m.emoji) for m in emphasis.auto_marks(words)] == [("success", "🏆")]
