"""Choosing the best moments of a transcript with Claude."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import anthropic
from pydantic import BaseModel, Field

from .config import ClipSettings
from .transcribe import Segment, all_words

SYSTEM_PROMPT = """\
You are a senior short-form video editor. You turn long videos (podcasts, \
interviews, talks, streams) into vertical clips for TikTok, YouTube Shorts and \
Instagram Reels.

A great clip:
- opens with a hook in its first 3 seconds: a bold claim, a question, a \
surprising fact, conflict, or an emotional beat. Never start mid-sentence or \
on filler ("so", "um", "yeah, and").
- makes sense on its own, with no context from the rest of the video.
- has one clear idea or story with a payoff, and ends on a complete sentence, \
ideally a punchline, conclusion or cliffhanger.
- is something people would share, comment on, or rewatch.

You are given a transcript with timestamps in seconds. When there are several \
speakers, lines start with a speaker label (S1, S2, ...): use them to keep a \
question together with its answer and to avoid cutting a speaker off \
mid-point. Pick clip boundaries \
from those timestamps: start at the beginning of a sentence and end at the end \
of one. Clips must not overlap.

Also report each labelled speaker's name, but only when the transcript makes it \
clear: they introduce themselves, or someone addresses or introduces them by \
name. Otherwise leave the name empty. Never guess a name from context, voice \
or topic. Score each clip's viral potential from 0 to 100, \
honestly: most clips are 40-80, and only exceptional ones go above 90."""


class ClipChoice(BaseModel):
    start: float = Field(description="Clip start, in seconds from the start of the video")
    end: float = Field(description="Clip end, in seconds from the start of the video")
    title: str = Field(description="Short, catchy title for the clip, under 70 characters")
    hook: str = Field(description="The opening line that hooks the viewer, quoted from the transcript")
    score: int = Field(description="Viral potential from 0 to 100")
    reason: str = Field(description="One or two sentences on why this moment works")
    hashtags: list[str] = Field(description="3 to 5 relevant hashtags, without the # sign")


class SpeakerName(BaseModel):
    label: str = Field(description="Speaker label from the transcript, e.g. S1")
    name: str = Field(description="The speaker's name as said in the video, or an empty string if it is not clear")


class ClipChoices(BaseModel):
    clips: list[ClipChoice]
    speakers: list[SpeakerName] = Field(
        description="One entry per speaker label in the transcript; empty if there are no labels")


@dataclass
class Selection:
    clips: list["Highlight"]
    speaker_names: dict[int, str]  # diarized speaker number -> name, only where known


@dataclass
class Highlight:
    start: float
    end: float
    title: str
    hook: str
    score: int
    reason: str
    hashtags: list[str]

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


def format_transcript(segments: list[Segment]) -> str:
    """One line per segment, split where the speaker changes when speakers are known."""
    lines = []
    for s in segments:
        if not s.words or all(w.speaker is None for w in s.words):
            lines.append(f"[{s.start:.1f}-{s.end:.1f}] {s.text}")
            continue
        run = [s.words[0]]
        for w in s.words[1:] + [None]:
            if w is not None and w.speaker == run[0].speaker:
                run.append(w)
                continue
            who = f"S{run[0].speaker + 1}: " if run[0].speaker is not None else ""
            lines.append(f"[{run[0].start:.1f}-{run[-1].end:.1f}] {who}{' '.join(x.text for x in run)}")
            if w is not None:
                run = [w]
    return "\n".join(lines)


def find_highlights(segments: list[Segment], duration: float,
                    settings: ClipSettings, client: anthropic.Anthropic | None = None
                    ) -> Selection:
    if not segments:
        raise ValueError("The transcript is empty: no speech was found in this video.")
    client = client or anthropic.Anthropic()

    request = (
        f"Video length: {duration:.0f} seconds.\n"
        f"Find the {settings.num_clips} best clips. Each clip must be between "
        f"{settings.min_duration:.0f} and {settings.max_duration:.0f} seconds long. "
        "If the video does not have that many strong moments, return fewer.\n"
    )
    if settings.extra_instructions.strip():
        request += f"\nAdditional direction from the creator: {settings.extra_instructions.strip()}\n"
    request += f"\n<transcript>\n{format_transcript(segments)}\n</transcript>"

    response = client.beta.messages.parse(
        model=settings.claude_model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a request is declined, the API retries it on a fallback model
        thinking={"type": "adaptive"},
        output_config={"effort": settings.effort},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": request}],
        output_format=ClipChoices,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to process this transcript.")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise RuntimeError("Claude's answer was cut off; try asking for fewer clips.")

    raw = [
        Highlight(c.start, c.end, c.title.strip(), c.hook.strip(),
                  max(0, min(100, c.score)), c.reason.strip(),
                  [h.lstrip("#") for h in c.hashtags])
        for c in response.parsed_output.clips
    ]
    names = {}
    for sp in response.parsed_output.speakers:
        label, name = sp.label.strip().upper(), " ".join(sp.name.split())[:40]
        if name and label.startswith("S") and label[1:].isdigit() and int(label[1:]) >= 1:
            names[int(label[1:]) - 1] = name
    return Selection(refine(raw, segments, duration, settings), names)


def refine(clips: list[Highlight], segments: list[Segment], duration: float,
           settings: ClipSettings) -> list[Highlight]:
    """Snap clip edges to word boundaries, enforce length limits, drop overlaps."""
    words = all_words(segments)
    min_len = min(3.0, settings.min_duration)
    out: list[Highlight] = []
    for clip in sorted(clips, key=lambda c: c.score, reverse=True):
        start, end = max(0.0, clip.start), min(duration, clip.end)
        if end - start < min_len:
            continue
        if words:
            start = min(words, key=lambda w: abs(w.start - start)).start
            end = min(words, key=lambda w: abs(w.end - end)).end
            if end - start > settings.max_duration * 1.1:
                # Too long: end on the last word that still fits.
                fitting = [w for w in words if start < w.end <= start + settings.max_duration]
                if fitting:
                    end = fitting[-1].end
        # A little air before the first word and after the last one.
        start = max(0.0, start - 0.15)
        end = min(duration, end + 0.35)
        if end - start < min_len:
            continue
        if any(_overlap(start, end, o.start, o.end) > 0.3 for o in out):
            continue
        clip.start, clip.end = round(start, 2), round(end, 2)
        out.append(clip)
        if len(out) >= settings.num_clips:
            break
    return out


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    shorter = min(a1 - a0, b1 - b0)
    return inter / shorter if shorter > 0 else 0.0
