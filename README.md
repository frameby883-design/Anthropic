# Clipper

Turn a long video (podcast, interview, talk, stream) into short vertical clips
ready for TikTok, YouTube Shorts and Reels, in the spirit of tools like Opus Clip.

**Pipeline**

1. **Ingest**: a local file or a URL (downloaded with yt-dlp).
2. **Transcribe**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) runs locally and gives word-level timestamps (it uses a GPU if one is available).
3. **Identify speakers**: speaker diarization (who speaks when) runs locally with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): the pyannote segmentation-3.0 model plus a WeSpeaker voice-embedding model, both ONNX, so it needs no PyTorch or Hugging Face token. Every word gets a speaker label. Use `--speakers N` if you know how many people talk, or `--no-diarize` to skip this step.
4. **Pick highlights**: Claude reads the timestamped transcript, labelled by speaker (S1, S2, ...), and returns the best self-contained moments as structured JSON, each with a title, hook, viral score (0-100), reason and hashtags. Clip edges are then snapped to word boundaries, and overlapping clips are dropped.
5. **Reframe**: OpenCV's YuNet face detector samples about 5 frames per second, and a virtual camera follows the main speaker into a 9:16 crop. A dead zone and easing keep it from jittering. If no face is found, it falls back to a centre crop.
   **Two people on camera:** when they are too far apart for one vertical crop, Clipper works out who is talking. It measures mouth movement from the face detector's mouth-corner landmarks, subtracts head movement, and checks it against speech in the audio. It then cuts to that person, and stacks both (left-hand speaker on top, captions on the seam) when both talk or it can't tell. The voices from diarization are matched to the left and right faces wherever lip movement is clear. After that, the audio decides who is talking, so it keeps working when someone turns away, and overlapping voices split the screen. During silences it stays on the last speaker. A decision needs about 0.6 s of evidence, and the framing holds for at least 2 s, so it doesn't flicker. `--layout` (or the selector in the web app) chooses `auto` (the default), `speaker` (always cut, never split), `split` (always split when two are on camera) or `single` (follow the main face, no speaker detection).
6. **Captions**: animated word-by-word captions are burned in through an ASS subtitle file. Pick a style preset with `--style` (or in the web app, which shows a preview): `bold` (the default: big uppercase, spoken word in colour), `marker` (spoken word on a block of colour), `karaoke` (words light up as they're said), `minimal` (classic subtitles), `neon` (glowing text) or `word` (one big word at a time). `--font` and `--highlight` override the preset. The presets use the Inter fonts; if a font isn't installed, ffmpeg falls back to a default font. When several people talk, each speaker's highlighted word gets their own colour: speaker 1 uses the style's highlight colour (or `--highlight`), then cyan, pink, green and so on. Colours stay the same across all clips from one video, and a caption line never mixes two speakers. Turn it off with `--no-speaker-colors`. When a speaker's name is known, a name tag in their colour appears for 2.5 s each time they start talking. It sits above the captions, or in that speaker's half of a split screen. Claude reads names from the transcript only when they are clear (someone introduces themselves or is addressed by name), and you can set names yourself with `--names "Dana Reyes,Sam"` (in order of appearance; leave one blank to let Claude find it). Hide the tags with `--no-names`.
   **Keywords and emoji:** Claude also marks the words that carry each clip (numbers, names, strong verbs, the punchline), quoted from the transcript, and suggests an emoji for some of them. Keywords stay in the style's keyword colour (green for `bold`), drawn slightly larger, for as long as their line is on screen. An emoji pops up above the captions for 1.4 s when its word is spoken. There are at most two emoji per 10 s, spaced at least 1.8 s apart, and none in serious moments. When Claude gave none, or for a clip from an older run, a built-in word list picks numbers and common words (money 💰, idea 💡, laugh 😂 and so on). Emoji are drawn with Pillow from a colour emoji font (Noto Color Emoji, Apple Color Emoji or Segoe UI Emoji, or set `CLIPPER_EMOJI_FONT`). Without one they are skipped. Turn these off with `--no-keywords` and `--no-emoji`, and change the colour with `--keyword-color`.
7. **B-roll and music beds**: Claude suggests B-roll for each clip. These are cutaways of 1.5-4 s, shown while the speaker describes something concrete, each with a short search query ("city traffic"). The queries are matched against the tags of your media library. When `PEXELS_API_KEY` is set, Pexels stock video fills the gaps: portrait clips are downloaded and cached in the library. Without Claude's suggestions, the clip's keywords are matched against the library instead. Cutaways fill the frame with a short crossfade, and video clips loop if they are too short. Stills get a slow zoom, and the captions stay on top. The pacing rules are: nothing in the first 1.5 s, at least 2 s of speaker between cutaways, and no more than 40% of a clip covered. Claude also picks a music mood for each clip, or "none" for serious moments. A library track with that mood (or any track) loops under the voice. It fades in and out and is ducked with a sidechain compressor whenever someone speaks.
   The library lives in `data/library` (`CLIPPER_LIBRARY_DIR`). Put footage and images in `broll/`; tags come from the file name (`city-night-traffic.mp4`) and an optional `tags.json`. Put tracks in `music/`; the mood comes from a sub-folder (`music/upbeat/`), a mood word in the file name, or `tags.json`. The moods are upbeat, chill, inspiring, dramatic, funny, emotional and tense. The web app has a library panel for uploading and removing files. Options: `--no-broll`, `--no-music`, `--music-mood`, `--music-track` and `--music-volume`. Only use footage and music you have the rights to.
8. **Output**: 1080x1920 H.264 MP4s plus thumbnails and a `clips.json` manifest.
9. **Edit** (web app): every clip has an **Edit** button that opens the clip editor. It shows the source video and a timeline, plus the transcript around the clip, starting 60 s before it and ending 60 s after. You can:
   - Trim the clip by dragging the timeline handles, by typing times, with ±½ s nudges or with "Here" (the playhead). You can also click a word and use "Start clip here" or "End clip after this", which snaps to the word.
   - Preview just the selected range.
   - Fix a misheard word by double-clicking it. Clearing a word hides it from the captions. Fixes are saved in `corrections.json` and apply to every clip from that video that is rendered later.
   - Emphasise a word or remove its emphasis, and give it an emoji or take one away.
   - Rename the clip.
   - Give the clip its own caption style or two-speaker layout, different from the project's.
   - Turn B-roll on or off for the clip, and choose its music track or no music.

   **Save and re-render** renders only that clip, in the background, under a new versioned file name (`clip_01.v2.mp4`). The old files are deleted once the new ones are ready, so a half-written file is never served. Score, hook and hashtags are kept.

## Setup

You need Python 3.10+ and ffmpeg (built with libass, which most builds include).

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Claude credentials: `ant auth login` (or set `ANTHROPIC_API_KEY`).

The first run downloads the Whisper model (from Hugging Face), the face model
(from the OpenCV model zoo on GitHub) and the diarization models (from the
sherpa-onnx releases on GitHub) into `data/models/`.

## Use it

Web app (upload or paste a link, watch progress, then preview, edit, download and copy captions):

```bash
python -m clipper serve
```

Then open http://127.0.0.1:8000.

Command line:

```bash
python -m clipper "https://www.youtube.com/watch?v=..." -n 5 --min 20 --max 60 --prompt "focus on the funniest moments"
```

Run `python -m clipper --help` for every option: Whisper model size, language, layout, font, highlight colour, `--no-reframe` and `--no-captions`.

Environment variables: `CLIPPER_DATA_DIR`, `CLIPPER_MODELS_DIR`, `CLIPPER_WHISPER_MODEL`, `CLIPPER_CLAUDE_MODEL`, `CLIPPER_EMOJI_FONT`, `CLIPPER_LIBRARY_DIR`, `PEXELS_API_KEY` (optional).

## Tests

```bash
python -m pytest -q
```

The tests replace Whisper and Claude with fakes, so they need no network access
or API key. `CLIPPER_NETWORK_TESTS=1` also runs a real diarization test, which downloads the models. Rendering, captions and camera tracking all run for real.

## Layout

| File | Role |
|---|---|
| `clipper/ingest.py` | Download and probe the source |
| `clipper/transcribe.py` | faster-whisper transcription with word timestamps (cached per job) |
| `clipper/diarize.py` | Speaker diarization and word speaker labels (cached per job) |
| `clipper/highlights.py` | Claude prompt, structured output and clip refinement |
| `clipper/reframe.py` | Face detection and the smoothed virtual camera |
| `clipper/styles.py` | Caption style presets |
| `clipper/captions.py` | ASS karaoke-style captions |
| `clipper/emphasis.py` | Keyword and emoji choice, and drawing emoji onto frames |
| `clipper/media.py` | Media library, B-roll matching and compositing, Pexels, music bed mixing |
| `clipper/render.py` | Cut, crop, burn captions, encode |
| `clipper/pipeline.py` | Runs the stages end to end; re-renders one clip after an edit |
| `clipper/server.py`, `static/index.html` | Web app, clip editor and job queue |

## Roadmap ideas

- More editing: split or merge clips, add a clip by hand, undo to an earlier version
- Scheduled publishing to TikTok, YouTube and Instagram
- A GPU worker queue (Redis or Celery) and object storage for multiple users
