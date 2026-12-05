"""Web app: submit a video (upload or URL), watch progress, preview, edit and download clips.

Jobs (full runs, and re-renders after a clip is edited) run one at a time in a
background worker thread; state lives in data/jobs/<id>/job.json so it
survives a restart.
"""

from __future__ import annotations

import json
import queue
import time
import re
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .config import DATA_DIR, LAYOUTS, ClipSettings
from .styles import PRESETS
import os
from datetime import datetime

from . import media, pipeline, publish
from .pipeline import run

JOBS_DIR = DATA_DIR / "jobs"
STATIC = Path(__file__).parent / "static"
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

_queue: "queue.Queue[tuple]" = queue.Queue()  # ("run", job_id) or ("edit", job_id, clip_id, edit)
_lock = threading.Lock()


def _job_path(job_id: str) -> Path:
    if not job_id.isalnum():
        raise HTTPException(404)
    return JOBS_DIR / job_id / "job.json"


def _read(job_id: str) -> dict:
    path = _job_path(job_id)
    if not path.exists():
        raise HTTPException(404, "No such job")
    return json.loads(path.read_text())


def _update(job_id: str, **fields) -> None:
    with _lock:
        path = _job_path(job_id)
        job = json.loads(path.read_text())
        job.update(fields)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, indent=2, ensure_ascii=False))
        tmp.replace(path)


def _set_clip(job_id: str, clip_id: str, **fields) -> None:
    """Update one clip's entry in job.json (e.g. its rendering flag)."""
    with _lock:
        path = _job_path(job_id)
        job = json.loads(path.read_text())
        for clip in job["clips"]:
            if pipeline.clip_id_of(clip) == clip_id:
                clip.update(fields)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, indent=2, ensure_ascii=False))
        tmp.replace(path)


def _run_job(job_id: str) -> None:
    job = _read(job_id)
    try:
        _update(job_id, status="running")
        manifest = run(
            job["source"], JOBS_DIR / job_id, ClipSettings.from_dict(job["settings"]),
            on_progress=lambda msg, frac: _update(job_id, stage=msg, progress=round(frac, 3)),
        )
        _update(job_id, status="done", stage="Done", progress=1.0, clips=manifest["clips"])
    except Exception as exc:
        traceback.print_exc()
        _update(job_id, status="error", stage="Failed", error=str(exc))


def _edit_clip(job_id: str, clip_id: str, edit: dict) -> None:
    try:
        new = pipeline.rerender(JOBS_DIR / job_id, clip_id, **edit)
        with _lock:
            path = _job_path(job_id)
            job = json.loads(path.read_text())
            job["clips"] = [new if pipeline.clip_id_of(c) == clip_id else c for c in job["clips"]]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=2, ensure_ascii=False))
            tmp.replace(path)
    except Exception as exc:
        traceback.print_exc()
        _set_clip(job_id, clip_id, rendering=False, edit_error=str(exc))


def _worker() -> None:
    while True:
        task = _queue.get()
        try:
            if task[0] == "run":
                _run_job(task[1])
            else:
                _edit_clip(*task[1:])
        finally:
            _queue.task_done()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(JOBS_DIR.glob("*/job.json")):
        job = json.loads(path.read_text())
        if job.get("status") in ("queued", "running"):
            _queue.put(("run", job["id"]))  # re-queue runs interrupted by a restart
        for clip in job.get("clips", []):
            if clip.get("rendering"):  # edits interrupted by a restart: say so
                _set_clip(job["id"], pipeline.clip_id_of(clip), rendering=False,
                          edit_error="The server restarted before this edit finished; save it again.")
    threading.Thread(target=_worker, daemon=True).start()
    publish.recover()
    stop = threading.Event()
    if os.environ.get("CLIPPER_SCHEDULER", "1") != "0":
        threading.Thread(target=publish.scheduler, args=(JOBS_DIR, stop), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Clipper", lifespan=_lifespan)


@app.post("/api/jobs")
async def create_job(
    url: str = Form(""),
    file: UploadFile | None = File(None),
    num_clips: int = Form(5),
    min_duration: float = Form(20),
    max_duration: float = Form(60),
    prompt: str = Form(""),
    captions: bool = Form(True),
    reframe: bool = Form(True),
    layout: str = Form("auto"),
    num_speakers: int = Form(0),  # 0 = work it out
    caption_style: str = Form("bold"),
    caption_highlight: str = Form(""),  # empty = the style's colour
    speaker_colors: bool = Form(True),
    show_names: bool = Form(True),
    keywords: bool = Form(True),
    emojis: bool = Form(True),
    broll: bool = Form(True),
    music: bool = Form(True),
    music_mood: str = Form(""),   # empty = Claude picks per clip
    music_track: str = Form(""),  # empty = pick by mood
    names: str = Form(""),  # comma-separated, in speaker order
):
    if not url and not (file and file.filename):
        raise HTTPException(400, "Give a video URL or upload a file")
    if not 1 <= num_clips <= 20 or not 5 <= min_duration < max_duration <= 180:
        raise HTTPException(400, "Check the clip count and lengths")
    if caption_highlight and not re.fullmatch(r"#[0-9A-Fa-f]{6}", caption_highlight):
        raise HTTPException(400, "The highlight colour must look like #RRGGBB")
    if caption_style not in PRESETS:
        raise HTTPException(400, f"caption_style must be one of {', '.join(PRESETS)}")
    if not 0 <= num_speakers <= 10:
        raise HTTPException(400, "Number of speakers must be between 0 and 10")
    if layout not in LAYOUTS:
        raise HTTPException(400, f"layout must be one of {', '.join(LAYOUTS)}")
    if music_mood and music_mood not in (*media.MOODS, "none"):
        raise HTTPException(400, f"music_mood must be one of {', '.join(media.MOODS)} or none")
    if music_track and media.Library.load().track(music_track) is None:
        raise HTTPException(400, "No such music track in the library")

    job_id = uuid.uuid4().hex[:12]
    workdir = JOBS_DIR / job_id
    workdir.mkdir(parents=True)
    if file and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            shutil.rmtree(workdir)
            raise HTTPException(400, f"Unsupported file type {ext}")
        dest = workdir / f"upload{ext}"
        with dest.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        source, label = str(dest), file.filename
    else:
        if not url.startswith(("http://", "https://")):
            shutil.rmtree(workdir)
            raise HTTPException(400, "The URL must start with http:// or https://")
        source, label = url, url

    settings = ClipSettings(
        num_clips=num_clips, min_duration=min_duration, max_duration=max_duration,
        extra_instructions=prompt, captions=captions, reframe=reframe, layout=layout,
        num_speakers=num_speakers or None,
        caption_style=caption_style, caption_highlight=caption_highlight or None,
        speaker_colors=speaker_colors, keywords=keywords, emojis=emojis,
        broll=broll, music=music, music_mood=music_mood or None, music_track=music_track or None,
        show_names=show_names, speaker_names=[n.strip()[:40] for n in names.split(",")][:10] if names.strip() else [],
    )
    job = {"id": job_id, "created": time.time(), "source": source, "label": label, "status": "queued",
           "stage": "Waiting in queue", "progress": 0.0, "settings": settings.to_dict(),
           "clips": [], "error": None}
    (workdir / "job.json").write_text(json.dumps(job, indent=2))
    _queue.put(("run", job_id))
    return job


@app.get("/api/jobs")
def list_jobs():
    jobs = [json.loads(p.read_text()) for p in JOBS_DIR.glob("*/job.json")]
    return sorted(jobs, key=lambda j: j.get("created", 0), reverse=True)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _read(job_id)


@app.get("/api/jobs/{job_id}/files/{path:path}")
def get_file(job_id: str, path: str):
    _read(job_id)
    base = (JOBS_DIR / job_id).resolve()
    target = (base / path).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)


class MarkEdit(BaseModel):
    key: str = Field(pattern=r"^\d+\.\d\d$")  # word key
    emoji: str = Field("", max_length=16)


class ClipEdit(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    title: str | None = Field(None, max_length=100)
    caption_style: str | None = None  # "" = the project's style
    layout: str | None = None         # "" = the project's layout
    corrections: dict[str, str] = Field(default_factory=dict)  # word key -> text ("" hides it)
    marks: list[MarkEdit] | None = Field(None, max_length=500)  # emphasised words; None = keep/auto
    broll: str | None = Field(None, pattern="^(on|off|)$")  # "" = the project's setting
    music: str | None = None    # library track, "none", or "" for the automatic choice


def _job_dir_done(job_id: str) -> Path:
    job = _read(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "Clips can be edited once the project has finished")
    return JOBS_DIR / job_id


@app.get("/api/jobs/{job_id}/clips/{clip_id}/editor")
def clip_editor(job_id: str, clip_id: str):
    try:
        return pipeline.editor_data(_job_dir_done(job_id), clip_id)
    except KeyError:
        raise HTTPException(404, "No such clip")


@app.post("/api/jobs/{job_id}/clips/{clip_id}")
def edit_clip(job_id: str, clip_id: str, edit: ClipEdit):
    workdir = _job_dir_done(job_id)
    manifest = pipeline.load_manifest(workdir)
    try:
        pipeline.find_clip(manifest, clip_id)
    except KeyError:
        raise HTTPException(404, "No such clip")
    job_clip = next((c for c in _read(job_id)["clips"] if pipeline.clip_id_of(c) == clip_id), {})
    if job_clip.get("rendering"):
        raise HTTPException(409, "This clip is already being re-rendered")
    length = min(edit.end, manifest["duration"]) - edit.start
    if not pipeline.MIN_CLIP <= length <= pipeline.MAX_CLIP:
        raise HTTPException(400, f"A clip must be between {pipeline.MIN_CLIP:.0f} and "
                                 f"{pipeline.MAX_CLIP:.0f} seconds long")
    if edit.caption_style and edit.caption_style not in PRESETS:
        raise HTTPException(400, f"caption_style must be one of {', '.join(PRESETS)}")
    if edit.layout and edit.layout not in LAYOUTS:
        raise HTTPException(400, f"layout must be one of {', '.join(LAYOUTS)}")
    if edit.music and edit.music != "none" and media.Library.load().track(edit.music) is None:
        raise HTTPException(400, "No such music track in the library")
    if len(edit.corrections) > 2000 or any(
            not re.fullmatch(r"\d+\.\d\d", k) or len(v) > 60 for k, v in edit.corrections.items()):
        raise HTTPException(400, "Each correction needs a word key like 12.34 and at most 60 characters")
    _set_clip(job_id, clip_id, rendering=True, edit_error=None)
    _queue.put(("edit", job_id, clip_id, edit.model_dump()))
    return {"status": "rendering"}


LIBRARY_KINDS = {"broll": media.VIDEO_EXT | media.IMAGE_EXT, "music": media.AUDIO_EXT}


@app.get("/api/library")
def get_library():
    return {**media.Library.load().describe(), "moods": list(media.MOODS),
            "pexels": bool(media.os.environ.get("PEXELS_API_KEY"))}


@app.post("/api/library/{kind}")
async def add_to_library(kind: str, file: UploadFile = File(...), tags: str = Form("")):
    """Add a B-roll file (tags: comma-separated) or a music track (tags: its mood)."""
    if kind not in LIBRARY_KINDS:
        raise HTTPException(404)
    name = re.sub(r"[^\w.\- ]", "", Path(file.filename or "").name).strip()
    ext = Path(name).suffix.lower()
    if not name or ext not in LIBRARY_KINDS[kind]:
        raise HTTPException(400, f"Supported files: {', '.join(sorted(LIBRARY_KINDS[kind]))}")
    tag_list = [t.strip()[:40] for t in tags.split(",") if t.strip()][:20]
    if kind == "music" and tag_list and tag_list[0] not in media.MOODS:
        raise HTTPException(400, f"Mood must be one of {', '.join(media.MOODS)}")
    folder = media.LIBRARY_DIR / kind
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    if tag_list:
        media.add_tags(dest, tag_list)
    return get_library()


@app.delete("/api/library/{kind}/{path:path}")
def remove_from_library(kind: str, path: str):
    if kind not in LIBRARY_KINDS:
        raise HTTPException(404)
    base = (media.LIBRARY_DIR / kind).resolve()
    target = (base / path).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(404)
    target.unlink()
    return get_library()


# --- Publishing -----------------------------------------------------------------

def _redirect_uri(request: Request, platform: str) -> str:
    base = os.environ.get("CLIPPER_PUBLIC_URL") or str(request.base_url)
    return f"{base.rstrip('/')}/api/accounts/{platform}/callback"


def _platform(platform: str) -> str:
    if platform not in publish.PLATFORMS:
        raise HTTPException(404, "No such platform")
    return platform


@app.get("/api/accounts")
def list_accounts():
    return publish.accounts_status()


@app.get("/api/accounts/{platform}/connect")
def connect_account(platform: str, request: Request):
    try:
        return RedirectResponse(publish.auth_url(_platform(platform), _redirect_uri(request, platform)))
    except publish.PublishError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/accounts/{platform}/callback")
def account_callback(platform: str, request: Request, code: str = "", state: str = "", error: str = ""):
    _platform(platform)
    if error or not code:
        return _done_page(f"Not connected: {error or 'no authorisation code'}")
    if not publish.check_state(platform, state):
        return _done_page("Not connected: the sign-in link expired or didn't come from this app. Try again.")
    try:
        acc = publish.connect(platform, code, _redirect_uri(request, platform))
    except Exception as exc:
        return _done_page(f"Not connected: {exc}")
    return _done_page(f"Connected {publish.PLATFORMS[platform].label} as {acc.get('name')}.", ok=True)


def _done_page(message: str, ok: bool = False) -> HTMLResponse:
    from html import escape
    return HTMLResponse(
        f"<!doctype html><meta charset=utf-8><title>Clipper</title>"
        f"<body style='font-family:system-ui;background:#0e0f13;color:#eee;padding:40px'>"
        f"<p>{escape(message)}</p><p><a style='color:#ffe600' href='/'>Back to Clipper</a></p>"
        + ("<script>setTimeout(()=>location.href='/',1500)</script>" if ok else ""), 200 if ok else 400)


@app.delete("/api/accounts/{platform}")
def disconnect_account(platform: str):
    publish.save_account(_platform(platform), None)
    return publish.accounts_status()


class ScheduleRequest(BaseModel):
    job_id: str
    clips: list[str] = Field(min_length=1, max_length=50)
    platforms: list[str] = Field(min_length=1)
    publish_at: datetime | None = None       # with a time zone; None = now
    every_hours: float = Field(0, ge=0, le=24 * 30)
    caption: str | None = Field(None, max_length=5000)
    title: str | None = Field(None, max_length=100)


@app.get("/api/schedule")
def list_schedule():
    return sorted(publish.load_schedule(), key=lambda p: p["publish_at"])


@app.post("/api/schedule")
def schedule_posts(req: ScheduleRequest):
    job = _read(req.job_id)
    if job["status"] != "done":
        raise HTTPException(409, "Clips can be scheduled once the project has finished")
    by_id = {pipeline.clip_id_of(c): {**c, "id": pipeline.clip_id_of(c)} for c in job["clips"]}
    missing = [c for c in req.clips if c not in by_id]
    if missing:
        raise HTTPException(404, f"No such clip: {', '.join(missing)}")
    connected = {a["id"] for a in publish.accounts_status() if a["connected"]}
    for p in req.platforms:
        if p not in publish.PLATFORMS:
            raise HTTPException(400, f"Unknown platform {p}")
        if p not in connected:
            raise HTTPException(400, f"Connect a {publish.PLATFORMS[p].label} account first")
    if req.publish_at is not None and req.publish_at.tzinfo is None:
        raise HTTPException(400, "publish_at needs a time zone, e.g. 2026-12-24T18:00:00+01:00")
    at = req.publish_at.timestamp() if req.publish_at else time.time()
    if at > time.time() + 365 * 86400:
        raise HTTPException(400, "Schedule at most a year ahead")
    clips = [by_id[c] for c in req.clips]
    return publish.add_posts(req.job_id, clips, list(dict.fromkeys(req.platforms)), at,
                             req.every_hours, req.caption, req.title)


class PostUpdate(BaseModel):
    publish_at: datetime | None = None
    caption: str | None = Field(None, max_length=5000)


@app.patch("/api/schedule/{post_id}")
def reschedule(post_id: str, upd: PostUpdate):
    fields = {}
    if upd.publish_at is not None:
        if upd.publish_at.tzinfo is None:
            raise HTTPException(400, "publish_at needs a time zone")
        fields["publish_at"] = fields["next_try"] = max(time.time(), upd.publish_at.timestamp())
    if upd.caption is not None:
        fields["caption"] = upd.caption
    return _change_post(post_id, ("scheduled",), **fields)


@app.delete("/api/schedule/{post_id}")
def cancel_post(post_id: str):
    return _change_post(post_id, ("scheduled", "failed"), status="cancelled")


@app.post("/api/schedule/{post_id}/retry")
def retry_post(post_id: str):
    return _change_post(post_id, ("failed", "cancelled"), status="scheduled", next_try=time.time(),
                        attempts=0, error=None)


def _change_post(post_id: str, allowed: tuple[str, ...], **fields) -> dict:
    try:
        return publish.update_post(post_id, allowed, **fields)
    except KeyError:
        raise HTTPException(404, "No such post")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/styles")
def list_styles():
    return [{"id": k, "label": v.label, "highlight": v.highlight} for k, v in PRESETS.items()]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
