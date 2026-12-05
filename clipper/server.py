"""Web app: submit a video (upload or URL), watch progress, preview and download clips.

Jobs run one at a time in a background worker thread; state lives in
data/jobs/<id>/job.json so it survives a restart.
"""

from __future__ import annotations

import json
import queue
import re
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import DATA_DIR, LAYOUTS, ClipSettings
from .styles import PRESETS
from .pipeline import run

JOBS_DIR = DATA_DIR / "jobs"
STATIC = Path(__file__).parent / "static"
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

app = FastAPI(title="Clipper")
_queue: "queue.Queue[str]" = queue.Queue()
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


def _worker() -> None:
    while True:
        job_id = _queue.get()
        job = _read(job_id)
        workdir = JOBS_DIR / job_id
        try:
            _update(job_id, status="running")
            manifest = run(
                job["source"], workdir, ClipSettings.from_dict(job["settings"]),
                on_progress=lambda msg, frac: _update(job_id, stage=msg, progress=round(frac, 3)),
            )
            _update(job_id, status="done", stage="Done", progress=1.0, clips=manifest["clips"])
        except Exception as exc:
            traceback.print_exc()
            _update(job_id, status="error", stage="Failed", error=str(exc))
        finally:
            _queue.task_done()


@app.on_event("startup")
def _start() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # Re-queue jobs interrupted by a restart.
    for path in sorted(JOBS_DIR.glob("*/job.json")):
        job = json.loads(path.read_text())
        if job.get("status") in ("queued", "running"):
            _queue.put(job["id"])
    threading.Thread(target=_worker, daemon=True).start()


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
        speaker_colors=speaker_colors,
        show_names=show_names, speaker_names=[n.strip()[:40] for n in names.split(",")][:10] if names.strip() else [],
    )
    job = {"id": job_id, "source": source, "label": label, "status": "queued",
           "stage": "Waiting in queue", "progress": 0.0, "settings": settings.to_dict(),
           "clips": [], "error": None}
    (workdir / "job.json").write_text(json.dumps(job, indent=2))
    _queue.put(job_id)
    return job


@app.get("/api/jobs")
def list_jobs():
    jobs = [json.loads(p.read_text()) for p in JOBS_DIR.glob("*/job.json")]
    return sorted(jobs, key=lambda j: (JOBS_DIR / j["id"] / "job.json").stat().st_mtime, reverse=True)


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


@app.get("/api/styles")
def list_styles():
    return [{"id": k, "label": v.label, "highlight": v.highlight} for k, v in PRESETS.items()]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
