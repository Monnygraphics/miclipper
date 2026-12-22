"""MiClipper web server: queue clipping jobs, serve the UI and the rendered clips."""

import os
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cancel, guard, llm, pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("MICLIPPER_DATA", os.path.join(ROOT, "data", "jobs"))
STATIC = os.path.join(ROOT, "static")
os.makedirs(DATA, exist_ok=True)
# Uploads are buffered in the temp folder while they arrive; keep that next to the jobs, not on C:.
UPLOAD_TMP = os.path.join(os.path.dirname(os.path.abspath(DATA)), "tmp")
os.makedirs(UPLOAD_TMP, exist_ok=True)
tempfile.tempdir = UPLOAD_TMP

app = FastAPI(title="MiClipper", docs_url=None, redoc_url=None, openapi_url=None)
guard.add(app)
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg", ".wmv", ".3gp"}
MAX_PIECE = 64 * 1024 * 1024
MAX_UPLOAD = 30 * 1024 ** 3
work = queue.Queue()
tokens = {}      # job_dir -> cancel tokens of its queued or running work
active = None    # job_dir the worker is on right now
tokens_lock = threading.Lock()


def _enqueue(kind, job_dir, *args):
    token = threading.Event()
    with tokens_lock:
        tokens.setdefault(job_dir, []).append(token)
    work.put((kind, job_dir, args, token))


def _worker():
    # One job at a time: transcription and x264 already use every CPU core.
    global active
    while True:
        kind, job_dir, args, token = work.get()
        with tokens_lock:
            active = job_dir
        try:
            with cancel.scope(token):
                cancel.check()
                if kind == "job":
                    pipeline.run_job(job_dir)
                elif kind == "rerender":
                    pipeline.render_one(job_dir, *args)
        except cancel.Cancelled:
            pass  # the cancel request already recorded the new state
        except Exception:
            traceback.print_exc()
        finally:
            with tokens_lock:
                active = None
                tokens[job_dir].remove(token)
                if not tokens[job_dir]:
                    del tokens[job_dir]
            work.task_done()


threading.Thread(target=_worker, daemon=True).start()


def _upload_path(upload_id):
    if not re.fullmatch(r"[0-9a-f]{32}", upload_id):
        raise HTTPException(404, "Upload not found")
    return os.path.join(UPLOAD_TMP, upload_id + ".upload")


# Large videos arrive in pieces: tunnels refuse very large single requests, and one dropped
# piece can be sent again without restarting the whole upload.
@app.post("/api/uploads")
def start_upload():
    upload_id = uuid.uuid4().hex
    open(_upload_path(upload_id), "wb").close()
    return {"id": upload_id}


@app.put("/api/uploads/{upload_id}")
async def add_piece(upload_id: str, offset: int, request: Request):
    path = _upload_path(upload_id)
    if not os.path.isfile(path):
        raise HTTPException(404, "Upload not found")
    size = os.path.getsize(path)
    if offset < 0 or offset > size:
        raise HTTPException(409, "A piece is missing")
    piece = bytearray()
    async for chunk in request.stream():
        piece += chunk
        if len(piece) > MAX_PIECE:
            raise HTTPException(413, "Piece too large")
    if offset + len(piece) > MAX_UPLOAD or shutil.disk_usage(UPLOAD_TMP).free < len(piece) + 5 * 1024 ** 3:
        raise HTTPException(413, "Not enough room on the PC for this video")
    with open(path, "r+b") as f:  # writing at the offset makes a repeated piece harmless
        f.seek(offset)
        f.write(piece)
        f.truncate()
    return {"size": offset + len(piece)}


@app.delete("/api/uploads/{upload_id}")
def drop_upload(upload_id: str):
    path = _upload_path(upload_id)
    if os.path.isfile(path):
        os.remove(path)
    return {"ok": True}


@app.on_event("startup")
def _clear_old_uploads():
    for name in os.listdir(UPLOAD_TMP):
        path = os.path.join(UPLOAD_TMP, name)
        if name.endswith(".upload") and time.time() - os.path.getmtime(path) > 86400:
            os.remove(path)


def _job_dir(job_id):
    path = os.path.join(DATA, os.path.basename(job_id))
    if not os.path.isfile(os.path.join(path, "job.json")):
        raise HTTPException(404, "Job not found")
    return path


@app.on_event("startup")
def _resume_interrupted():
    # A server restart kills the worker mid-job; mark those jobs so the UI does not spin forever.
    for name in os.listdir(DATA):
        path = os.path.join(DATA, name)
        if os.path.isfile(os.path.join(path, "job.json")):
            job = pipeline.load_job(path)
            unfinished = job.get("status") in ("queued", "running")
            if unfinished or any(c.get("status") in ("queued", "rendering") for c in job.get("clips", [])):
                pipeline.mark_cancelled(path)  # no clip may stay "rendering" with nothing rendering it
            if unfinished:
                pipeline.update_job(path, status="error", message="Interrupted by a server restart. Press Retry.")


class KeyChanges(BaseModel):
    picker: str = "auto"
    keys: dict[str, str] = {}
    models: dict[str, str] = {}
    workspace: str = ""


def _key_status():
    providers = []
    for name, info in llm.KEYS.items():
        key, source = llm.lookup(name)
        providers.append({"id": name, "label": info["label"], "note": info["note"], "get": info["get"],
                          "set": bool(key), "source": source, "last4": key[-4:],
                          "model": llm.model_for(name), "default_model": info["model"],
                          "problem": llm.problem(name, key)})
    plans = [{"id": name, "label": info["label"], "signin": info["signin"], "get": info["get"],
              "installed": bool(shutil.which(info["command"]))} for name, info in llm.CLIS.items()]
    return {"picker": llm.picker(), "providers": providers, "plans": plans, "workspace": llm.workspace()}


@app.get("/api/keys")
def read_keys():
    return _key_status()


@app.post("/api/keys")
def save_keys(changes: KeyChanges):
    if changes.picker not in llm.PICKERS:
        raise HTTPException(400, "Unknown clip picker")
    pasted = {n: v.strip() for n, v in changes.keys.items() if n in llm.KEYS and v.strip()}
    if any(not re.fullmatch(r"[A-Za-z0-9_\-.]{20,300}", v) for v in pasted.values()):
        raise HTTPException(400, "That does not look like an API key")
    workspace = changes.workspace.strip()
    if workspace and not re.fullmatch(r"[A-Za-z0-9_\-]{5,100}", workspace):
        raise HTTPException(400, "That does not look like a workspace ID")
    models = {n: v.strip() for n, v in changes.models.items() if n in llm.KEYS}
    if any(v and not re.fullmatch(r"[A-Za-z0-9_\-./:~]{2,100}", v) for v in models.values()):
        raise HTTPException(400, "That does not look like a model name")
    for name, key in pasted.items():
        problem = llm.problem(name, key, workspace if name == "anthropic" else "")
        if problem:
            raise HTTPException(400, f"{llm.KEYS[name]['label']}: {problem}")
    if workspace and "anthropic" not in pasted:
        problem = llm.problem("anthropic", llm.get("anthropic"), workspace)
        if problem:
            raise HTTPException(400, f"Anthropic: {problem}")
    saved = {f"{n}_model": "" if v == llm.KEYS[n]["model"] else v for n, v in models.items()}
    if workspace:
        saved["workspace"] = workspace
    llm.save(picker=changes.picker, **pasted, **saved)
    return _key_status()


@app.get("/api/health")
def health():
    name = llm.active()
    return {
        "groq": pipeline.groq_available(),
        "selector": name,
        "selector_label": llm.label(name) if name else "",
        "caption_styles": list(pipeline.CAPTION_STYLES),
        "ytdlp": bool(shutil.which("yt-dlp")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
    }


@app.post("/api/jobs")
def create_job(  # plain def: copying a large upload must not freeze the other requests
    url: str = Form(""),
    file: UploadFile | None = File(None),
    upload_id: str = Form(""),
    filename: str = Form(""),
    max_clips: int = Form(20),
    min_len: int = Form(60),
    max_len: int = Form(150),
    layout: str = Form("smart"),
    aspect: str = Form("9:16"),
    two_people: str = Form("switch"),
    captions: bool = Form(True),
    caption_style: str = Form("pop"),
    hook_overlay: bool = Form(False),
    enhance_audio: bool = Form(True),
    focus: str = Form(""),
):
    url = url.strip()
    name = filename if upload_id else (file.filename if file else "")
    if not url and not name:
        raise HTTPException(400, "Paste a video link or upload a video")
    if url and not re.match(r"https?://", url, re.I):
        raise HTTPException(400, "The link must start with http:// or https://")
    name = os.path.basename(name.replace("\\", "/"))
    ext = os.path.splitext(name)[1].lower() or ".mp4"
    if not url and ext not in VIDEO_EXTS:
        raise HTTPException(400, "That file type is not a supported video")
    if not url and upload_id and not os.path.isfile(_upload_path(upload_id)):
        raise HTTPException(404, "Upload not found. Upload the video again.")
    if layout not in ("smart", "fit", "center", "original"):
        raise HTTPException(400, "Unknown layout")
    if aspect not in pipeline.ASPECTS:
        raise HTTPException(400, "Unknown aspect ratio")
    if two_people not in ("switch", "split"):
        raise HTTPException(400, "Unknown two-person mode")
    if caption_style not in pipeline.CAPTION_STYLES:
        raise HTTPException(400, "Unknown caption style")
    if min_len >= max_len:
        raise HTTPException(400, "Minimum length must be shorter than maximum")

    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    job_dir = os.path.join(DATA, job_id)
    os.makedirs(job_dir)

    if url:
        source = {"type": "url", "url": url}
        title = url
    else:
        dest = os.path.join(job_dir, "source" + ext)
        try:
            if upload_id:
                shutil.move(_upload_path(upload_id), dest)
            else:
                with open(dest, "wb") as out:
                    shutil.copyfileobj(file.file, out, length=8 * 1024 * 1024)
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        source = {"type": "upload", "path": dest, "name": os.path.splitext(name)[0]}
        title = source["name"]

    pipeline.save_job(job_dir, {
        "id": job_id,
        "title": title,
        "source": source,
        "source_file": os.path.basename(source.get("path", "")),
        "options": {
            "max_clips": max(1, min(30, max_clips)),
            "min_len": max(15, min_len),
            "max_len": min(300, max_len),
            "layout": layout,
            "aspect": aspect,
            "two_people": two_people,
            "captions": captions,
            "caption_style": caption_style,
            "hook_overlay": hook_overlay,
            "enhance_audio": enhance_audio,
            "focus": focus.strip()[:300],
        },
        "status": "queued",
        "stage": "queued",
        "message": "Waiting in the queue…",
        "clips": [],
        "created_at": time.time(),
        "updated_at": time.time(),
    })
    _enqueue("job", job_dir)
    return {"id": job_id}


@app.get("/api/jobs")
def list_jobs():
    jobs = []
    for name in sorted(os.listdir(DATA), reverse=True):
        path = os.path.join(DATA, name)
        if os.path.isfile(os.path.join(path, "job.json")):
            j = pipeline.load_job(path)
            ready = [c for c in j.get("clips", []) if c.get("status") == "ready"]
            progress = j.get("progress")
            if j.get("stage") == "render" and j.get("clips"):
                progress = sum(c.get("status") in ("ready", "error") for c in j["clips"]) / len(j["clips"])
            jobs.append({
                "id": j["id"], "title": j.get("title"), "status": j.get("status"),
                "message": j.get("message"), "progress": progress,
                "busy": j.get("status") in ("queued", "running")
                or any(c.get("status") in ("queued", "rendering") for c in j.get("clips", [])),
                "stage": j.get("stage"), "clip_count": len(j.get("clips", [])),
                "thumb": ready[0]["thumb"] if ready else None, "created_at": j.get("created_at"),
            })
    return jobs


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return pipeline.load_job(_job_dir(job_id))


class ClipEdit(BaseModel):
    segments: list[dict] | None = None
    frame: dict | None = None
    caption_style: str | None = None
    captions: bool | None = None
    hook_overlay: bool | None = None
    caption_pos: str | None = None


@app.post("/api/jobs/{job_id}/clips/{index}/edit")
def edit_clip(job_id: str, index: int, edit: ClipEdit):
    job_dir = _job_dir(job_id)
    with pipeline._state_lock:  # the worker writes job.json too; take turns
        job = pipeline.load_job(job_dir)
        clip = next((c for c in job.get("clips", []) if c["index"] == index), None)
        if clip is None:
            raise HTTPException(404, "Clip not found")
        if clip.get("status") in ("queued", "rendering"):
            raise HTTPException(409, "This clip is already rendering")
        changes = edit.model_dump(exclude_none=True)
        if "segments" in changes:
            segs = changes["segments"]
            if not 1 <= len(segs) <= 5:
                raise HTTPException(400, "A clip needs 1 to 5 parts")
            try:
                total = sum(float(s["end"]) - float(s["start"]) for s in segs)
            except (KeyError, TypeError, ValueError):
                raise HTTPException(400, "Each part needs a start and an end")
            if total < 3:
                raise HTTPException(400, "A clip must be at least 3 seconds long")
            if changes["segments"] == clip.get("segments"):
                del changes["segments"]
        if "frame" in changes:
            if changes["frame"].get("mode") not in ("auto", "split", "manual", "fit"):
                raise HTTPException(400, "Unknown frame mode")
            if changes["frame"] == clip.get("frame", {"mode": "auto"}):
                del changes["frame"]
        if "caption_style" in changes and changes["caption_style"] not in pipeline.CAPTION_STYLES:
            raise HTTPException(400, "Unknown caption style")
        if "caption_pos" in changes and changes["caption_pos"] not in pipeline.CAPTION_POSITIONS:
            raise HTTPException(400, "Unknown caption position")
        previous = {k: v for k, v in clip.items() if k != "previous"} if clip.get("status") == "ready" else None
        job["clips"] = [dict(c, status="queued", previous=previous) if c["index"] == index else c for c in job["clips"]]
        pipeline.save_job(job_dir, job)
    _enqueue("rerender", job_dir, index, None, changes)
    return {"ok": True, "rebuild": "segments" in changes or "frame" in changes}


@app.post("/api/jobs/{job_id}/retry")
def retry(job_id: str):
    job_dir = _job_dir(job_id)
    if pipeline.load_job(job_dir).get("status") not in ("error", "cancelled"):
        raise HTTPException(409, "Only failed or cancelled jobs can be retried")
    pipeline.update_job(job_dir, status="queued", stage="queued", message="Retrying…", clips=[], progress=None)
    _enqueue("job", job_dir)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job_dir = _job_dir(job_id)
    job = pipeline.load_job(job_dir)
    busy = job.get("status") in ("queued", "running") or any(
        c.get("status") in ("queued", "rendering") for c in job.get("clips", []))
    if not busy:
        raise HTTPException(409, "Nothing is running for this project")
    with tokens_lock:
        for token in tokens.get(job_dir, []):
            token.set()
    pipeline.mark_cancelled(job_dir)  # after setting the tokens, so the worker cannot overwrite it
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job_dir = _job_dir(job_id)
    if pipeline.load_job(job_dir).get("status") in ("queued", "running"):
        raise HTTPException(409, "This job is still running. Cancel it first.")
    with tokens_lock:
        if active == job_dir:
            raise HTTPException(409, "Still stopping. Try again in a few seconds.")
    try:
        shutil.rmtree(job_dir)
    except PermissionError:
        raise HTTPException(409, "A file in this project is open somewhere. Close it and try again.")
    return {"ok": True}


@app.get("/files/{job_id}/{path:path}")
def job_file(job_id: str, path: str):
    base = os.path.realpath(_job_dir(job_id))
    target = os.path.realpath(os.path.join(base, path))
    if not target.startswith(base + os.sep) or not os.path.isfile(target):
        raise HTTPException(404, "File not found")
    return FileResponse(target)


class FreshStaticFiles(StaticFiles):
    """Ask the browser to revalidate the UI, so an update shows without a hard refresh."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", FreshStaticFiles(directory=STATIC, html=True), name="static")
