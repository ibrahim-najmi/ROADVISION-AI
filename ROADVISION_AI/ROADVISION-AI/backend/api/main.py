from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import shutil
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from backend.ai.pipeline import LEGACY_REPORTS, PUBLIC_REPORTS, SAFETY_FIELDS, WARNING_TITLES, Cancelled, analyze_video
from backend.ai.settings import MODELS, AnalysisSettings

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "dashboard_data"
UPLOADS, OUTPUTS = DATA / "uploads", DATA / "outputs"
for folder in (UPLOADS, OUTPUTS):
    folder.mkdir(parents=True, exist_ok=True)
DB = DATA / "roadvision.sqlite3"
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}
MAX_BYTES = 500 * 1024 * 1024
TERMINAL = {"completed", "failed", "cancelled"}
PUBLIC = ("id", "filename", "status", "progress", "frame", "total_frames", "fps", "metrics",
          "summary", "settings", "error", "created_at", "completed_at")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("roadvision")
@asynccontextmanager
async def lifespan(_app):
    db_init()
    try:
        yield
    finally:
        with LOCK:
            pending = [job["worker"] for job in list(JOBS.values()) if "worker" in job]
            for job in list(JOBS.values()):
                if job["status"] not in TERMINAL:
                    cancel_job(job["id"])
        await asyncio.gather(*(asyncio.wrap_future(worker) for worker in pending), return_exceptions=True)


app = FastAPI(title="RoadVision AI API", version="2.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[
    f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (5173, 4173)
],
                   allow_methods=["*"], allow_headers=["*"])
JOBS = {}
LOCK = threading.RLock()
WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="roadvision")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def db_init():
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, filename TEXT, status TEXT, created_at TEXT,
            completed_at TEXT, summary_json TEXT, error TEXT)""")
        names = {row[1] for row in con.execute("PRAGMA table_info(jobs)")}
        if "result_json" not in names:
            con.execute("ALTER TABLE jobs ADD COLUMN result_json TEXT")


def public_job(job):
    return {field: job.get(field) for field in PUBLIC}


def db_save(job):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""INSERT INTO jobs
            (id,filename,status,created_at,completed_at,summary_json,error,result_json)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET status=excluded.status, completed_at=excluded.completed_at,
            summary_json=excluded.summary_json, error=excluded.error, result_json=excluded.result_json""",
                    (job["id"], job["filename"], job["status"], job["created_at"], job.get("completed_at"),
                     json.dumps(job.get("summary", {})), job.get("error"), json.dumps(public_job(job))))


def historical(row):
    job = json.loads(row["result_json"] or "{}")
    job.update({key: row[key] for key in ("id", "filename", "status", "created_at", "completed_at", "error")})
    job["summary"] = json.loads(row["summary_json"] or "{}")
    if job["status"] in {"queued", "processing", "cancelling"}:
        job.update(status="failed", error="Processing was interrupted by a backend restart.")
    if job["status"] == "completed" and not job.get("metrics"):
        job.update(metrics=job["summary"], frame=job["summary"].get("frames_processed"), progress=100)
    return public_job(job)


def finish_job(job):
    """Publish the terminal state while holding LOCK."""
    job["completed_at"] = utc_now()
    job["latest_frame"] = None
    try:
        db_save(job)
    except sqlite3.Error:
        log.exception("job_id=%s terminal_status_write_failed", job["id"])
    else:
        JOBS.pop(job["id"], None)


def process_job(job_id, source, settings):
    staging = OUTPUTS / f".{job_id}.partial"
    with LOCK:
        job = JOBS[job_id]
    flag = job["cancel"]

    def progress(frame, total, fps, summary, jpeg):
        with LOCK:
            job.update(frame=frame, total_frames=total, fps=fps, summary=summary, metrics=summary,
                       progress=min(99.9, round(frame / total * 100, 1)) if total else None, latest_frame=jpeg)

    try:
        if flag.is_set():
            raise Cancelled()
        with LOCK:
            if flag.is_set():
                raise Cancelled()
            job["status"] = "processing"
        log.info("job_id=%s status=processing model=%s tracker=%s", job_id, settings.model, settings.tracker)
        staging.mkdir()
        summary, _, total = analyze_video(source, staging, job_id, settings, filename=job["filename"],
                                          progress=progress, cancelled=flag.is_set)
        with LOCK:
            if flag.is_set():
                raise Cancelled()
            staging.rename(OUTPUTS / job_id)
            job.update(status="completed", progress=100, summary=summary, metrics=summary,
                       frame=summary["frames_processed"], total_frames=total, fps=summary["source_fps"])
        log.info("job_id=%s status=completed frames=%s processing_fps=%s",
                 job_id, summary["frames_processed"], summary["processing_fps"])
    except Cancelled:
        with LOCK:
            job.update(status="cancelled", error=None)
        log.info("job_id=%s status=cancelled", job_id)
    except Exception as exc:
        with LOCK:
            job.update(status="failed", error=str(exc) if isinstance(exc, (RuntimeError, ValueError))
                       else "Video processing failed. See the backend log for details.")
        log.exception("job_id=%s status=failed", job_id)
    finally:
        for artifact, remove in ((source, Path.unlink), (staging, shutil.rmtree)):
            try:
                remove(artifact)
            except FileNotFoundError:
                pass
            except OSError:
                log.exception("job_id=%s cleanup_failed path=%s", job_id, artifact)
        with LOCK:
            finish_job(job)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_file_present": (BASE / "yolo11n.pt").exists(),
            "models": list(MODELS), "max_upload_mb": MAX_BYTES // (1024 * 1024)}


@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...), settings: str | None = Form(None)):
    filename = Path((video.filename or "").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "Unsupported video format. Upload MP4, AVI, MOV or MKV.")
    try:
        config = AnalysisSettings.model_validate_json(settings) if settings is not None else AnalysisSettings()
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(422, errors) from exc
    job_id = uuid.uuid4().hex[:12]
    source = UPLOADS / f"{job_id}{suffix}"
    size = 0
    created = False
    try:
        with source.open("xb") as target:
            created = True
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Video exceeds the 500 MB upload limit.")
                await run_in_threadpool(target.write, chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty.")
        job = {"id": job_id, "filename": filename, "status": "queued", "progress": 0, "frame": 0,
               "metrics": {}, "summary": {}, "created_at": utc_now(), "settings": config.model_dump(mode="json"),
               "cancel": threading.Event(), "source": source, "latest_frame": None}
        with LOCK:
            db_save(job)
            JOBS[job_id] = job
            response = public_job(job)
            try:
                job["worker"] = WORKERS.submit(process_job, job_id, source, config)
            except RuntimeError as exc:
                job.update(status="failed", error="The analysis worker is unavailable.")
                finish_job(job)
                raise HTTPException(503, job["error"]) from exc
        return response
    except BaseException:
        if created:
            source.unlink(missing_ok=True)
        raise
    finally:
        await video.close()


@app.get("/api/jobs")
def list_jobs():
    with LOCK, closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 30").fetchall()
        return [public_job(JOBS[row["id"]]) if row["id"] in JOBS else historical(row) for row in rows]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if job:
            return public_job(job)
        with closing(sqlite3.connect(DB)) as con, con:
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Processing job not found.")
    return historical(row)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if not job or job["status"] in TERMINAL:
            get_job(job_id)
            raise HTTPException(409, "This job has already finished.")
        job["cancel"].set()
        if job["worker"].cancel():
            try:
                job["source"].unlink(missing_ok=True)
            except OSError:
                log.exception("job_id=%s queued_upload_cleanup_failed", job_id)
            job["status"] = "cancelled"
            finish_job(job)
        else:
            job["status"] = "cancelling"
        return public_job(job)


def completed_job(job_id):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        raise HTTPException(404, "Processing job not found.")
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Reports become available when processing is complete.")
    return OUTPUTS / job_id


@app.get("/api/jobs/{job_id}/stream")
def stream_job(job_id: str):
    get_job(job_id)

    async def frames():
        last = None
        while True:
            with LOCK:
                job = JOBS.get(job_id)
                frame = job.get("latest_frame") if job else None
                done = not job or job["status"] in TERMINAL
            if frame and frame is not last:
                last = frame
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
                yield header.encode() + frame + b"\r\n"
            if done:
                break
            await asyncio.sleep(.08)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/preview")
def final_preview(job_id: str):
    path = completed_job(job_id) / "preview.jpg"
    if not path.is_file():
        raise HTTPException(404, "No final preview is available.")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/evidence/{name}")
def evidence(job_id: str, name: str):
    folder = completed_job(job_id)
    if not re.fullmatch(r"evidence_[0-9]+\.jpg", name) or not (folder / name).is_file():
        raise HTTPException(404, "Evidence image not found.")
    return FileResponse(folder / name, media_type="image/jpeg")


def report_path(job_id, kind):
    folder = completed_job(job_id)
    aliases = {"vehicle_details": "unique_vehicles", "safety_alerts": "safety_events",
               "unique_vehicles": "vehicle_details", "safety_events": "safety_alerts"}
    for name in dict.fromkeys((kind, aliases.get(kind, kind))):
        filename = "annotated.mp4" if name == "video" else f"{name}.csv"
        for path in (folder / filename, OUTPUTS / f"{job_id}_{filename}"):
            if path.is_file():
                return path
    raise HTTPException(404, "This report is unavailable for the selected video.")


@app.get("/api/jobs/{job_id}/playback")
def playback(job_id: str):
    return FileResponse(report_path(job_id, "video"), media_type="video/mp4")


@app.get("/api/jobs/{job_id}/events")
def safety_events(job_id: str, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100),
                  warnings_only: bool = False):
    path = report_path(job_id, "safety_alerts")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if warnings_only:
            rows = (row for row in rows if row["severity"] == "WARNING")
        rows = list(islice(rows, offset, offset + limit + 1))
    return {"events": rows[:limit], "has_more": len(rows) > limit}


@app.get("/api/jobs/{job_id}/report/{kind}")
def download_report(job_id: str, kind: str):
    if kind not in PUBLIC_REPORTS | LEGACY_REPORTS:
        raise HTTPException(400, "Unknown report type.")
    path = report_path(job_id, kind)
    if kind == "safety_alerts" and path.name != "safety_alerts.csv":
        # Serve a warning-only export without rewriting an archived CSV.
        def archived_warnings():
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, SAFETY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            yield "\ufeff" + buffer.getvalue()
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["severity"] != "WARNING":
                        continue
                    buffer.seek(0)
                    buffer.truncate(0)
                    writer.writerow({**row, "title": WARNING_TITLES.get(row["event_type"], "Safety alert")})
                    yield buffer.getvalue()

        return StreamingResponse(archived_warnings(), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="roadvision_safety_alerts_{job_id}.csv"'})
    return FileResponse(path, filename=f"roadvision_{kind}_{job_id}{path.suffix}")
