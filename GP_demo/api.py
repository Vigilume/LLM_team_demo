"""FastAPI endpoints for indexing text/images and chatting with the agent."""

import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path as FilePath
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

from dotenv import load_dotenv
import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from logging_config import configure_logging, log_execution

load_dotenv()
os.environ.setdefault("LOG_FILE", "logs/app.jsonl")
configure_logging()
logger = structlog.get_logger(__name__)

from agent import run_agent
from index_uploads import index_upload_directory
from vdb import get_vector_db
from tools import match_frame_to_event

QUERY_FRAMES_DIR = FilePath(os.getenv("QUERY_FRAMES_DIR", "./query_frames")).resolve()
QUERY_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

UPLOADS_DIR = FilePath(os.getenv("UPLOADS_DIR", "./uploads")).resolve()
EVENTS_JSON_PATH = FilePath(
    os.getenv("EVENTS_JSON_PATH", str(FilePath(__file__).with_name("events.json")))
).resolve()
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_IMAGE_TYPES = {
    "image/jpeg": {".jpg", ".jpeg", ".jfif"},
    "image/jfif": {".jfif"},
    "image/png": {".png"},
    "image/gif": {".gif"},
    "image/webp": {".webp"},
}
DEFAULT_IMAGE_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/jfif": ".jfif",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
}

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Project Knowledge Agent API", version="1.0.0")
CHAT_JOB_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(1, int(os.getenv("CHAT_JOB_WORKERS", "2"))),
    thread_name_prefix="chat-job",
)
CHAT_JOBS: dict[str, "ChatJob"] = {}
CHAT_JOBS_LOCK = Lock()
MAX_CHAT_EVENTS = 500
MAX_CHAT_EVENT_CONTENT = 8000


@app.middleware("http")
async def log_http_request(request, call_next):
    request_id = uuid4().hex
    started_ns = time.perf_counter_ns()
    clear_contextvars()
    bind_contextvars(request_id=request_id)
    logger.info(
        "http.request.started",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
    )
    try:
        response = await call_next(request)
    except Exception as error:
        duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        logger.error(
            "http.request.failed",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            duration_ms=round(duration_ms, 3),
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
        )
        raise
    else:
        duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        logger.info(
            "http.request.completed",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 3),
        )
        return response
    finally:
        clear_contextvars()


@dataclass
class ChatJob:
    job_id: str
    project_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    answer: str | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


class TextUpload(BaseModel):
    text: str = Field(min_length=1)
    project_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    project_id: str = "default"


@log_execution
def _chat_job_response(job: ChatJob) -> dict[str, Any]:
    response: dict[str, Any] = {
        "job_id": job.job_id,
        "project_id": job.project_id,
        "status": job.status,
        "status_url": f"/summary/{job.job_id}",
        "events": list(job.events),
    }
    if job.status == "completed":
        response["answer"] = job.answer
    elif job.status == "failed":
        response["error"] = job.error
    return response


@log_execution
def _append_chat_event(job_id: str, event: dict[str, Any]) -> None:
    entry = dict(event)
    entry["timestamp"] = datetime.now(timezone.utc).isoformat()
    content = entry.get("content")
    if isinstance(content, str) and len(content) > MAX_CHAT_EVENT_CONTENT:
        entry["content"] = (
            content[:MAX_CHAT_EVENT_CONTENT] + "\n[activity output truncated]"
        )
        entry["truncated"] = True

    with CHAT_JOBS_LOCK:
        job = CHAT_JOBS.get(job_id)
        if job is not None and len(job.events) < MAX_CHAT_EVENTS:
            job.events.append(entry)


@log_execution
def _execute_chat_job(job_id: str, message: str, project_id: str) -> None:
    with CHAT_JOBS_LOCK:
        job = CHAT_JOBS.get(job_id)
        if job is None:
            return
        job.status = "running"

    _append_chat_event(job_id, {"type": "agent_status", "message": "Agent started."})
    try:
        answer = run_agent(
            message,
            project_id=project_id,
            event_callback=lambda event: _append_chat_event(job_id, event),
        )
    except Exception as error:
        logger.error(
            "chat_job.failed",
            job_id=job_id,
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
        )
        with CHAT_JOBS_LOCK:
            job.status = "failed"
            job.error = "The agent failed while processing this request."
        _append_chat_event(
            job_id,
            {
                "type": "agent_status",
                "message": "Agent failed; see server logs for details.",
            },
        )
        return

    with CHAT_JOBS_LOCK:
        job.status = "completed"
        job.answer = answer
    _append_chat_event(job_id, {"type": "agent_status", "message": "Agent finished."})


@app.get("/health")
@log_execution
def health():
    return {"status": "ok"}


@app.post("/upload/text", status_code=201)
@log_execution
def upload_text(request: TextUpload):
    """Accept a JSON text record, create its embedding, and store it in Qdrant."""
    point_id = get_vector_db().insert_text(
        text=request.text,
        project_id=request.project_id,
        metadata=request.metadata,
    )
    return {"id": point_id, "project_id": request.project_id, "kind": "text"}


@app.post("/upload/events", status_code=201)
@log_execution
def upload_events(project_id: str = "default"):
    """Read events.json and index its captions with complete event payloads."""
    try:
        events = json.loads(EVENTS_JSON_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404, detail="events.json was not found"
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=400, detail=f"Could not read events.json: {error}"
        ) from error

    if not isinstance(events, list) or any(
        not isinstance(event, dict) for event in events
    ):
        raise HTTPException(
            status_code=422, detail="events.json must contain an array of event objects"
        )

    try:
        point_ids = get_vector_db().insert_events(events, project_id=project_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "project_id": project_id,
        "kind": "events",
        "indexed": len(point_ids),
        "ids": point_ids,
    }


@app.post("/upload/images", status_code=201)
@log_execution
async def upload_image(
    file: UploadFile = File(...),
    project_id: str = Form("default"),
):
    """Save an image locally and index its pixels and metadata in Qdrant."""
    content_type = file.content_type or ""
    suffix = FilePath(file.filename or "").suffix.lower()
    allowed_extensions = ALLOWED_IMAGE_TYPES.get(content_type)
    if allowed_extensions is None or (suffix and suffix not in allowed_extensions):
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG/JFIF, PNG, GIF, or WebP image with a matching file extension.",
        )
    extension = suffix or DEFAULT_IMAGE_EXTENSIONS[content_type]

    content = await file.read(MAX_UPLOAD_SIZE + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413, detail=f"Image exceeds {MAX_UPLOAD_SIZE_MB} MB."
        )

    filename = f"{uuid4().hex}{extension}"
    destination = UPLOADS_DIR / filename
    destination.write_bytes(content)
    try:
        point_id = get_vector_db().insert_image(
            project_id=project_id,
            image_path=str(destination),
            metadata={"filename": filename, "content_type": file.content_type},
        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    return {
        "id": point_id,
        "project_id": project_id,
        "kind": "image",
        "filename": filename,
    }


@app.post("/upload/images/index")
@log_execution
def index_uploaded_images(project_id: str = "default"):
    """Index supported images already present in UPLOADS_DIR."""
    try:
        return index_upload_directory(UPLOADS_DIR, project_id=project_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/search/image")
@log_execution
async def search_by_image(
    file: UploadFile = File(...),
    project_id: str = Form("default"),
    limit: int = Form(3),
):
    """Match an uploaded frame to the closest indexed frames and their events."""
    content_type = file.content_type or ""
    suffix = FilePath(file.filename or "").suffix.lower()
    allowed_extensions = ALLOWED_IMAGE_TYPES.get(content_type)
    if allowed_extensions is None or (suffix and suffix not in allowed_extensions):
        raise HTTPException(
            status_code=415, detail="Upload a JPEG/JFIF, PNG, GIF, or WebP image."
        )
    content = await file.read(MAX_UPLOAD_SIZE + 1)
    if not content or len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail="Image is empty or too large.")

    destination = (
        QUERY_FRAMES_DIR
        / f"{uuid4().hex}{suffix or DEFAULT_IMAGE_EXTENSIONS[content_type]}"
    )
    destination.write_bytes(content)
    try:
        result = match_frame_to_event(destination, project_id=project_id, limit=limit)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        await file.close()
    result["query_file"] = destination.name
    return result


@app.post("/chat")
@log_execution
def chat(request: ChatRequest):
    """Answer a normal chat request directly; this endpoint does not create a job."""
    events: list[dict[str, Any]] = []

    def record_event(event: dict[str, Any]) -> None:
        entry = dict(event)
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        content = entry.get("content")
        if isinstance(content, str) and len(content) > MAX_CHAT_EVENT_CONTENT:
            entry["content"] = (
                content[:MAX_CHAT_EVENT_CONTENT] + "\n[activity output truncated]"
            )
            entry["truncated"] = True
        if len(events) < MAX_CHAT_EVENTS:
            events.append(entry)

    try:
        answer = run_agent(
            request.message,
            project_id=request.project_id,
            event_callback=record_event,
        )
    except Exception as error:
        logger.error(
            "chat.request.failed",
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
        )
        raise HTTPException(
            status_code=500, detail="The agent failed while processing this request."
        ) from error
    return {
        "project_id": request.project_id,
        "status": "completed",
        "answer": answer,
        "events": events,
    }


@app.post("/chat/jobs", status_code=202)
@log_execution
def create_chat_job(request: ChatRequest):
    """Start an async chat job and return its ID for live status/scratchpad polling."""
    job_id = uuid4().hex
    job = ChatJob(job_id=job_id, project_id=request.project_id)
    with CHAT_JOBS_LOCK:
        CHAT_JOBS[job_id] = job

    try:
        CHAT_JOB_EXECUTOR.submit(
            _execute_chat_job,
            job_id,
            request.message,
            request.project_id,
        )
    except Exception as error:
        logger.error(
            "chat_job.submit_failed",
            job_id=job_id,
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
        )
        with CHAT_JOBS_LOCK:
            job.status = "failed"
            job.error = "The chat job could not be started."

    with CHAT_JOBS_LOCK:
        return _chat_job_response(job)


@app.get("/chat/jobs/{job_id}")
@log_execution
def get_chat_job(job_id: str):
    """Return async chat job status, live events, and final answer."""
    with CHAT_JOBS_LOCK:
        job = CHAT_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Chat job not found")
        return _chat_job_response(job)


@app.post("/summary", status_code=202)
@log_execution
def summarize_interval(request: ChatRequest):
    """Start an interval-summary job and return its ID for status polling."""
    job_id = uuid4().hex
    job = ChatJob(job_id=job_id, project_id=request.project_id)
    with CHAT_JOBS_LOCK:
        CHAT_JOBS[job_id] = job

    try:
        CHAT_JOB_EXECUTOR.submit(
            _execute_chat_job,
            job_id,
            f"Summarize the requested event interval. User request: {request.message}",
            request.project_id,
        )
    except Exception as error:
        logger.error(
            "summary_job.submit_failed",
            job_id=job_id,
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
        )
        with CHAT_JOBS_LOCK:
            job.status = "failed"
            job.error = "The chat job could not be started."

    with CHAT_JOBS_LOCK:
        return _chat_job_response(job)


@app.get("/summary/{job_id}")
@log_execution
def get_summary_job(job_id: str):
    """Return summary job status and, when complete, its answer."""
    with CHAT_JOBS_LOCK:
        job = CHAT_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Chat job not found")
        return _chat_job_response(job)
