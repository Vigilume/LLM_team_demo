"""Vigilume Streamlit interface for the event intelligence agent."""
import html
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
import structlog
import streamlit as st
from dotenv import load_dotenv

from logging_config import configure_logging, log_execution

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
os.environ.setdefault("LOG_FILE", "logs/streamlit.jsonl")
configure_logging()
logger = structlog.get_logger(__name__)
API_URL = os.getenv("VIGILUME_API_URL", "http://localhost:5000").rstrip("/")
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", str(APP_DIR / "uploads"))).resolve()
EVENT_REFERENCE_PHOTOS_DIR = Path(
    os.getenv("EVENT_REFERENCE_PHOTOS_DIR", str(APP_DIR / "source"))
).resolve()
POLL_INTERVAL = max(0.5, float(os.getenv("VIGILUME_POLL_INTERVAL", "1")))
FRAME_SEARCH_TIMEOUT = int(os.getenv("VIGILUME_FRAME_TIMEOUT", "120"))
FRAME_MATCH_WARN_BELOW = float(os.getenv("FRAME_MATCH_WARN_BELOW", "0"))

st.set_page_config(
    page_title="Vigilume",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
        --paper: #f3f5f1;
        --panel: #ffffff;
        --ink: #17241f;
        --muted: #69766f;
        --line: #dce3dc;
        --green: #b5d334;
        --green-ink: #31420b;
        --amber: #db8b4a;
    }
    html, body, [class*="css"] { font-family: 'Manrope', sans-serif; color: var(--ink) !important; }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--paper); color: var(--ink) !important; }
    [data-testid="stAppViewContainer"] *,
    [data-testid="stChatMessage"] *,
    [data-testid="stMarkdownContainer"] * {
        color: var(--ink) !important;
    }
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1500px; padding-top: 1.15rem; }
    .brand-lockup { display:flex; align-items:center; gap:12px; margin: 0 0 0.35rem; }
    .brand-mark { width:34px; height:34px; border-radius:10px; background:var(--green); color:var(--green-ink); display:flex; align-items:center; justify-content:center; font-weight:800; font-size:20px; }
    .brand-name { font-size:24px; font-weight:800; letter-spacing:.02em; color:var(--ink); line-height:1.1; }
    .brand-kicker { color:var(--muted); font: 10px 'DM Mono', monospace; letter-spacing:.12em; text-transform:uppercase; }
    .page-subtitle { color:var(--muted); margin-top:2px; font-size:13px; }
    .section-label { font: 11px 'DM Mono', monospace; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); margin-bottom: 8px; }
    .connection { border:1px solid var(--line); background:var(--panel); padding:9px 12px; border-radius:8px; color:var(--muted); font-size:12px; text-align:right; }
    .connection strong { color:var(--ink); }
    [data-testid="stChatMessage"] { background:var(--panel); border:1px solid var(--line); border-radius:10px; }
    [data-testid="stChatInput"] { border-color:var(--line); background:var(--panel); }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextInput"] input {
        color:var(--ink) !important;
        background:var(--panel) !important;
        caret-color:var(--ink);
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder { color:var(--muted) !important; opacity:1; }
    [data-testid="stButton"] > button,
    [data-testid="stBaseButton-secondary"] {
        background-color: var(--panel) !important;
        color: var(--ink) !important;
        border: 1px solid #b8c4b9 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.45rem 0.9rem !important;
        transition: all 0.15s ease-in-out !important;
    }
    [data-testid="stButton"] > button *,
    [data-testid="stBaseButton-secondary"] * {
        color: var(--ink) !important;
        font-weight: 600 !important;
    }
    [data-testid="stButton"] > button:hover,
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: var(--green) !important;
        color: var(--green-ink) !important;
        border-color: var(--green) !important;
    }
    [data-testid="stButton"] > button:hover *,
    [data-testid="stBaseButton-secondary"]:hover * {
        color: var(--green-ink) !important;
    }
    .scratchpad-box {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 14px 16px;
        max-height: 640px;
        overflow-y: auto;
        box-shadow: 0 1px 2px rgba(23, 36, 31, 0.03);
    }
    .scratchpad-empty {
        color: var(--muted) !important;
        font-size: 13px;
        padding: 6px 0;
    }
    .scratchpad-entry {
        border-left: 3px solid var(--line);
        padding: 6px 0 8px 12px;
        margin: 0 0 12px 0;
    }
    .scratchpad-entry:last-child {
        margin-bottom: 0;
    }
    .scratchpad-entry.reasoning {
        border-left-color: #7c9a8b;
    }
    .scratchpad-entry.tool_call {
        border-left-color: var(--green);
    }
    .scratchpad-entry.tool_progress {
        border-left-color: var(--amber);
    }
    .scratchpad-entry.tool_result {
        border-left-color: #4f6d5a;
    }
    .scratchpad-header {
        font: 11px 'DM Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--muted) !important;
        margin-bottom: 4px;
    }
    .scratchpad-body {
        font-size: 13px;
        line-height: 1.5;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        color: var(--ink) !important;
    }
    .scratchpad-code {
        background: #e6ebe5 !important;
        color: #17241f !important;
        border: 1px solid #cbd5cc;
        border-radius: 6px;
        padding: 8px 10px;
        margin-top: 4px;
        max-height: 240px;
        overflow: auto;
        font: 12px/1.45 'DM Mono', monospace;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    code {
        background-color: #e6ebe5 !important;
        color: #17241f !important;
        border: 1px solid #cbd5cc;
        border-radius: 4px;
        padding: 1px 5px;
        font-family: 'DM Mono', monospace !important;
        font-size: 0.9em;
    }
    pre code {
        border: none;
        padding: 0;
        background: transparent !important;
    }
    div[data-testid="stStatusWidget"] { border-radius:8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@log_execution
def _escape_scratchpad(text: str) -> str:
    """Escape HTML and Markdown-sensitive characters for raw HTML containers."""
    return (
        html.escape(text, quote=False)
        .replace("`", "&#96;")
        .replace("*", "&#42;")
        .replace("_", "&#95;")
    )


@log_execution
def _retrieved_photos(events: list[dict[str, Any]]) -> list[dict[str, str]]:
    photos: list[dict[str, str]] = []
    for event in events:
        if event.get("type") != "tool_result":
            continue
        name = event.get("name")
        content = str(event.get("content", ""))
        if name == "reference_event_photos":
            try:
                references = json.loads(content)
            except json.JSONDecodeError:
                continue
            if isinstance(references, list):
                photos.extend(
                    {
                        "filename": item["filename"],
                        "kind": "event_reference",
                        "event_id": item["event_id"],
                    }
                    for item in references
                    if isinstance(item, dict)
                    and isinstance(item.get("filename"), str)
                    and isinstance(item.get("event_id"), str)
                )
        elif name == "retrieve_images":
            photos.extend(
                {"filename": match, "kind": "visual_search"}
                for match in re.findall(r"filename=(.+)$", content, flags=re.MULTILINE)
            )
    seen = set()
    unique = []
    for photo in photos:
        key = (photo["kind"], photo["filename"])
        if key not in seen:
            seen.add(key)
            unique.append(photo)
    return unique


@log_execution
def _safe_photo_path(photo: dict[str, str]) -> Path | None:
    root = EVENT_REFERENCE_PHOTOS_DIR if photo.get("kind") == "event_reference" else UPLOADS_DIR
    candidate = (root / photo["filename"]).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


@log_execution
def _render_scratchpad(target: Any, events: list[dict[str, Any]]) -> None:
    target.empty()
    with target.container():
        st.markdown('<div class="section-label">Agent scratchpad</div>', unsafe_allow_html=True)
        if not events:
            st.markdown(
                '<div class="scratchpad-box"><div class="scratchpad-empty">'
                "Reasoning and tool calls will appear here in one box as the agent works."
                "</div></div>",
                unsafe_allow_html=True,
            )
            return

        blocks: list[str] = []
        for event in events:
            event_type = str(event.get("type", "activity"))
            timestamp = str(event.get("timestamp", ""))
            time_label = timestamp[11:19] if len(timestamp) >= 19 else "now"
            name = str(event.get("name", ""))

            if event_type == "reasoning":
                header = f"Reasoning · {time_label}"
                content = _escape_scratchpad(str(event.get("content", "")).strip())
                body_html = f'<div class="scratchpad-body">{content}</div>'
            elif event_type == "tool_call":
                header = f"Tool Call: {_escape_scratchpad(name)} · {time_label}"
                args_str = json.dumps(event.get("arguments", {}), ensure_ascii=False, indent=2)
                body_html = f'<div class="scratchpad-code">{_escape_scratchpad(args_str)}</div>'
            elif event_type == "tool_progress":
                header = f"Progress ({_escape_scratchpad(name)}) · {time_label}"
                content = _escape_scratchpad(str(event.get("content", "")).strip())
                body_html = f'<div class="scratchpad-body">{content}</div>'
            elif event_type == "tool_result":
                header = f"Tool Result: {_escape_scratchpad(name)} · {time_label}"
                content = _escape_scratchpad(str(event.get("content", "")).strip())
                body_html = f'<div class="scratchpad-code">{content}</div>'
            else:
                header = f"Status · {time_label}"
                msg = _escape_scratchpad(
                    str(event.get("message", event_type.replace("_", " ").title()))
                )
                body_html = f'<div class="scratchpad-body">{msg}</div>'

            blocks.append(
                f'<div class="scratchpad-entry {html.escape(event_type)}">'
                f'<div class="scratchpad-header">{header}</div>'
                f"{body_html}"
                f"</div>"
            )

        st.markdown(
            f'<div class="scratchpad-box">{"".join(blocks)}</div>',
            unsafe_allow_html=True,
        )


@log_execution
def _render_images(photos: list[dict[str, str]]) -> None:
    if not photos:
        return
    for kind, heading in (
        ("event_reference", "Event reference photos"),
        ("visual_search", "Visual image search results"),
    ):
        selected = [photo for photo in photos if photo.get("kind") == kind]
        if not selected:
            continue
        available = [(photo, _safe_photo_path(photo)) for photo in selected]
        available = [(photo, path) for photo, path in available if path is not None]
        st.markdown(f"#### {heading}")
        if not available:
            st.caption("The agent returned photo references, but no matching local files were found.")
            continue
        columns = st.columns(min(3, len(available)))
        for index, (photo, path) in enumerate(available):
            with columns[index % len(columns)]:
                caption = (
                    f"{photo['event_id']} · {photo['filename']}"
                    if kind == "event_reference"
                    else photo["filename"]
                )
                st.image(str(path), caption=caption, use_container_width=True)


@log_execution
def _search_frame(uploaded: Any) -> dict[str, Any]:
    """Send an uploaded frame to the API and return the best match (top 1)."""
    try:
        response = requests.post(
            f"{API_URL}/search/image",
            files={
                "file": (
                    uploaded.name,
                    uploaded.getvalue(),
                    uploaded.type or "application/octet-stream",
                )
            },
            data={"project_id": st.session_state.project_id, "limit": 1},
            timeout=FRAME_SEARCH_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as error:
        try:
            detail = error.response.json().get("detail", str(error))
        except ValueError:
            detail = str(error)
        return {"error": str(detail)}
    except requests.RequestException as error:
        return {"error": f"Could not reach the agent API: {error}"}


@log_execution
def _render_frame_match(result: dict[str, Any], query_image: bytes | None) -> None:
    if result.get("error"):
        st.error(result["error"])
        return
    matches = result.get("matches") or []
    if not matches:
        st.warning("The image index is empty. Run index_uploads.py first.")
        return

    best = matches[0]
    score = float(best.get("score", 0.0))
    event = best.get("event")
    filename = str(best.get("filename", ""))
    retrieved_path = _safe_photo_path({"kind": "visual_search", "filename": filename})

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-label">Your frame</div>', unsafe_allow_html=True)
        if query_image:
            st.image(query_image, use_container_width=True)
    with right:
        st.markdown(
            '<div class="section-label">Closest indexed frame</div>',
            unsafe_allow_html=True,
        )
        if retrieved_path is not None:
            st.image(
                str(retrieved_path),
                caption=f"{filename} · similarity {score:.3f}",
                use_container_width=True,
            )
        else:
            st.warning(f"Matched {filename}, but the file was not found in the uploads folder.")

    if FRAME_MATCH_WARN_BELOW and score < FRAME_MATCH_WARN_BELOW:
        st.info("Low similarity: treat this as a rough match only.")
    if not isinstance(event, dict):
        st.warning("The closest frame has no linked event record in events.json.")
        return

    st.markdown(f"#### Event {event.get('event_id', '')}")
    fields = [
        ("Type", "event_type"),
        ("Start", "start_time"),
        ("End", "end_time"),
        ("Camera", "camera_id"),
        ("Zone", "zone"),
        ("Object", "object_type"),
        ("Confidence", "confidence"),
        ("After hours", "is_after_hours"),
    ]
    st.markdown(
        "\n".join(
            f"- **{label}:** {event.get(key) if event.get(key) is not None else '-'}"
            for label, key in fields
        )
    )
    if event.get("caption"):
        st.markdown(f"> {event['caption']}")


@log_execution
def _render_frame_search() -> None:
    with st.expander("Find event by frame", expanded=True):
        uploaded = st.file_uploader(
            "Upload a frame from an event",
            type=["jpg", "jpeg", "jfif", "png", "gif", "webp"],
            key="frame_uploader",
        )
        if uploaded is None:
            st.session_state.pop("frame_result", None)
            st.session_state.pop("frame_query_image", None)
        elif st.button("Find event", key="frame_search_button"):
            with st.spinner("Matching the frame against the image index..."):
                st.session_state.frame_result = _search_frame(uploaded)
                st.session_state.frame_query_image = uploaded.getvalue()
        result = st.session_state.get("frame_result")
        if result:
            _render_frame_match(result, st.session_state.get("frame_query_image"))


if "messages" not in st.session_state:
    st.session_state.messages = []
if "project_id" not in st.session_state:
    st.session_state.project_id = "default"

try:
    health = requests.get(f"{API_URL}/health", timeout=1.5)
    connected = health.ok
except requests.RequestException:
    connected = False

header_left, header_mid, header_right = st.columns([3.2, 1.1, 0.7])
with header_left:
    st.markdown(
        '<div class="brand-lockup"><div class="brand-mark">V</div>'
        '<div><div class="brand-name">Vigilume</div>'
        '<div class="brand-kicker">Event intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="page-subtitle">Ask about observed events, interval summaries, patterns, and retrieved imagery.</div>',
        unsafe_allow_html=True,
    )
with header_mid:
    status_dot = "🟢 Connected" if connected else "🔴 Unavailable"
    st.markdown(
        f'<div class="connection"><strong>API</strong> &nbsp; {status_dot} &nbsp;·&nbsp; '
        f'<strong>Project</strong> &nbsp; {html.escape(st.session_state.project_id)}</div>',
        unsafe_allow_html=True,
    )
with header_right:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

chat_column, activity_column = st.columns([1.35, 0.85], gap="large")
latest_events: list[dict[str, Any]] = []

with chat_column:
    _render_frame_search()
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
                continue
            if message.get("answer"):
                st.markdown(message["answer"])
                _render_images(message.get("images", []))
            elif message.get("error"):
                st.error(message["error"])
            latest_events = message.get("events", latest_events)

with activity_column:
    activity_view = st.empty()
    _render_scratchpad(activity_view, latest_events)

prompt = st.chat_input("Ask about an event, request a summary, or search images...")
if prompt:
    logger.info("chat.prompt.submitted", prompt_length=len(prompt))
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with chat_column:
        with st.chat_message("user"):
            st.markdown(prompt)

    try:
        job_resp = requests.post(
            f"{API_URL}/chat/jobs",
            json={
                "message": prompt,
                "project_id": st.session_state.project_id,
            },
            timeout=10,
        )
        if job_resp.status_code == 404:
            with chat_column:
                with st.chat_message("assistant"):
                    with st.spinner("Agent is thinking..."):
                        sync_resp = requests.post(
                            f"{API_URL}/chat",
                            json={
                                "message": prompt,
                                "project_id": st.session_state.project_id,
                            },
                            timeout=600,
                        )
                    sync_resp.raise_for_status()
                    reply = sync_resp.json()
                    events = reply.get("events", [])
                    answer = reply.get("answer", "")
                    images = _retrieved_photos(events)
                    st.markdown(answer)
                    _render_images(images)
            _render_scratchpad(activity_view, events)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "status": "completed",
                    "answer": answer,
                    "events": events,
                    "images": images,
                }
            )
        else:
            job_resp.raise_for_status()
            job = job_resp.json()
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "job_id": job["job_id"],
                    "poll_path": f"/chat/jobs/{job['job_id']}",
                    "status": job["status"],
                    "answer": job.get("answer"),
                    "error": job.get("error"),
                    "events": job.get("events", []),
                }
            )
    except requests.RequestException as error:
        st.session_state.messages.append(
            {"role": "assistant", "error": f"Could not reach the agent API: {error}"}
        )
        st.rerun()

active_job = next(
    (
        message
        for message in reversed(st.session_state.messages)
        if message.get("role") == "assistant"
        and message.get("job_id")
        and message.get("status") in {"queued", "running"}
    ),
    None,
)
if active_job:
    poll_path = active_job.get("poll_path") or f"/summary/{active_job['job_id']}"
    with chat_column:
        with st.chat_message("assistant"):
            status_widget = st.status("Agent is working...", expanded=False)
            while active_job["status"] in {"queued", "running"}:
                try:
                    poll_response = requests.get(
                        f"{API_URL}{poll_path}",
                        timeout=5,
                    )
                    poll_response.raise_for_status()
                    job = poll_response.json()
                except requests.RequestException as error:
                    active_job["error"] = f"Lost connection while polling: {error}"
                    active_job["status"] = "failed"
                    break

                active_job["status"] = job["status"]
                active_job["events"] = job.get("events", [])
                _render_scratchpad(activity_view, active_job["events"])
                status_widget.update(
                    label=f"Agent {job['status']}...",
                    state=(
                        "running"
                        if job["status"] in {"queued", "running"}
                        else "error"
                        if job["status"] == "failed"
                        else "complete"
                    ),
                )
                if job["status"] == "completed":
                    active_job["answer"] = job.get("answer", "")
                    active_job["images"] = _retrieved_photos(active_job["events"])
                elif job["status"] == "failed":
                    active_job["error"] = job.get("error", "Agent job failed.")
                if active_job["status"] in {"queued", "running"}:
                    time.sleep(POLL_INTERVAL)

            if active_job.get("answer"):
                st.markdown(active_job["answer"])
                _render_images(active_job.get("images", []))
            elif active_job.get("error"):
                st.error(active_job["error"])
            st.rerun()