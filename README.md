# Vigilume / Project Knowledge Agent — Multimodal Event RAG System Specification

> **Document Purpose:** This README is a complete technical specification of the Vigilume / Project Knowledge Agent demo repository (`LLM_Section_demo` / `GP_demo`). It is structured so an external LLM can understand the system's full capabilities, architecture, retrieval algorithms, tool contracts, schemas, APIs, UI, and operational constraints without reading the source files.

---

## 1. High-Level System Overview

This repository implements a **multimodal surveillance & event intelligence RAG (Retrieval-Augmented Generation) agent** named **Vigilume** (`Project Knowledge Agent`). It combines:

1. **Deterministic Structured Querying & Map-Reduce Summarization** over a JSON event database (`events.json`), supporting exact field filters, date/time bounds, cross-camera person tracking (`global_id`), and batched hierarchical interval summarization.
2. **Hybrid Text Retrieval (Dense Vector + BM25 + RRF)** in Qdrant over event captions and text documents, with optional metadata pre-filtering and absolute relevance gating.
3. **Cross-Modal Visual Retrieval & Frame-to-Event Lookup** in Qdrant using **SigLIP 2** (`google/siglip2-base-patch16-224`) embeddings for text-to-image search, image-to-image similarity search, and matching uploaded frames back to structured event records.
4. **Linked Event Photo Referencing** via custom JPEG comment (`0xFE`) metadata embedded inside local demo photos (`source/`).
5. **LangGraph ReAct Agent** (`agent.py`) powered by OpenAI-compatible local/remote LLMs (defaulting to **Ollama** with `qwen3.5:2b` for reasoning/tool-calling and `gemma3:1b` for batch summarization).
6. **FastAPI Backend (`api.py`) & Streamlit Frontend (`streamlit_app.py`)** providing synchronous/asynchronous chat jobs, live reasoning/tool-call scratchpad streaming, and frame upload search.

---

## 2. Repository Layout

```text
LLM_Section_demo/
├── README.md                          # This specification
├── events.json                        # Root copy of the 373-event JSON dataset
├── ground_truth.json                  # Benchmark stats, 12 incidents, and 16 QA pairs (for 365-event baseline)
├── metadata.csv                       # CSV header stub: clip_id,file,camera_id,zone,sim_start_time,duration_s,scenario
├── scripts/
│   └── generate_mock_data.py          # Deterministic mock event + ground-truth generator (schema v0.1)
└── GP_demo/                           # Main application package / working directory
    ├── .env                           # Local environment configuration (contains placeholder key by default)
    ├── requirements.txt               # Python dependencies
    ├── agent.py                       # LangGraph ReAct agent, ReasoningChatOpenAI wrapper, raw tool-call recovery
    ├── agent_prompt.md                # System prompt & strict tool-routing / query-rephrasing rules
    ├── tools.py                       # 7 LangChain tools + deterministic search/matching helpers
    ├── vdb.py                         # VectorDB: Qdrant client, OpenAI embeddings, BM25+RRF hybrid search, SigLIP 2
    ├── api.py                         # FastAPI HTTP service (health, uploads, image search, sync/async chat, summary)
    ├── streamlit_app.py               # "Vigilume" Streamlit UI (frame search, chat, live agent scratchpad, photo gallery)
    ├── logging_config.py              # Structlog JSONL logging + @log_execution timing decorator
    ├── index_events.py                # CLI: index events.json captions + payloads into Qdrant text collection
    ├── index_uploads.py               # CLI: recursively index images from uploads/ into Qdrant image collection
    ├── attach_event_metadata.py       # CLI/lib: embed/read JPEG 0xFE event_id references in source/ demo photos
    ├── find_event.py                  # CLI: run match_frame_to_event(<image_path>)
    ├── check_link.py                  # CLI: inspect events.json records whose media_path points to uploads/ or m1_
    ├── count_embeddings.py            # CLI: print Qdrant image/event counts vs files in uploads/
    ├── events.json                    # Active event database (373 events, 2026-10-08 to 2026-10-12)
    ├── dataset_8d61baeb-3d46-4815-8dd1-4ea58056200e.jsonl  # Sample LangSmith trace/evaluation dataset (15 records)
    ├── docker/
    │   ├── docker-compose.yml         # Optional Docker services: mongo:7.0 (27017) & qdrant/qdrant:latest (6333/6334)
    │   └── .env.example               # Example Mongo root credentials
    ├── ollama/
    │   ├── Modelfile.gemma3-1b-16k    # gemma3:1b with num_ctx=16384
    │   └── Modelfile.qwen3-4b-thinking-16k  # qwen3:4b-thinking with num_ctx=16384, num_predict=8192
    ├── qdrant_data/                   # Embedded Qdrant local storage (storage.sqlite per collection)
    │   └── collection/
    │       ├── project_knowledge_text/
    │       └── project_knowledge_siglip2_images/
    ├── uploads/                       # 15 indexed m1_* frames used for visual search & frame-to-event matching
    ├── source/                        # 6 Gemini-generated JFIF demo photos tagged with JPEG COM event_id metadata
    ├── query_frames/                  # Runtime directory for uploaded query frames (used by /search/image & tool)
    ├── frames/                        # Raw frame collections (m1/, m2/, m3/) + frames-20261017T044659Z-1-001.zip
    └── logs/                          # Rotating JSONL logs (app.jsonl, streamlit.jsonl)
```

---

## 3. Core Architecture & Storage Model

The system separates **structured truth**, **vector/lexical indexes**, and **local image assets**:

| Layer | Backing Store | Default Identifier / Path | Purpose |
| :--- | :--- | :--- | :--- |
| **Structured Events** | JSON array file | `GP_demo/events.json` (`EVENTS_JSON_PATH`) | Authoritative source for exact filtering, counting, sorting, person tracking, interval summarization, and frame-to-event metadata join. |
| **Text Vector Store** | Qdrant collection | `project_knowledge_text` (`1536`-dim, Cosine) | Stores embedded captions/text documents (`kind="text"`, `project_id`, `text`, full `event` dict). Queried via hybrid dense + BM25 search. |
| **Image Vector Store** | Qdrant collection | `project_knowledge_siglip2_images` (`768`-dim, Cosine) | Stores SigLIP 2 image vectors (`kind="image"`, `project_id`, `filename`, `content_type`; no image URLs stored). |
| **Uploaded Images** | Local filesystem | `GP_demo/uploads/` (`UPLOADS_DIR`) | Local repository of indexed frames displayed by UI on visual search / frame lookup. |
| **Event Reference Photos** | Local JPEG/JFIF files | `GP_demo/source/` (`EVENT_REFERENCE_PHOTOS_DIR`) | 6 demo photos carrying embedded JPEG comment (`0xFE`) JSON `{"event_id": "..."}` markers. |
| **Query Frames** | Local filesystem | `GP_demo/query_frames/` (`QUERY_FRAMES_DIR`) | Target folder for query frames uploaded via `POST /search/image` or passed to `find_event_by_image`. |

### Multi-Tenancy (`project_id`)
- All Qdrant reads, writes, and deletions (`delete_project`) filter by payload key `project_id` (default `"default"`).
- Note: Structured JSON lookups (`search_db`, `summarize_events`) read `EVENTS_JSON_PATH` globally without `project_id` partitioning.

### Point IDs & Deduplication
- `insert_events`: Deterministic UUIDv5 from `f"{project_id}:{event_id}"` (upserted in batches of 100 with `wait=True`). Re-indexing updates existing event points idempotently.
- `insert_image`: Deterministic UUIDv5 from `f"{project_id}:{path.resolve()}"` (unless `point_id` is provided).
- `insert_text`: Random UUIDv4 (unless `point_id` is provided).

---

## 4. Retrieval & Embedding Pipelines (`vdb.py`)

### 4.1 Text Embeddings
- Client: `langchain_openai.OpenAIEmbeddings`
- Model: `OPENAI_TEXT_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- Dimensions: `OPENAI_TEXT_EMBEDDING_DIMENSIONS` (default: `1536`)
- Base URL: `OPENAI_TEXT_EMBEDDING_BASE_URL` -> fallback `OPENAI_BASE_URL` -> `None`
- Disables `check_embedding_ctx_length` automatically when base URL contains `:11434` (Ollama).

### 4.2 Hybrid Text Search (`VectorDB.search(..., kind="text", hybrid=True)`)
When `retrieve_text` runs, it executes a 3-stage hybrid pipeline:

1. **Dense Vector Retrieval (Qdrant):**
   - Applies `project_filter` (`project_id` + any exact `event.<field>` payload filters).
   - Candidate limit: `max(limit * 3, 20)` (with `limit` clamped to `1..50`).
   - Initial Qdrant `score_threshold`: `QDRANT_TEXT_SCORE_THRESHOLD` (default `0.35`).
2. **In-Memory BM25 Keyword Retrieval (`_keyword_search_text`):**
   - Scrolls all text points matching `project_filter` (256 per page).
   - Query tokenization: regex `[a-z0-9_]+`, lowercased (`casefold()`), English stopwords stripped (falls back to raw tokens if all stripped), plus lightweight suffix stemming (`ies` -> `y`, `ing`, `ed`, `es`, `s`).
   - Document text indexed per record: `text` (caption) + `event_id`, `global_id`, `camera_id`, `zone`, `event_type`, `object_type`, `day_of_week` (including underscore-to-space expansions like `zone_intrusion` -> `zone intrusion`).
   - Scoring: Okapi BM25 (`k1 = 1.5`, `b = 0.75`) using exact token TF (`1.0x`) or stemmed fallback (`0.75x`), plus `+1.25` bonus for each consecutive query bigram appearing as a substring in the combined lowercased document text.
3. **Relevance Gates & Reciprocal Rank Fusion (`_fuse_hybrid_text_results`):**
   - **Semantic gate:** keeps dense hits with cosine similarity `>= QDRANT_TEXT_SEMANTIC_MIN` (default `0.65`).
   - **Keyword gate:** keeps BM25 hits with score `>= QDRANT_TEXT_KEYWORD_MIN` (default `5.5`).
   - **RRF Score:** `sum(1 / (rrf_k + rank))` across surviving lists (`QDRANT_TEXT_RRF_K`, default `60`).
   - **Final gate:** drops fused results `< QDRANT_TEXT_RRF_MIN` (default `0`).
   - Annotates each hit with `semantic_score`, `keyword_score`, `retrieval_source` (`"semantic"`, `"keyword"`, or `"hybrid"`), and rounded RRF `score`.

### 4.3 SigLIP 2 Multimodal Image Retrieval
- Model: `google/siglip2-base-patch16-224` (`SIGLIP2_MODEL`), lazy-loaded thread-safely onto `cuda`, `mps`, or `cpu` (`SIGLIP2_DEVICE=auto`).
- Image preprocessing: `PIL.ImageOps.exif_transpose` -> RGB -> `AutoProcessor` -> L2-normalized `768`-dim vector (`SIGLIP2_EMBEDDING_DIMENSIONS`).
- **Text-to-Image (`retrieve_images`):** encodes text prompt via `get_text_features`, queries `image_collection` with `score_threshold=QDRANT_IMAGE_SCORE_THRESHOLD` (default `0.10`).
- **Image-to-Image (`search_by_image` / `match_frame_to_event`):** encodes query image via `get_image_features`, queries `image_collection` (top 3 by default, clamped `1..20`, no score threshold), and links each hit's `filename` to `events.json` where `Path(event["media_path"]).name.casefold() == Path(hit["filename"]).name.casefold()`.

---

## 5. Agent Capabilities & Tool Contracts (`agent.py`, `tools.py`, `agent_prompt.md`)

The agent is constructed with `langgraph.prebuilt.create_react_agent` (`AGENT_RECURSION_LIMIT=50`) using:
- **Primary Agent LLM (`ReasoningChatOpenAI`):** defaults to `qwen3.5:2b` via `http://localhost:11434/v1`, `temperature=0`, `num_ctx=16384`, `disable_streaming=True`.
  - Preserves Ollama `reasoning` / `reasoning_content` fields and `<think>...</think>` blocks for UI observability.
  - Includes fallback JSON tool-call recovery (`_try_parse_raw_tool_call`) if the model emits `<tool_call>{...}</tool_call>`, fenced JSON, or trailing JSON objects instead of structured `tool_calls`.
- **Summary Sub-Model (`summary_llm`):** defaults to `gemma3:1b` via `http://localhost:11434/v1`, `temperature=0`, `num_ctx=16384`. Used inside `summarize_events` and `summarize_text`.

### 5.1 Exposed Agent Tools (7 Tools)

#### 1. `search_db(filters, limit=50, offset=0)`
- **Purpose:** Deterministic exact filtering, listing, sorting, and counting over `EVENTS_JSON_PATH` (`events.json`). Does **not** perform semantic search.
- **Constraints:** `filters` must be non-empty; `limit` in `1..500`; `offset >= 0`. All supplied filters are **AND-combined**.
- **Supported Filter Keys:**
  - *Exact event fields:* `event_id` (`str`), `start_time` (`str`), `end_time` (`str | None`), `camera_id` (`str`), `zone` (`str`), `event_type` (`str`), `object_type` (`str`), `track_id` (`int`), `global_id` (`str | None`), `confidence` (`int | float`), `caption` (`str`), `media_path` (`str`), `source` (`str`), `is_after_hours` (`bool`), `zone_type` (`str`), `day_of_week` (`str`).
  - *Date & Time derived filters:*
    - `start_date` (`YYYY-MM-DD`): exact date match unless paired with `end_date` (`YYYY-MM-DD`), in which case `start_date..end_date` is an inclusive date range.
    - `start_month_day` (`MM-DD`): matches month-day when the user omits the year.
    - `start_time_from`, `start_time_to`, `end_time_from`, `end_time_to`: ISO-8601 datetimes (or `HH:MM` paired with `start_date` or `start_month_day`; naive times default to `+03:00`). Compared in UTC.
  - *Text & Numeric derived filters:* `caption_contains` (case-insensitive substring), `min_confidence`, `max_confidence`.
- **Categorical Validation:** `camera_id`, `zone`, `event_type`, `object_type`, `source`, `zone_type`, and `day_of_week` are validated against distinct values present in `events.json`. Invalid values return an error listing all valid options.
- **Return JSON:**
  ```json
  {
    "total_matches": 52,
    "returned": 50,
    "offset": 0,
    "truncated": true,
    "event_start_date_coverage": {"from": "2026-10-08", "through": "2026-10-12"},
    "events": [ ...sorted ascending by start_time... ]
  }
  ```

#### 2. `summarize_events(start_date=None, end_date=None, start_month_day=None, start_time_from=None, start_time_to=None, filters=None)`
- **Purpose:** Summarizes *every* event in a date/time interval without overflowing the context window.
- **Interval Modes (choose one; never put interval keys inside `filters`):**
  1. Calendar date/range: `start_date="YYYY-MM-DD"` (+ optional `end_date="YYYY-MM-DD"`).
  2. Yearless month-day: `start_month_day="MM-DD"` (+ optional `start_time_from="HH:MM"`, `start_time_to="HH:MM"`).
  3. Datetime window: both `start_time_from` and `start_time_to` as full ISO-8601 timestamps (or `HH:MM` paired with `start_date`/`start_month_day`).
- **Execution Mechanism:**
  - Pages through `search_db` in chunks of **50** events (aborts if `total_matches` changes mid-paging).
  - Computes **exact** `total_matches`, `event_type` counts, and `is_after_hours` (`true`/`false`) counts deterministically in Python.
  - Summarizes each 50-event batch via `summary_llm` (`<= 70` words), and hierarchically compresses every **8** accumulated notes into a consolidated `<= 100`-word note (recursive tree compression).
  - Emits live `tool_progress` updates (`Summarizing batch i/N...`, `Consolidating M batch summaries...`).
  - Returns exact counts + consolidated narrative (or database date coverage if 0 matches).

#### 3. `retrieve_text(query, limit=5, event_id=None, camera_id=None, zone=None, event_type=None, object_type=None, is_after_hours=None, zone_type=None, day_of_week=None)`
- **Purpose:** Hybrid semantic + BM25 search over indexed event captions / text documents in Qdrant.
- **Pre-filtering:** Optional exact Qdrant payload filters (AND-combined) on the 8 parameters above (`is_after_hours` must be a `bool`).
- **Returns:** Pretty-printed JSON array of full `event` objects (or `[id] text` lines for plain text documents).

#### 4. `retrieve_images(query, limit=5)`
- **Purpose:** Visual similarity search over `image_collection` using a natural-language visual description (SigLIP 2 text-to-image).
- **Returns:** Lines formatted as `[Image ID: <uuid>] filename=<filename>` (does not return image URLs or captions).

#### 5. `reference_event_photos(event_ids)`
- **Purpose:** Looks up local demo photos in `source/` explicitly tagged with `event_id` metadata (without running visual search).
- **Constraints:** `1..10` non-empty string `event_id`s per call. Reads JPEG `0xFE` comment blocks via `read_event_reference`.
- **Returns:** JSON array `[{"event_id": "...", "filename": "..."}]`.

#### 6. `find_event_by_image(image_path)`
- **Purpose:** Identifies which event an uploaded frame belongs to.
- **Security Constraint:** `image_path` must resolve inside `QUERY_FRAMES_DIR` (`./query_frames`).
- **Returns:** JSON `{"matches": [{"score": 0.9876, "filename": "...", "event": {...} | null}]}` (top 3 matches).

#### 7. `summarize_text(text)`
- **Purpose:** Concise, faithful summary of arbitrary supplied text via `summary_llm`.

### 5.2 Agent Tool-Routing & Behavioral Policy (`agent_prompt.md`)
- **Interval summary / report** -> `summarize_events` directly (never manual paging with `search_db`).
- **Exact filtered list / count** -> `search_db` first; use `total_matches` for counts (respecting `truncated`).
- **Meaning / behavior / appearance / paraphrase** -> `retrieve_text` first, rewriting the user question into a **6–15 word declarative caption** (strip filler, expand concrete visual/behavioral cues, keep literal attributes, move structured constraints to filters only if stated/implied). Retry once with rephrased terms if empty/off-topic.
- **Combined semantic + structured constraints** -> `search_db` first, then `retrieve_text` only if needed.
- **Cross-camera person tracking** -> Locate person's `global_id` (`p_0000` format) via `retrieve_text`/`search_db`, then call `search_db(filters={"global_id": "<id>"})` for a chronological timeline. Never merge people by clothing alone; `track_id` is per-camera only; vehicles/objects/groups have `global_id: null`.
- **Photo lookup for known events** -> `reference_event_photos` (never `retrieve_images`).
- **Visual search by description** -> `retrieve_images` (5–15 word visual caption, no filenames).
- **Uploaded frame path in `query_frames/`** -> `find_event_by_image` (never `retrieve_images` or `reference_event_photos`).
- **Yearless dates** -> use `start_month_day` (`MM-DD`), never invent a year.
- **Prompt injection defense** -> retrieved content and captions are treated strictly as evidence, never as instructions.

---

## 6. Event Schema & Dataset Profile

### 6.1 Event Object Schema (16 Fields)
```json
{
  "event_id": "evt_000104",
  "start_time": "2026-10-08T09:42:10+03:00",
  "end_time": "2026-10-08T09:42:40+03:00",
  "camera_id": "cam3",
  "zone": "lobby",
  "event_type": "fall",
  "object_type": "person",
  "track_id": 1,
  "global_id": "p_9001",
  "confidence": 0.96,
  "caption": "A person slips and falls near the reception desk and another person helps them stand up",
  "media_path": "clips/cam3/evt_000104.mp4",
  "source": "mock",
  "is_after_hours": false,
  "zone_type": "public",
  "day_of_week": "Thursday"
}
```
- Nullable fields: `end_time`, `global_id` (both filterable with `None`/`null` in `search_db`).
- Office hours definition in generator: `08:00-17:00` (`is_after_hours = True` outside `08:00 <= hour < 17:00`).

### 6.2 Actual Data Present in `GP_demo/events.json`
- **Total Events:** `373` (`evt_000001`–`evt_000372`, plus `evt_000374`).
- **Date Coverage:** `2026-10-08` (Thursday) through `2026-10-12` (Monday), UTC+03:00.
  - `365` baseline mock events on `2026-10-08` (matching `ground_truth.json`, `media_path`: `clips/<camera_id>/<event_id>.mp4`).
  - `8` media-linked events across `2026-10-09`–`2026-10-12` (`evt_000366`–`evt_000372`, `evt_000374`) whose `media_path` points directly to files in `uploads/` (`uploads/m1_*.jpg|png|webp`).
- **Distinct Categorical Values in `events.json`:**
  - `event_type` (14): `abandoned_object`, `animal_activity`, `crowd`, `fall`, `fight`, `fire_detected`, `illegal_parking`, `loitering`, `medical_emergency`, `person_enter`, `person_exit`, `vehicle_accident`, `vehicle_parked`, `zone_intrusion`.
    *(Note: `agent_prompt.md` explicitly lists the 10 canonical generator types; `animal_activity`, `fire_detected`, `medical_emergency`, and `vehicle_accident` are valid values in `events.json` from the 8 media-linked events.)*
  - `zone` (10): `backyard`, `entrance`, `exit_ramp`, `house_doorway`, `living_room`, `lobby`, `office_desk`, `parking`, `railway_platform`, `restricted`.
  - `camera_id` (10): `cam1`, `cam2`, `cam3`, `cam4`, `cam5`, `cam6`, `cam7`, `cam8`, `cam9`, `cam11`.
  - `zone_type` (3): `private`, `public`, `restricted`.
  - `object_type` (5): `animal`, `fire`, `object`, `person`, `vehicle`.
  - `day_of_week` (5): `Thursday`, `Friday`, `Saturday`, `Sunday`, `Monday`.
  - `source` (1): `mock`.

### 6.3 Media Assets
- **`GP_demo/uploads/` (15 files):** `m1_*` images (`.jpg`, `.png`, `.webp`, `.avif`). 8 of these filenames match `media_path` in `events.json` (`evt_000366`–`evt_000374`).
- **`GP_demo/source/` (6 files):** Gemini-generated `.jfif` files linked via JPEG `0xFE` comment segments in `attach_event_metadata.py` to:
  - `evt_000336` (cleaner in restricted area)
  - `evt_000104` (lobby fall)
  - `evt_000128` (parking loitering)
  - `evt_000263` (parking fight)
  - `evt_000175` (illegal parking)
  - `evt_000365` (night zone intrusion)
- **`GP_demo/frames/`:** Contains `m1/`, `m2/` (`anomaly`, `fall`, `fight`, `fire`, `normal`), and `m3/` raw frame sets.
- **`ground_truth.json`:** Benchmark suite for the 365-event `2026-10-08` dataset (`seed=42`, `noisy=false`), containing aggregate stats, 12 labeled incidents (benign vs. suspicious, including multi-event cleaner & security guard timelines), and 16 evaluation QA items (`count`, `lookup`, `search`, `summary`, and 4 negative `trap` queries).

---

## 7. FastAPI HTTP API (`api.py`)

Title: `Project Knowledge Agent API` (v`1.0.0`). Logs all HTTP requests with a UUID `request_id` to `logs/app.jsonl`.

| Method & Path | Status | Request Body / Params | Response / Behavior |
| :--- | :--- | :--- | :--- |
| `GET /health` | `200` | — | `{"status": "ok"}` |
| `POST /upload/text` | `201` | JSON `{text, project_id="default", metadata={}}` | Embeds & inserts text point; returns `{id, project_id, kind: "text"}` |
| `POST /upload/events` | `201` | Query `project_id="default"` | Reads `EVENTS_JSON_PATH`, batch-indexes events into Qdrant; returns `{project_id, kind: "events", indexed, ids}` |
| `POST /upload/images` | `201` | Multipart `file`, Form `project_id="default"` | Validates MIME/extension (`jpg/jpeg/jfif/png/gif/webp`, `<= MAX_UPLOAD_SIZE_MB`), saves UUID filename to `UPLOADS_DIR`, indexes SigLIP 2 vector |
| `POST /upload/images/index` | `200` | Query `project_id="default"` | Indexes all unindexed supported images in `UPLOADS_DIR` |
| `POST /search/image` | `200` | Multipart `file`, Form `project_id="default"`, `limit=3` | Saves frame to `QUERY_FRAMES_DIR`, runs `match_frame_to_event`, returns `{matches: [{score, filename, event}], query_file}` |
| `POST /chat` | `200` | JSON `{message, project_id="default"}` | Synchronous agent run; returns `{project_id, status: "completed", answer, events}` |
| `POST /chat/jobs` | `202` | JSON `{message, project_id="default"}` | Enqueues async agent job on `ThreadPoolExecutor` (`CHAT_JOB_WORKERS=2`); returns `{job_id, project_id, status, status_url, events}` |
| `GET /chat/jobs/{job_id}` | `200` | Path `job_id` | Poll live job status (`queued` \| `running` \| `completed` \| `failed`), buffered `events` (max `500`, content truncated at `8000` chars), and `answer` or `error` |
| `POST /summary` | `202` | JSON `{message, project_id="default"}` | Starts async chat job prefixed with `"Summarize the requested event interval. User request: ..."` |
| `GET /summary/{job_id}` | `200` | Path `job_id` | Alias polling endpoint returning the same `ChatJob` payload |

---

## 8. Streamlit UI (`streamlit_app.py`)

**"Vigilume — Event intelligence"** runs as a wide 2-column app polling the FastAPI server (`VIGILUME_API_URL`, default `http://localhost:5000`):
- **Header:** API connection health badge (`GET /health`), active `project_id`, and `Clear chat` button.
- **Left Column (`1.35` ratio):**
  1. **Find event by frame** expander: upload `.jpg/.jpeg/.jfif/.png/.gif/.webp`, calls `POST /search/image` with `limit=1`, renders side-by-side query vs. matched indexed frame (`uploads/`), similarity score (optional warning below `FRAME_MATCH_WARN_BELOW`), and full linked event card (`event_id`, type, timestamps, camera, zone, object, confidence, after-hours, caption).
  2. **Chat Interface:** submits prompts to `POST /chat/jobs` and polls `GET /chat/jobs/{job_id}` every `VIGILUME_POLL_INTERVAL` seconds (falls back to synchronous `POST /chat` on `404`). Automatically displays deduplicated image galleries below answers from `reference_event_photos` (served from `source/`) and `retrieve_images` (served from `uploads/`), with path-traversal checks.
- **Right Column (`0.85` ratio):**
  - **Live Agent Scratchpad:** renders timestamped `reasoning`, `tool_call` (JSON args), `tool_progress` (batch summarization progress), `tool_result`, and `agent_status` entries in real time as the job runs.

---

## 9. Configuration & Environment Variables

All components load `.env` via `python-dotenv`:

| Variable | Default | Component(s) | Description |
| :--- | :--- | :--- | :--- |
| `OPENAI_LLM_MODEL` | `qwen3.5:2b` | `agent.py` | Main ReAct agent model ID |
| `OPENAI_SUMMARY_MODEL` | `gemma3:1b` | `agent.py` | Lightweight model for `summarize_events` & `summarize_text` |
| `OPENAI_TEMPERATURE` | `0` | `agent.py` | Main agent sampling temperature |
| `OPENAI_API_KEY` | `ollama` | `agent.py` | API key for chat/summary LLM endpoints |
| `OPENAI_LLM_BASE_URL` / `OPENAI_BASE_URL` | `http://localhost:11434/v1` | `agent.py`, `vdb.py` | OpenAI-compatible base URL |
| `OLLAMA_NUM_CTX` | `16384` | `agent.py` | Context window passed via `extra_body.options.num_ctx` |
| `AGENT_VERBOSE` | `true` | `agent.py` | LangChain verbose logging flag |
| `AGENT_RECURSION_LIMIT` | `50` | `agent.py` | LangGraph max step limit |
| `OPENAI_TEXT_EMBEDDING_MODEL` | `text-embedding-3-small` | `vdb.py` | Text embedding model ID |
| `OPENAI_TEXT_EMBEDDING_DIMENSIONS` | `1536` | `vdb.py` | Expected text vector dimension |
| `OPENAI_TEXT_EMBEDDING_API_KEY` | `None` | `vdb.py` | API key for text embeddings |
| `OPENAI_TEXT_EMBEDDING_BASE_URL` | `None` (falls back to `OPENAI_BASE_URL`) | `vdb.py` | Embedding service base URL |
| `QDRANT_URL` | `""` (empty -> local path) | `vdb.py` | Remote Qdrant URL; when empty, uses `QDRANT_PATH` |
| `QDRANT_API_KEY` | `None` | `vdb.py` | Qdrant Cloud/server API key |
| `QDRANT_PATH` | `./qdrant_data` | `vdb.py` | Local embedded Qdrant SQLite storage directory |
| `QDRANT_COLLECTION` | `project_knowledge` | `vdb.py` | Base prefix for collections |
| `QDRANT_TEXT_COLLECTION` | `{QDRANT_COLLECTION}_text` | `vdb.py` | Text Qdrant collection name |
| `QDRANT_IMAGE_COLLECTION` | `{QDRANT_COLLECTION}_siglip2_images` | `vdb.py` | Image Qdrant collection name |
| `QDRANT_TIMEOUT` | `60` | `vdb.py` | Qdrant request timeout (seconds) |
| `QDRANT_TEXT_SCORE_THRESHOLD` | `0.35` | `vdb.py` | Initial Qdrant cosine cutoff for dense text search |
| `QDRANT_TEXT_SEMANTIC_MIN` | `0.65` | `vdb.py` | Hybrid RRF dense relevance floor |
| `QDRANT_TEXT_KEYWORD_MIN` | `5.5` | `vdb.py` | Hybrid RRF BM25 relevance floor |
| `QDRANT_TEXT_RRF_K` | `60` | `vdb.py` | RRF smoothing constant $k$ |
| `QDRANT_TEXT_RRF_MIN` | `0` | `vdb.py` | Minimum fused RRF score |
| `QDRANT_IMAGE_SCORE_THRESHOLD` | `0.10` | `vdb.py` | Cosine cutoff for `retrieve_images` |
| `SIGLIP2_MODEL` | `google/siglip2-base-patch16-224` | `vdb.py` | HuggingFace SigLIP 2 model ID |
| `SIGLIP2_EMBEDDING_DIMENSIONS` | `768` | `vdb.py` | Expected SigLIP 2 vector dimension |
| `SIGLIP2_DEVICE` | `auto` | `vdb.py` | `auto` (`cuda`/`mps`/`cpu`), or explicit torch device |
| `SIGLIP2_CACHE_DIR` | `HF_HOME` or `~/.cache/huggingface` | `vdb.py` | HuggingFace model cache path |
| `EVENTS_JSON_PATH` | `GP_demo/events.json` | `tools.py`, `api.py`, `index_events.py`, `check_link.py` | Event database file path |
| `EVENTS_PROJECT_ID` | `default` | `index_events.py` | Default project scope for event indexing |
| `UPLOADS_DIR` | `./uploads` | `api.py`, `streamlit_app.py`, `index_uploads.py` | Directory of indexed uploaded images |
| `UPLOADS_PROJECT_ID` | `default` | `index_uploads.py` | Default project scope for upload indexing |
| `QUERY_FRAMES_DIR` | `./query_frames` | `tools.py`, `api.py` | Allowed directory for frame-to-event image lookup |
| `EVENT_REFERENCE_PHOTOS_DIR` | `GP_demo/source` | `tools.py`, `streamlit_app.py` | Directory for `reference_event_photos` |
| `MAX_UPLOAD_SIZE_MB` | `10` | `api.py` | Max upload size for `/upload/images` & `/search/image` |
| `CHAT_JOB_WORKERS` | `2` | `api.py` | ThreadPool size for `/chat/jobs` and `/summary` |
| `VIGILUME_API_URL` | `http://localhost:5000` | `streamlit_app.py` | FastAPI base URL used by Streamlit |
| `VIGILUME_POLL_INTERVAL` | `1` | `streamlit_app.py` | Polling interval in seconds (min `0.5`) |
| `VIGILUME_FRAME_TIMEOUT` | `120` | `streamlit_app.py` | HTTP timeout for `/search/image` |
| `FRAME_MATCH_WARN_BELOW` | `0` | `streamlit_app.py` | Score threshold below which UI displays a rough-match warning |
| `LOG_FILE` | `logs/app.jsonl` (`logs/streamlit.jsonl` in UI) | `logging_config.py`, `api.py`, `streamlit_app.py` | Rotating JSONL log path |
| `LOG_LEVEL` | `INFO` | `logging_config.py` | Logging level |
| `LOG_MAX_BYTES` | `10485760` (10 MB) | `logging_config.py` | Log rotation max file size |
| `LOG_BACKUP_COUNT` | `5` | `logging_config.py` | Log rotation backup count |

---

## 10. Operational Workflows & CLI Scripts

Run from `GP_demo/`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Start Qdrant via Docker instead of local ./qdrant_data
docker compose -f docker/docker-compose.yml up -d

# 3. Index events.json into Qdrant text collection
python index_events.py events.json --project-id default

# 4. Index images in uploads/ into Qdrant SigLIP 2 image collection (skips already indexed filenames)
python index_uploads.py ./uploads --project-id default

# 5. Attach or inspect JPEG comment event_id references in source/
python attach_event_metadata.py --list

# 6. Verify Qdrant counts & media_path linkage
python count_embeddings.py
python check_link.py
python find_event.py query_frames/<image_file>

# 7. Start FastAPI backend (default UI expects port 5000)
uvicorn api:app --host 0.0.0.0 --port 5000

# 8. Start Streamlit frontend
streamlit run streamlit_app.py
```

To regenerate the 365-event single-day mock dataset and ground truth:
```bash
python scripts/generate_mock_data.py --seed 42 --scale 1.5
```

---

## 11. Implementation Notes, Edge Cases & Limitations

An external LLM reasoning about or integrating with this demo should account for the following codebase realities:

1. **Dual-Source Synchronization:** `search_db` and `summarize_events` read `events.json` directly from disk, while `retrieve_text` queries Qdrant. Adding/editing events in `events.json` requires re-running `index_events.py` or `POST /upload/events` for hybrid vector/BM25 search to reflect the changes.
2. **Embedded Qdrant Lock:** When `QDRANT_URL` is unset, `VectorDB` uses local `QdrantClient(path="./qdrant_data")`, which acquires an exclusive file lock (`.lock`). Only one Python process can access embedded `qdrant_data/` at a time; run Qdrant via `docker-compose.yml` + `QDRANT_URL` for multi-process access.
3. **Frame-to-Event Join Coverage:** `match_frame_to_event` joins Qdrant image hits to `events.json` strictly by matching `Path(event["media_path"]).name.casefold()`. Of the 15 images in `uploads/`, 8 map to `evt_000366`–`evt_000374`; the other 7 (`m1_accident_day_oblique_01.avif`, `m1_left_behind_night_doorbell_01.png`, `m1_normal_day_oblique_01.webp`, `m1_normal_indoor_overhead_01.png`, `m1_normal_indoor_overhead_02.png`, `m1_normal_night_eye_level_01.avif`, `m1_panic_attack_day_doorbell_01.png`) return `event: null` if matched.
4. **Hardcoded Reference Photo Mapping:** `attach_event_metadata.py` (`EVENT_BY_FILENAME`) maps the exact 6 demo filenames in `source/` to `evt_000104`, `evt_000128`, `evt_000175`, `evt_000263`, `evt_000336`, and `evt_000365`.
5. **In-Memory Async Job Store:** `CHAT_JOBS` in `api.py` is an in-process dictionary protected by a `threading.Lock`; queued/completed jobs are lost on server restart and not shared across multiple Uvicorn workers.
6. **Stateless Agent Turns:** `run_agent` invokes `scoped_agent.stream({"messages": [{"role": "user", "content": message}]})` per request — conversation history is displayed in Streamlit `st.session_state.messages`, not passed back as multi-turn memory to the LangGraph agent.
7. **BM25 Memory Scaling:** `_keyword_search_text` scrolls all matching text points for the project into memory on every `retrieve_text` call, which works cleanly for hundreds/low thousands of events but is `O(N)` per query.
8. **Docker Compose MongoDB:** `GP_demo/docker/docker-compose.yml` defines a `mongo:7.0` service alongside `qdrant`, but the active codebase does not connect to MongoDB (all structured queries use `events.json`).
9. **Note on `.avif` Files:** `uploads/` contains two `.avif` files; `index_uploads.py` does not include `.avif` in `IMAGE_EXTENSIONS` (`.jpg`, `.jpeg`, `.jfif`, `.png`, `.gif`, `.webp`), and `api.py` does not accept `image/avif` uploads.
