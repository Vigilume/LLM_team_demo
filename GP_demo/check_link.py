import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
path = Path(os.getenv("EVENTS_JSON_PATH", "events.json")).resolve()
print("reading:", path)
events = json.loads(path.read_text(encoding="utf-8"))
print("total events:", len(events))
for event in events:
    media_path = event.get("media_path") or ""
    if "uploads" in media_path.lower() or "m1_" in media_path:
        print(event.get("event_id"), "->", repr(media_path))