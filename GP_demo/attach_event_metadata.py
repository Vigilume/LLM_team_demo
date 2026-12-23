"""Attach event ID references to the demo photos in source/."""

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from logging_config import configure_logging, log_execution

load_dotenv()
configure_logging()

EVENT_BY_FILENAME = {
    "Gemini_Generated_Image_31vpam31vpam31vp.jfif": "evt_000336",
    "Gemini_Generated_Image_r9rkdgr9rkdgr9rk.jfif": "evt_000104",
    "Gemini_Generated_Image_r9rkdgr9rkdgr9rk (1).jfif": "evt_000128",
    "Gemini_Generated_Image_r9rkdgr9rkdgr9rk (2).jfif": "evt_000263",
    "Gemini_Generated_Image_r9rkdgr9rkdgr9rk (3).jfif": "evt_000175",
    "Gemini_Generated_Image_r9rkdgr9rkdgr9rk (4).jfif": "evt_000365",
    "mvp-02_abandoned_object.jpg": "mvp-02-abandoned-obj_seg2",
    "mvp-09_fight.jpg": "mvp-09-fight_seg1",
    "mvp-03_fall.jpg": "mvp-03-fall-1_seg3",
}
JPEG_COMMENT_PREFIX = b"GP_DEMO_EVENT_REFERENCE\n"
LEGACY_COMMENT_PREFIX = b"GP_DEMO_EVENT_METADATA\n"


@log_execution
def _jpeg_comment_segment(event_id: str) -> bytes:
    payload = JPEG_COMMENT_PREFIX + json.dumps(
        {"event_id": event_id}, separators=(",", ":")
    ).encode("utf-8")
    return b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload


@log_execution
def _attach_event_reference(path: Path, event_id: str) -> None:
    content = path.read_bytes()
    if not content.startswith(b"\xff\xd8"):
        raise ValueError(f"{path.name} is not a JPEG/JFIF image")

    # Preserve the required leading JFIF APP0 marker when one is present.
    insert_at = 2
    if content[2:4] == b"\xff\xe0" and len(content) >= 6:
        insert_at = 4 + int.from_bytes(content[4:6], "big")

    # Remove our previous reference and legacy full-event comment, if present.
    tail = content[insert_at:]
    while tail.startswith(b"\xff\xfe") and len(tail) >= 4:
        old_length = int.from_bytes(tail[2:4], "big")
        old_end = 2 + old_length
        old_payload = tail[4:old_end]
        if old_end > len(tail) or not old_payload.startswith(
            (JPEG_COMMENT_PREFIX, LEGACY_COMMENT_PREFIX)
        ):
            break
        tail = tail[old_end:]
    content = content[:insert_at] + tail

    path.write_bytes(
        content[:insert_at] + _jpeg_comment_segment(event_id) + content[insert_at:]
    )


@log_execution
def read_event_reference(path: str | Path) -> str | None:
    """Read the event ID embedded by this script from a JPEG/JFIF file."""
    content = Path(path).read_bytes()
    if not content.startswith(b"\xff\xd8"):
        raise ValueError(f"{path} is not a JPEG/JFIF image")

    offset = 2
    while offset + 4 <= len(content):
        if content[offset] != 0xFF:
            break
        while offset < len(content) and content[offset] == 0xFF:
            offset += 1
        if offset >= len(content):
            break
        marker = content[offset]
        offset += 1
        if marker in {0xD9, 0xDA}:  # End of image or start of compressed scan data.
            break
        if marker in {0x01, *range(0xD0, 0xD8)}:  # Standalone JPEG markers.
            continue
        if offset + 2 > len(content):
            break
        segment_length = int.from_bytes(content[offset : offset + 2], "big")
        payload_start = offset + 2
        segment_end = offset + segment_length
        if segment_end > len(content) or segment_length < 2:
            break
        if marker == 0xFE:
            payload = content[payload_start:segment_end]
            if payload.startswith(JPEG_COMMENT_PREFIX):
                metadata = json.loads(
                    payload[len(JPEG_COMMENT_PREFIX) :].decode("utf-8")
                )
                event_id = (
                    metadata.get("event_id") if isinstance(metadata, dict) else None
                )
                return event_id if isinstance(event_id, str) else None
        offset = segment_end
    return None


@log_execution
def attach_event_metadata(
    source_dir: str | Path = "source",
    events_path: str | Path = "events.json",
) -> list[dict[str, str]]:
    source = Path(source_dir).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"source directory does not exist: {source}")

    with Path(events_path).open(encoding="utf-8") as event_file:
        events: Any = json.load(event_file)
    if not isinstance(events, list) or any(
        not isinstance(event, dict) for event in events
    ):
        raise ValueError("events file must contain a JSON array of event objects")
    known_event_ids = {
        event.get("event_id")
        for event in events
        if isinstance(event.get("event_id"), str)
    }

    photos = sorted(path for path in source.iterdir() if path.is_file())
    actual_names = {path.name for path in photos}
    expected_names = set(EVENT_BY_FILENAME)
    if actual_names != expected_names:
        raise ValueError(
            "source photos differ from the demo mapping; "
            f"unexpected={sorted(actual_names - expected_names)}, "
            f"missing={sorted(expected_names - actual_names)}"
        )

    attached = []
    for photo in photos:
        event_id = EVENT_BY_FILENAME[photo.name]
        if event_id not in known_event_ids:
            raise ValueError(f"event {event_id} is missing from {events_path}")
        _attach_event_reference(photo, event_id)
        attached.append({"filename": photo.name, "event_id": event_id})
    return attached


@log_execution
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", nargs="?", default="source")
    parser.add_argument("--events", default="events.json")
    parser.add_argument(
        "--list",
        action="store_true",
        help="Read event references without changing photos",
    )
    args = parser.parse_args()

    if args.list:
        for photo in sorted(Path(args.source_dir).iterdir()):
            if photo.is_file():
                print(
                    f"{photo.name}: {read_event_reference(photo) or 'no event reference'}"
                )
        return

    for item in attach_event_metadata(args.source_dir, args.events):
        print(f"Attached reference to {item['event_id']} in {item['filename']}.")


if __name__ == "__main__":
    main()
