"""Index event captions from events.json into the Qdrant text collection."""
import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from logging_config import configure_logging, log_execution
from vdb import get_vector_db

load_dotenv()
configure_logging()


@log_execution
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=os.getenv("EVENTS_JSON_PATH", "events.json"),
        help="Path to the event JSON file (default: events.json)",
    )
    parser.add_argument(
        "--project-id",
        default=os.getenv("EVENTS_PROJECT_ID", "default"),
        help="Project scope used by chat retrieval (default: default)",
    )
    args = parser.parse_args()

    path = Path(args.path)
    with path.open(encoding="utf-8") as event_file:
        events: Any = json.load(event_file)
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        parser.error("the event file must contain a JSON array of event objects")

    point_ids = get_vector_db().insert_events(events, project_id=args.project_id)
    print(f"Indexed {len(point_ids)} events from {path} into project '{args.project_id}'.")


if __name__ == "__main__":
    main()
