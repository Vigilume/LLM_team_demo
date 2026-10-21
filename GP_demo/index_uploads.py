"""Index supported image files already present in the uploads directory."""
import argparse
import mimetypes
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from vdb import get_vector_db

load_dotenv()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp"}


def indexed_filenames(vector_db, project_id: str) -> set[str]:
    filenames = set()
    offset = None
    while True:
        points, offset = vector_db.client.scroll(
            collection_name=vector_db.image_collection,
            scroll_filter=vector_db._project_filter(project_id),
            limit=256,
            offset=offset,
            with_payload=["filename"],
            with_vectors=False,
        )
        filenames.update(
            point.payload["filename"]
            for point in points
            if point.payload and isinstance(point.payload.get("filename"), str)
        )
        if offset is None:
            return filenames


def index_upload_directory(
    directory: str | Path,
    project_id: str = "default",
) -> dict[str, Any]:
    uploads_dir = Path(directory).resolve()
    if not uploads_dir.is_dir():
        raise FileNotFoundError(f"uploads directory does not exist: {uploads_dir}")

    images = sorted(
        path
        for path in uploads_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    vector_db = get_vector_db()
    existing = indexed_filenames(vector_db, project_id)
    indexed = []
    skipped = 0
    errors = []

    for image_path in images:
        filename = image_path.relative_to(uploads_dir).as_posix()
        if filename in existing:
            skipped += 1
            continue
        try:
            point_id = vector_db.insert_image(
                image_path=image_path,
                project_id=project_id,
                metadata={
                    "filename": filename,
                    "content_type": mimetypes.guess_type(image_path.name)[0],
                },
            )
            indexed.append({"id": point_id, "filename": filename})
            existing.add(filename)
        except Exception as error:
            errors.append({"filename": filename, "error": str(error)})

    return {
        "project_id": project_id,
        "scanned": len(images),
        "indexed": indexed,
        "skipped": skipped,
        "failed": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        default=os.getenv("UPLOADS_DIR", "./uploads"),
        help="Directory to scan recursively (default: ./uploads)",
    )
    parser.add_argument(
        "--project-id",
        default=os.getenv("UPLOADS_PROJECT_ID", "default"),
        help="Project scope used by image retrieval (default: default)",
    )
    args = parser.parse_args()

    try:
        result = index_upload_directory(args.directory, project_id=args.project_id)
    except FileNotFoundError as error:
        parser.error(str(error))

    for failure in result["failed"]:
        print(f"Failed to index {failure['filename']}: {failure['error']}")
    print(
        f"Scanned {result['scanned']} images: indexed {len(result['indexed'])}, "
        f"skipped {result['skipped']}, failed {len(result['failed'])}."
    )
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()