from pathlib import Path
from vdb import get_vector_db

db = get_vector_db()
print("images in Qdrant:", db.client.count(db.image_collection, exact=True).count)
print("events in Qdrant:", db.client.count(db.text_collection, exact=True).count)
print("files in uploads:", len([p for p in Path("uploads").rglob("*") if p.is_file()]))