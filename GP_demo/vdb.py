"""Qdrant storage with hybrid text (dense + keyword BM25) and SigLIP 2 image vectors."""

import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from uuid import NAMESPACE_URL, uuid4, uuid5

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langsmith import traceable
from qdrant_client import QdrantClient, models
import structlog

load_dotenv()

from logging_config import configure_logging, log_execution

configure_logging()
logger = structlog.get_logger(__name__)

_EVENT_FILTER_FIELDS = {
    "event_id": "event.event_id",
    "camera_id": "event.camera_id",
    "zone": "event.zone",
    "event_type": "event.event_type",
    "object_type": "event.object_type",
    "is_after_hours": "event.is_after_hours",
    "zone_type": "event.zone_type",
    "day_of_week": "event.day_of_week",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "any",
    "anyone",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "some",
    "someone",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


def _stem_token(token: str) -> str:
    if len(token) <= 3 or token.isdigit() or "_" in token:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4:
        base = token[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _tokenize_query_or_doc(text: str, drop_stopwords: bool = True) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(text.casefold())
    if not drop_stopwords:
        return raw_tokens
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    return filtered if filtered else raw_tokens


class VectorDB:
    """Store and search project text and image records in Qdrant."""

    @log_execution
    def __init__(self) -> None:
        qdrant_url = os.getenv("QDRANT_URL", "").strip()
        qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip() or None
        qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_data").strip()
        base_collection = os.getenv("QDRANT_COLLECTION", "project_knowledge").strip()

        self.text_collection = os.getenv(
            "QDRANT_TEXT_COLLECTION", f"{base_collection}_text"
        ).strip()
        self.image_collection = os.getenv(
            "QDRANT_IMAGE_COLLECTION", f"{base_collection}_siglip2_images"
        ).strip()
        self.text_dimensions = int(
            os.getenv("OPENAI_TEXT_EMBEDDING_DIMENSIONS", "1536")
        )
        self.image_dimensions = int(os.getenv("SIGLIP2_EMBEDDING_DIMENSIONS", "768"))
        self.text_score_threshold = float(
            os.getenv("QDRANT_TEXT_SCORE_THRESHOLD", "0.35")
        )
        # Hybrid relevance gates (see _fuse_hybrid_text_results).
        self.text_semantic_min = float(os.getenv("QDRANT_TEXT_SEMANTIC_MIN", "0.65"))
        self.text_keyword_min = float(os.getenv("QDRANT_TEXT_KEYWORD_MIN", "5.5"))
        self.text_rrf_k = float(os.getenv("QDRANT_TEXT_RRF_K", "60"))
        self.text_rrf_min = float(os.getenv("QDRANT_TEXT_RRF_MIN", "0"))
        self.image_score_threshold = float(
            os.getenv("QDRANT_IMAGE_SCORE_THRESHOLD", "0.10")
        )
        self.siglip2_model_id = os.getenv(
            "SIGLIP2_MODEL", "google/siglip2-base-patch16-224"
        )
        self.siglip2_cache_dir = (
            Path(
                os.getenv("SIGLIP2_CACHE_DIR")
                or os.getenv("HF_HOME")
                or str(Path.home() / ".cache" / "huggingface")
            )
            .expanduser()
            .resolve()
        )
        self.siglip2_cache_dir.mkdir(parents=True, exist_ok=True)

        self.qdrant_timeout = int(os.getenv("QDRANT_TIMEOUT", "60"))
        self.client = (
            QdrantClient(
                url=qdrant_url,
                api_key=qdrant_api_key,
                timeout=self.qdrant_timeout,
            )
            if qdrant_url
            else QdrantClient(path=qdrant_path)
        )
        text_embedding_base_url = (
            os.getenv("OPENAI_TEXT_EMBEDDING_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or None
        )
        self.text_embedding = OpenAIEmbeddings(
            model=os.getenv("OPENAI_TEXT_EMBEDDING_MODEL", "text-embedding-3-small"),
            dimensions=self.text_dimensions,
            api_key=os.getenv("OPENAI_TEXT_EMBEDDING_API_KEY"),
            base_url=text_embedding_base_url,
            check_embedding_ctx_length=(
                not text_embedding_base_url or ":11434" not in text_embedding_base_url
            ),
        )
        self._siglip2_model = None
        self._siglip2_processor = None
        self._siglip2_torch = None
        self._siglip2_device = None
        self._siglip2_lock = threading.Lock()

        self._ensure_collection(self.text_collection, self.text_dimensions)
        self._ensure_collection(self.image_collection, self.image_dimensions)

    @log_execution
    def _ensure_collection(self, name: str, dimensions: int) -> None:
        if self.client.collection_exists(name):
            vectors = self.client.get_collection(name).config.params.vectors
            existing_dimensions = getattr(vectors, "size", None)
            if existing_dimensions is not None and existing_dimensions != dimensions:
                raise ValueError(
                    f"Qdrant collection '{name}' has {existing_dimensions}-dimensional "
                    f"vectors, but this configuration requires {dimensions}. Recreate "
                    "or rename the collection before indexing with this embedding model."
                )
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=dimensions,
                distance=models.Distance.COSINE,
            ),
        )

    @log_execution
    def _load_siglip2(self) -> None:
        if self._siglip2_model is not None:
            return

        with self._siglip2_lock:
            if self._siglip2_model is not None:
                return

            import torch
            from transformers import AutoModel, AutoProcessor

            device = os.getenv("SIGLIP2_DEVICE", "auto").lower()
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif (
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                ):
                    device = "mps"
                else:
                    device = "cpu"

            self._siglip2_torch = torch
            self._siglip2_device = torch.device(device)
            cache_dir = str(self.siglip2_cache_dir)
            self._siglip2_processor = AutoProcessor.from_pretrained(
                self.siglip2_model_id,
                cache_dir=cache_dir,
            )
            self._siglip2_model = AutoModel.from_pretrained(
                self.siglip2_model_id,
                cache_dir=cache_dir,
            )
            self._siglip2_model.to(self._siglip2_device)
            self._siglip2_model.eval()

    @log_execution
    def _siglip2_vector(self, features: Any) -> list[float]:
        if not hasattr(features, "detach"):
            features = features.pooler_output

        vector = features.detach().float().squeeze(0)
        vector = self._siglip2_torch.nn.functional.normalize(vector, p=2, dim=-1)
        result = vector.cpu().tolist()
        if len(result) != self.image_dimensions:
            raise ValueError(
                f"SigLIP 2 produced {len(result)} dimensions, but "
                f"SIGLIP2_EMBEDDING_DIMENSIONS={self.image_dimensions}."
            )
        return result

    @log_execution
    def _embed_image_text(self, text: str) -> list[float]:
        self._load_siglip2()
        inputs = self._siglip2_processor(
            text=[text],
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {key: value.to(self._siglip2_device) for key, value in inputs.items()}
        with self._siglip2_torch.inference_mode():
            features = self._siglip2_model.get_text_features(**inputs)
        return self._siglip2_vector(features)

    @log_execution
    def _embed_image(self, image_path: str | Path) -> list[float]:
        from PIL import Image, ImageOps

        self._load_siglip2()
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            inputs = self._siglip2_processor(images=image, return_tensors="pt")

        inputs = {key: value.to(self._siglip2_device) for key, value in inputs.items()}
        with self._siglip2_torch.inference_mode():
            features = self._siglip2_model.get_image_features(**inputs)
        return self._siglip2_vector(features)

    @log_execution
    def _embed_text(self, text: str) -> list[float]:
        vector = self.text_embedding.embed_query(text)
        if len(vector) != self.text_dimensions:
            raise ValueError(
                f"Text embedding has {len(vector)} dimensions, but "
                f"OPENAI_TEXT_EMBEDDING_DIMENSIONS={self.text_dimensions}."
            )
        return vector

    @log_execution
    def _upsert(
        self,
        collection: str,
        point_id: str,
        vector: list[float],
        payload: dict[str, Any],
    ) -> None:
        self.client.upsert(
            collection_name=collection,
            points=[models.PointStruct(id=point_id, vector=vector, payload=payload)],
        )

    @staticmethod
    def _payload(
        kind: str,
        project_id: str,
        metadata: dict[str, Any] | None,
        **fields: Any,
    ) -> dict[str, Any]:
        return {
            **(metadata or {}),
            **fields,
            "kind": kind,
            "project_id": project_id,
        }

    @traceable(name="qdrant.insert_text")
    @log_execution
    def insert_text(
        self,
        text: str,
        project_id: str = "default",
        metadata: dict[str, Any] | None = None,
        point_id: str | None = None,
    ) -> str:
        """Embed and store a text record, returning its Qdrant point ID."""
        if not text.strip():
            raise ValueError("text must not be empty")

        identifier = point_id or str(uuid4())
        self._upsert(
            self.text_collection,
            identifier,
            self._embed_text(text),
            self._payload("text", project_id, metadata, text=text),
        )
        return identifier

    @traceable(name="qdrant.insert_image")
    @log_execution
    def insert_image(
        self,
        image_path: str | Path,
        project_id: str = "default",
        metadata: dict[str, Any] | None = None,
        point_id: str | None = None,
    ) -> str:
        """Embed and store image pixels and metadata, without storing an image URL."""
        path = Path(image_path)
        if not path.is_file():
            raise ValueError("image_path must point to an existing image file")

        identifier = point_id or str(
            uuid5(NAMESPACE_URL, f"{project_id}:{path.resolve()}")
        )
        self._upsert(
            self.image_collection,
            identifier,
            self._embed_image(path),
            self._payload("image", project_id, metadata),
        )
        return identifier

    @log_execution
    def insert_many(self, records: Iterable[dict[str, Any]]) -> list[str]:
        """Insert text or image records and return their point IDs."""
        identifiers = []
        for record in records:
            common = {
                key: record[key]
                for key in ("project_id", "metadata", "point_id")
                if key in record
            }
            kind = record.get("kind", "text")
            if kind == "text":
                identifiers.append(self.insert_text(record["text"], **common))
            elif kind == "image":
                identifiers.append(self.insert_image(record["image_path"], **common))
            else:
                raise ValueError("record kind must be 'text' or 'image'")
        return identifiers

    @traceable(name="qdrant.insert_events")
    @log_execution
    def insert_events(
        self,
        events: Iterable[dict[str, Any]],
        project_id: str = "default",
    ) -> list[str]:
        """Embed event captions and store each complete event as payload metadata."""
        records = list(events)
        event_ids = []
        captions = []
        for event in records:
            event_id = event.get("event_id")
            caption = event.get("caption")
            if not isinstance(event_id, str) or not event_id.strip():
                raise ValueError("every event must have a non-empty string event_id")
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"event '{event_id}' must have a non-empty caption")
            event_ids.append(event_id)
            captions.append(caption)

        if len(event_ids) != len(set(event_ids)):
            raise ValueError("event_id values must be unique")
        if not records:
            return []

        vectors = self.text_embedding.embed_documents(captions)
        if len(vectors) != len(records):
            raise ValueError(
                "embedding service returned an unexpected number of vectors"
            )

        points = []
        identifiers = []
        for event, event_id, caption, vector in zip(
            records, event_ids, captions, vectors
        ):
            if len(vector) != self.text_dimensions:
                raise ValueError(
                    f"Text embedding has {len(vector)} dimensions, but "
                    f"OPENAI_TEXT_EMBEDDING_DIMENSIONS={self.text_dimensions}."
                )
            point_id = str(uuid5(NAMESPACE_URL, f"{project_id}:{event_id}"))
            identifiers.append(point_id)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=self._payload(
                        "text", project_id, {"event": event}, text=caption
                    ),
                )
            )

        for start in range(0, len(points), 100):
            self.client.upsert(
                collection_name=self.text_collection,
                points=points[start : start + 100],
                wait=True,
            )
        logger.info(
            "qdrant.events.inserted",
            project_id=project_id,
            event_count=len(points),
            batch_count=(len(points) + 99) // 100,
        )
        return identifiers

    @staticmethod
    @log_execution
    def _project_filter(
        project_id: str,
        event_filters: dict[str, str | bool] | None = None,
    ) -> models.Filter:
        conditions = [
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            )
        ]
        for field, value in (event_filters or {}).items():
            payload_field = _EVENT_FILTER_FIELDS.get(field)
            if payload_field is None:
                raise ValueError(f"unsupported event filter: {field}")
            if field == "is_after_hours":
                if not isinstance(value, bool):
                    raise ValueError("is_after_hours filter must be a boolean")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} filter must be a non-empty string")
            conditions.append(
                models.FieldCondition(
                    key=payload_field,
                    match=models.MatchValue(value=value),
                )
            )
        return models.Filter(must=conditions)

    @log_execution
    def _collections_for(self, kind: str | None) -> list[tuple[str, str]]:
        if kind not in (None, "text", "image"):
            raise ValueError("kind must be None, 'text', or 'image'")
        collections = {
            "text": self.text_collection,
            "image": self.image_collection,
        }
        kinds = ("text", "image") if kind is None else (kind,)
        return [(item, collections[item]) for item in kinds]

    @log_execution
    def _scroll_text_records(
        self,
        project_filter: models.Filter,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.text_collection,
                scroll_filter=project_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                timeout=self.qdrant_timeout,
            )
            for point in points:
                records.append({"id": point.id, **(point.payload or {})})
            if offset is None:
                break
        return records

    @log_execution
    def _keyword_search_text(
        self,
        query: str,
        project_filter: models.Filter,
        limit: int,
    ) -> list[dict[str, Any]]:
        query_tokens = _tokenize_query_or_doc(query, drop_stopwords=True)
        if not query_tokens:
            return []
        query_stems = [_stem_token(tok) for tok in query_tokens]
        records = self._scroll_text_records(project_filter)
        if not records:
            return []

        doc_exact_counts: list[Counter[str]] = []
        doc_stem_counts: list[Counter[str]] = []
        doc_lengths: list[int] = []
        doc_raw_texts: list[str] = []
        df_exact: Counter[str] = Counter()
        df_stem: Counter[str] = Counter()

        for record in records:
            parts: list[str] = []
            text_val = record.get("text")
            if isinstance(text_val, str) and text_val:
                parts.append(text_val)
            event = record.get("event")
            if isinstance(event, dict):
                for key in (
                    "event_id",
                    "global_id",
                    "camera_id",
                    "zone",
                    "event_type",
                    "object_type",
                    "day_of_week",
                ):
                    val = event.get(key)
                    if isinstance(val, str) and val:
                        parts.append(val)
                        if "_" in val:
                            parts.append(val.replace("_", " "))
            combined_text = " ".join(parts).casefold()
            doc_raw_texts.append(combined_text)
            tokens = _tokenize_query_or_doc(combined_text, drop_stopwords=False)
            stems = [_stem_token(tok) for tok in tokens]
            exact_counter = Counter(tokens)
            stem_counter = Counter(stems)
            doc_exact_counts.append(exact_counter)
            doc_stem_counts.append(stem_counter)
            doc_lengths.append(max(1, len(tokens)))
            for term in set(exact_counter):
                df_exact[term] += 1
            for stem in set(stem_counter):
                df_stem[stem] += 1

        num_docs = len(records)
        avg_dl = sum(doc_lengths) / num_docs if num_docs else 1.0
        k1 = 1.5
        b = 0.75

        query_bigrams = [
            f"{query_tokens[i]} {query_tokens[i + 1]}"
            for i in range(len(query_tokens) - 1)
        ]

        scored_hits: list[dict[str, Any]] = []
        for idx, record in enumerate(records):
            exact_c = doc_exact_counts[idx]
            stem_c = doc_stem_counts[idx]
            dl = doc_lengths[idx]
            raw_text = doc_raw_texts[idx]
            score = 0.0

            for q_tok, q_stem in zip(query_tokens, query_stems):
                tf_exact = exact_c.get(q_tok, 0)
                if tf_exact > 0:
                    df = df_exact.get(q_tok, 0)
                    idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                    denom = tf_exact + k1 * (1.0 - b + b * (dl / avg_dl))
                    score += idf * ((tf_exact * (k1 + 1.0)) / denom)
                else:
                    tf_stem = stem_c.get(q_stem, 0)
                    if tf_stem > 0:
                        df = df_stem.get(q_stem, 0)
                        idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                        denom = tf_stem + k1 * (1.0 - b + b * (dl / avg_dl))
                        score += 0.75 * idf * ((tf_stem * (k1 + 1.0)) / denom)

            if score > 0:
                for bigram in query_bigrams:
                    if bigram in raw_text:
                        score += 1.25
                scored_hits.append(
                    {
                        **record,
                        "score": score,
                        "keyword_score": round(score, 4),
                    }
                )

        scored_hits.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        return scored_hits[:limit]

    @log_execution
    def _fuse_hybrid_text_results(
        self,
        semantic_hits: list[dict[str, Any]],
        keyword_hits: list[dict[str, Any]],
        limit: int,
    ) -> list[dict[str, Any]]:
        """Fuse dense and BM25 rankings with Reciprocal Rank Fusion.

        RRF is rank-based, so it cannot tell relevant results from noise on its own.
        Each ranked list is therefore gated by an absolute relevance floor first:
        cosine >= text_semantic_min for dense hits, BM25 >= text_keyword_min for
        keyword hits. Survivors are ranked by sum(1 / (k + rank)) across the lists,
        and anything under text_rrf_min is dropped. A result matching only one list
        can pass only if it clears that list's gate.
        """
        rrf_k = self.text_rrf_k
        semantic_kept = [
            hit
            for hit in semantic_hits
            if float(hit.get("score", 0.0)) >= self.text_semantic_min
        ]
        keyword_kept = [
            hit
            for hit in keyword_hits
            if float(hit.get("keyword_score", hit.get("score", 0.0)))
            >= self.text_keyword_min
        ]

        merged: dict[Any, dict[str, Any]] = {}
        for rank, hit in enumerate(semantic_kept, start=1):
            merged[hit.get("id")] = {
                **hit,
                "semantic_score": round(float(hit.get("score", 0.0)), 4),
                "keyword_score": 0.0,
                "retrieval_source": "semantic",
                "_rrf": 1.0 / (rrf_k + rank),
            }
        for rank, hit in enumerate(keyword_kept, start=1):
            point_id = hit.get("id")
            kw_score = float(hit.get("keyword_score", hit.get("score", 0.0)))
            contribution = 1.0 / (rrf_k + rank)
            entry = merged.get(point_id)
            if entry is not None:
                entry["keyword_score"] = round(kw_score, 4)
                entry["retrieval_source"] = "hybrid"
                entry["_rrf"] += contribution
            else:
                merged[point_id] = {
                    **hit,
                    "semantic_score": 0.0,
                    "keyword_score": round(kw_score, 4),
                    "retrieval_source": "keyword",
                    "_rrf": contribution,
                }

        fused = sorted(merged.values(), key=lambda item: item["_rrf"], reverse=True)
        results: list[dict[str, Any]] = []
        for item in fused:
            if item["_rrf"] < self.text_rrf_min:
                continue
            cleaned = dict(item)
            cleaned["score"] = round(float(cleaned.pop("_rrf")), 5)
            results.append(cleaned)
            if len(results) >= limit:
                break
        return results

    @traceable(name="qdrant.search")
    @log_execution
    def search(
        self,
        query: str,
        project_id: str = "default",
        kind: str | None = None,
        limit: int = 5,
        event_filters: dict[str, str | bool] | None = None,
        hybrid: bool = True,
    ) -> list[dict[str, Any]]:
        """Search text (hybrid dense + BM25 keyword), images, or both collections."""
        if not query.strip():
            raise ValueError("query must not be empty")

        result_limit = max(1, min(int(limit), 50))
        candidate_limit = max(result_limit * 3, 20) if hybrid else result_limit
        project_filter = self._project_filter(project_id, event_filters)
        results = []
        for modality, collection in self._collections_for(kind):
            query_vector = (
                self._embed_text(query)
                if modality == "text"
                else self._embed_image_text(query)
            )
            response = self.client.query_points(
                collection_name=collection,
                query=query_vector,
                query_filter=project_filter,
                limit=candidate_limit if modality == "text" else result_limit,
                score_threshold=(
                    self.text_score_threshold
                    if modality == "text"
                    else self.image_score_threshold
                ),
                with_payload=True,
                timeout=self.qdrant_timeout,
            )
            modality_hits = [
                {"id": point.id, "score": point.score, **(point.payload or {})}
                for point in response.points
            ]
            if modality == "text" and hybrid:
                keyword_hits = self._keyword_search_text(
                    query,
                    project_filter=project_filter,
                    limit=candidate_limit,
                )
                modality_hits = self._fuse_hybrid_text_results(
                    modality_hits,
                    keyword_hits,
                    limit=result_limit,
                )
            results.extend(modality_hits)

        results.sort(key=lambda item: item.get("score", 0), reverse=True)
        logger.info(
            "qdrant.search.completed",
            project_id=project_id,
            kind=kind or "all",
            hit_count=len(results[:result_limit]),
            hybrid=hybrid,
        )
        return results[:result_limit]

    @traceable(name="qdrant.search_by_image")
    @log_execution
    def search_by_image(
        self,
        image_path: str | Path,
        project_id: str = "default",
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Embed a query image and return the nearest indexed images."""
        path = Path(image_path)
        if not path.is_file():
            raise ValueError("image_path must point to an existing image file")
        response = self.client.query_points(
            collection_name=self.image_collection,
            query=self._embed_image(path),
            query_filter=self._project_filter(project_id),
            limit=max(1, min(int(limit), 20)),
            with_payload=True,
            timeout=self.qdrant_timeout,
        )
        return [
            {"id": point.id, "score": point.score, **(point.payload or {})}
            for point in response.points
        ]


    @log_execution
    def _delete_from_collections(
        self,
        selector: models.PointIdsList | models.FilterSelector,
    ) -> None:
        for _, collection in self._collections_for(None):
            self.client.delete(
                collection_name=collection,
                points_selector=selector,
                wait=True,
            )

    @traceable(name="qdrant.delete")
    @log_execution
    def delete(self, point_ids: list[str | int]) -> None:
        """Delete point IDs from the text and image collections."""
        if point_ids:
            self._delete_from_collections(models.PointIdsList(points=point_ids))

    @traceable(name="qdrant.delete_project")
    @log_execution
    def delete_project(self, project_id: str) -> None:
        """Delete all text and image points belonging to a project."""
        selector = models.FilterSelector(filter=self._project_filter(project_id))
        self._delete_from_collections(selector)

    @log_execution
    def close(self) -> None:
        self.client.close()


_instance: VectorDB | None = None


@log_execution
def get_vector_db() -> VectorDB:
    """Return the process-wide VectorDB instance, creating it on first use."""
    global _instance
    if _instance is None:
        _instance = VectorDB()
    return _instance


