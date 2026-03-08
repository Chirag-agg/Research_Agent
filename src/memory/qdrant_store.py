"""Qdrant-backed vector store implementation."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import uuid
from typing import Dict, List, Optional, Any

QdrantClient: Optional[Any] = None
qm: Optional[Any] = None
try:
    qdrant_module = importlib.import_module("qdrant_client")
    QdrantClient = getattr(qdrant_module, "QdrantClient", None)
    qm = importlib.import_module("qdrant_client.http.models")
except Exception:
    QdrantClient = None
    qm = None

from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class QdrantStore(VectorStore):
    """VectorStore implementation using Qdrant as the backend."""

    def __init__(self, collection: str = "research_memory"):
        self.collection = collection
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "1536"))

        if QdrantClient is None or qm is None:
            raise ImportError(
                "qdrant-client is not installed. Install it with 'pip install qdrant-client'."
            )

        self._qm = qm

        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")

        try:
            if url:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=5.0)
                logger.info("Qdrant client initialized (cloud) at %s", url)
            else:
                self.client = QdrantClient(host="localhost", port=6333, timeout=5.0)
                logger.info("Qdrant client initialized (local) at http://localhost:6333")

            self._ensure_collection()
        except Exception as e:
            logger.error(
                "Qdrant client initialization failed: %s. "
                "This may be due to network issues, invalid credentials, or the cluster being unavailable. "
                "Semantic memory will be disabled.",
                str(e)
            )
            raise

    def _ensure_collection(self) -> None:
        """Create collection if missing and validate vector size when present."""
        exists = self.client.collection_exists(self.collection)
        if exists:
            try:
                info = self.client.get_collection(self.collection)
                current_size = info.config.params.vectors.size  # type: ignore[attr-defined]
                if current_size != self.embedding_dim:
                    logger.warning(
                        "Qdrant collection '%s' vector size (%s) != EMBEDDING_DIM (%s); using existing size",
                        self.collection,
                        current_size,
                        self.embedding_dim,
                    )
                    # Keep runtime aligned with persisted collection to prevent upsert/search errors.
                    self.embedding_dim = int(current_size)
            except Exception as e:
                logger.warning("Could not validate Qdrant collection '%s': %s", self.collection, e)
            return

        logger.info("Creating Qdrant collection '%s' (size=%s, distance=cosine)", self.collection, self.embedding_dim)
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=self._qm.VectorParams(
                size=self.embedding_dim,
                distance=self._qm.Distance.COSINE,
            ),
        )

    async def _to_thread(self, func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    def _normalize_point_id(self, raw_id: Any) -> Any:
        """Convert arbitrary IDs into Qdrant-compatible point IDs."""
        if isinstance(raw_id, int):
            return raw_id

        raw = str(raw_id)
        if raw.isdigit():
            try:
                return int(raw)
            except Exception:
                pass

        try:
            # Keep valid UUIDs as-is.
            return str(uuid.UUID(raw))
        except Exception:
            # Stable fallback UUID for any string ID.
            return str(uuid.uuid5(uuid.NAMESPACE_DNS, raw))

    async def upsert(self, id: str, vector: List[float], payload: Dict) -> None:
        point_id = self._normalize_point_id(id)
        await self._to_thread(
            self.client.upsert,
            collection_name=self.collection,
            points=[self._qm.PointStruct(id=point_id, vector=vector, payload=payload)],
        )

    async def search(self, vector: List[float], top_k: int = 5) -> List[Dict]:
        """Search nearest vectors and return score, payload, and derived confidence."""
        if hasattr(self.client, "search"):
            result = await self._to_thread(
                self.client.search,
                collection_name=self.collection,
                query_vector=vector,
                limit=top_k,
            )
        elif hasattr(self.client, "query_points"):
            qp = await self._to_thread(
                self.client.query_points,
                collection_name=self.collection,
                query=vector,
                limit=top_k,
            )
            # Newer clients return an object with ``points``; older may return list-like.
            result = getattr(qp, "points", qp)
        else:
            raise AttributeError("Qdrant client does not support vector search APIs")

        def _to_confidence(score: float) -> float:
            # Qdrant cosine scores are similarity; clamp to [0,1] for downstream weighting
            try:
                return max(0.0, min(1.0, score))
            except Exception:
                return 0.0

        return [
            {
                "id": hit.id,
                "score": hit.score,
                "confidence": _to_confidence(hit.score),
                "payload": hit.payload,
            }
            for hit in result
        ]

    async def delete(self, id: str) -> None:
        await self._to_thread(
            self.client.delete,
            collection_name=self.collection,
            points_selector=self._qm.PointIdsList(points=[id]),
        )
