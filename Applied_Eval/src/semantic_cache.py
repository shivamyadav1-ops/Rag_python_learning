"""
Semantic answer cache backed by a persistent ChromaDB collection.

A new question is embedded and compared (cosine) with previously answered
questions. If the best match is above `threshold` and younger than `ttl`
seconds, the stored answer is returned and the retrieval + LLM steps are skipped.

The embedding function is injected so the cache can reuse the vectorstore's
already-loaded embedding model (and the query vector computed for retrieval).
"""

import json
import time
import uuid
from typing import Any, Callable, Optional

import chromadb

# Initial experiment, not a universal threshold.
SIMILARITY_THRESHOLD = 0.88
CACHE_TTL_SECONDS = 3600  # 1 hour


class SemanticCache:
    def __init__(
        self,
        embed_fn: Callable[[str], list[float]],
        path: str = "semantic_cache_db",
        collection_name: str = "semantic_answer",
    ):
        self.embed_fn = embed_fn
        self.client = chromadb.PersistentClient(path=path)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def lookup(
        self,
        question: str,
        vector: Optional[list[float]] = None,
        model: Optional[str] = None,
        threshold: float = SIMILARITY_THRESHOLD,
        ttl_seconds: float = CACHE_TTL_SECONDS,
    ) -> dict[str, Any]:
        """
        Returns a dict that always contains `hit` (bool) and `best_similarity`
        (float | None) so the UI can show near-misses too.
        """
        if self.collection.count() == 0:
            return {"hit": False, "best_similarity": None, "reason": "cache empty"}

        vector = vector if vector is not None else self.embed_fn(question)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": 1,
            "include": ["metadatas", "distances"],
        }
        if model:
            query_kwargs["where"] = {"model": model}

        results = self.collection.query(**query_kwargs)
        if not results["ids"] or not results["ids"][0]:
            return {"hit": False, "best_similarity": None, "reason": "no entry for model"}

        entry_id = results["ids"][0][0]
        similarity = 1.0 - float(results["distances"][0][0])
        metadata = results["metadatas"][0][0]

        if similarity < threshold:
            return {"hit": False, "best_similarity": similarity, "reason": "below threshold"}

        age = time.time() - float(metadata.get("created_at", 0))
        if age > ttl_seconds:
            self.collection.delete(ids=[entry_id])
            return {"hit": False, "best_similarity": similarity, "reason": "expired (evicted)"}

        return {
            "hit": True,
            "best_similarity": similarity,
            "answer": metadata["answer"],
            "matched_question": metadata.get("question", ""),
            "age_seconds": age,
            "sources": json.loads(metadata.get("sources_json", "[]")),
            "original_metrics": json.loads(metadata.get("metrics_json", "{}")),
        }

    def save(
        self,
        question: str,
        answer: str,
        vector: Optional[list[float]] = None,
        model: str = "",
        sources: Optional[list[dict]] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        vector = vector if vector is not None else self.embed_fn(question)
        self.collection.add(
            ids=[str(uuid.uuid4())],
            embeddings=[vector],
            metadatas=[
                {
                    "question": question,
                    "answer": answer,
                    "model": model,
                    "created_at": time.time(),
                    "sources_json": json.dumps(sources or [], default=str),
                    "metrics_json": json.dumps(metrics or {}, default=str),
                }
            ],
        )

    def size(self) -> int:
        return self.collection.count()

    def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
