"""Embedding retrieval for a small KB. No vector server or retrieval framework needed."""

import hashlib
import json
import math
from pathlib import Path

from openai import OpenAI

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("embedding dimensions must match")
    if not all(math.isfinite(value) for value in left + right):
        raise ValueError("embeddings must contain finite values")
    magnitude = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    if magnitude == 0:
        raise ValueError("embeddings cannot be zero vectors")
    return sum(a * b for a, b in zip(left, right, strict=True)) / magnitude


class Retriever:
    def __init__(self, client: OpenAI, documents: list[dict], cache_path: Path,
                 model: str = DEFAULT_EMBEDDING_MODEL):
        ids = [document["id"] for document in documents]
        if not documents or len(ids) != len(set(ids)):
            raise ValueError("KB documents must be non-empty with unique IDs")
        self.client = client
        self.documents = documents
        self.cache_path = cache_path
        self.model = model
        self._index = None

    def index(self) -> dict:
        if self._index is not None:
            return self._index
        payload = json.dumps({"model": self.model, "documents": self.documents},
                             ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if cached.get("fingerprint") == fingerprint:
                    self._index = cached
                    return cached
            except json.JSONDecodeError:
                pass  # An interrupted cache write is rebuilt; it is not authoritative data.

        texts = [document["title"] + "\n" + document["content"] for document in self.documents]
        self._index = {"fingerprint": fingerprint, "model": self.model,
                       "documents": self.documents, "vectors": self._embed(texts)}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._index, ensure_ascii=False), encoding="utf-8")
        return self._index

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not query.strip() or top_k < 1:
            raise ValueError("query and positive top_k are required")
        index = self.index()
        query_vector = self._embed([query])[0]
        results = []
        for document, vector in zip(index["documents"], index["vectors"], strict=True):
            score = cosine_similarity(query_vector, vector)
            results.append({**document, "evidence_id": f"kb:{document['id']}", "score": round(score, 6)})
        return sorted(results, key=lambda result: result["score"], reverse=True)[:top_k]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise ValueError("embedding response does not match input count")
        return [item.embedding for item in ordered]
