"""Semantic and hybrid retrievers over the local chunk corpus."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.embedding import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, OllamaEmbedder
from src.retriever import DEFAULT_CHUNKS_PATH, PROJECT_ROOT, BM25Retriever, SearchResult, load_chunks


DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "data/processed/embeddings.jsonl"
QUERY_EXPANSIONS = {
    "什么是": "what is",
    "智能体检索": "agentic retrieval",
    "智能检索": "agentic retrieval",
    "检索增强生成": "retrieval augmented generation RAG",
    "工具调用": "tool calling",
    "深度研究": "deep research",
}


def load_embedding_records(path: Path = DEFAULT_EMBEDDINGS_PATH) -> list[dict[str, Any]]:
    """Load embedded chunk records from JSONL and validate vector dimensions."""
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}")

    records: list[dict[str, Any]] = []
    expected_dim: int | None = None
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc

            embedding = record.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise ValueError(f"Missing embedding at {path}:{line_number}")
            try:
                record["embedding"] = [float(value) for value in embedding]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric embedding at {path}:{line_number}") from exc

            dimension = len(record["embedding"])
            if expected_dim is None:
                expected_dim = dimension
            elif dimension != expected_dim:
                raise ValueError(f"Embedding dimension mismatch at {path}:{line_number}")
            records.append(record)
    return records


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity for two same-length vectors."""
    if len(left) != len(right):
        raise ValueError(f"Dimension mismatch: {len(left)} != {len(right)}")

    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


class SemanticRetriever:
    """Cosine-similarity retriever backed by precomputed Ollama embeddings."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        embedder: OllamaEmbedder | None = None,
        min_text_chars: int = 0,
    ) -> None:
        self.records = [
            record for record in records if int(record.get("char_count", 0)) >= min_text_chars
        ]
        self.embedder = embedder or OllamaEmbedder()

    @classmethod
    def from_jsonl(
        cls,
        path: Path = DEFAULT_EMBEDDINGS_PATH,
        *,
        model: str = DEFAULT_EMBED_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        keep_alive: str | None = "0",
        timeout: float = 120.0,
        min_text_chars: int = 0,
    ) -> "SemanticRetriever":
        embedder = OllamaEmbedder(
            model=model,
            base_url=base_url,
            keep_alive=keep_alive,
            timeout=timeout,
        )
        return cls(load_embedding_records(path), embedder=embedder, min_text_chars=min_text_chars)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0 or not query.strip() or not self.records:
            return []

        query_embedding = self.embedder.embed_query(expand_query_for_corpus(query))
        scored = [
            SearchResult(
                score=cosine_similarity(query_embedding, record["embedding"]),
                chunk=_record_to_chunk(record),
            )
            for record in self.records
        ]
        scored.sort(key=lambda result: (-result.score, str(result.chunk.get("chunk_id", ""))))
        return scored[:top_k]


class HybridRetriever:
    """Fuse BM25 and semantic ranks with Reciprocal Rank Fusion."""

    def __init__(
        self,
        *,
        bm25: BM25Retriever,
        semantic: SemanticRetriever,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.semantic = semantic
        self.rrf_k = rrf_k

    @classmethod
    def from_jsonl(
        cls,
        *,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        embedding_model: str = DEFAULT_EMBED_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        keep_alive: str | None = "0",
        timeout: float = 120.0,
        rrf_k: int = 60,
        semantic_min_text_chars: int = 200,
    ) -> "HybridRetriever":
        chunks = load_chunks(chunks_path)
        semantic = SemanticRetriever.from_jsonl(
            embeddings_path,
            model=embedding_model,
            base_url=ollama_url,
            keep_alive=keep_alive,
            timeout=timeout,
            min_text_chars=semantic_min_text_chars,
        )
        return cls(bm25=BM25Retriever(chunks), semantic=semantic, rrf_k=rrf_k)

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        candidate_k: int | None = None,
    ) -> list[SearchResult]:
        if top_k <= 0:
            return []

        depth = candidate_k or max(top_k * 4, top_k, 20)
        expanded_query = expand_query_for_corpus(query)
        ranked_lists = [
            self.bm25.search(expanded_query, top_k=depth),
            self.semantic.search(expanded_query, top_k=depth),
        ]
        return reciprocal_rank_fusion(ranked_lists, top_k=top_k, rrf_k=self.rrf_k)


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    *,
    top_k: int,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """Fuse ranked result lists, preserving one chunk per chunk_id."""
    fused_scores: dict[str, float] = {}
    chunks: dict[str, dict[str, Any]] = {}

    for ranked in ranked_lists:
        for rank, result in enumerate(ranked, start=1):
            chunk_id = str(result.chunk.get("chunk_id", ""))
            if not chunk_id:
                continue
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunks.setdefault(chunk_id, result.chunk)

    fused = [
        SearchResult(score=score, chunk=chunks[chunk_id])
        for chunk_id, score in fused_scores.items()
    ]
    fused.sort(key=lambda result: (-result.score, str(result.chunk.get("chunk_id", ""))))
    return fused[:top_k]


def expand_query_for_corpus(query: str) -> str:
    """Add a few bilingual technical aliases used by this mostly English corpus."""
    additions = [
        expansion
        for phrase, expansion in QUERY_EXPANSIONS.items()
        if phrase in query and expansion.lower() not in query.lower()
    ]
    if not additions:
        return query
    return " ".join([query, *additions])


def _record_to_chunk(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in {"embedding", "embedding_model", "embedding_dim"}
    }
