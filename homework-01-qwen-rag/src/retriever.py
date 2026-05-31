"""Pure standard-library BM25 retriever over JSONL chunks."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data/processed/chunks.jsonl"
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


@dataclass(frozen=True)
class SearchResult:
    """A scored chunk returned by BM25 search."""

    score: float
    chunk: dict[str, Any]


def tokenize(text: str) -> list[str]:
    """Tokenize English-like words and individual CJK characters."""
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def load_chunks(path: Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load chunks from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(chunk, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            chunks.append(chunk)
    return chunks


class BM25Retriever:
    """Small BM25 implementation for local keyword retrieval."""

    def __init__(
        self,
        chunks: Iterable[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: int = 2,
        section_weight: int = 2,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.term_freqs: list[Counter[str]] = []
        self.doc_freqs: Counter[str] = Counter()

        total_length = 0
        for chunk in self.chunks:
            tokens = self._chunk_tokens(chunk, title_weight, section_weight)
            counts = Counter(tokens)
            self.doc_tokens.append(tokens)
            self.term_freqs.append(counts)
            self.doc_freqs.update(counts.keys())
            total_length += len(tokens)

        self.avg_doc_length = total_length / len(self.doc_tokens) if self.doc_tokens else 0.0

    @classmethod
    def from_jsonl(cls, path: Path = DEFAULT_CHUNKS_PATH) -> "BM25Retriever":
        return cls(load_chunks(path))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_terms = tokenize(query)
        if not query_terms or top_k <= 0 or not self.chunks:
            return []

        unique_terms = set(query_terms)
        scored: list[SearchResult] = []
        for index, counts in enumerate(self.term_freqs):
            score = 0.0
            doc_length = len(self.doc_tokens[index])
            for term in unique_terms:
                term_frequency = counts.get(term, 0)
                if term_frequency == 0:
                    continue
                score += self._score_term(term, term_frequency, doc_length)
            if score > 0:
                scored.append(SearchResult(score=score, chunk=self.chunks[index]))

        scored.sort(key=lambda result: (-result.score, str(result.chunk.get("chunk_id", ""))))
        return scored[:top_k]

    def _score_term(self, term: str, term_frequency: int, doc_length: int) -> float:
        doc_count = len(self.chunks)
        doc_frequency = self.doc_freqs.get(term, 0)
        idf = math.log(1 + (doc_count - doc_frequency + 0.5) / (doc_frequency + 0.5))
        denominator = term_frequency + self.k1 * (
            1 - self.b + self.b * doc_length / (self.avg_doc_length or 1.0)
        )
        return idf * (term_frequency * (self.k1 + 1)) / denominator

    @staticmethod
    def _chunk_tokens(chunk: dict[str, Any], title_weight: int, section_weight: int) -> list[str]:
        weighted_parts = [
            str(chunk.get("title", "")) for _ in range(max(0, title_weight))
        ]
        weighted_parts.extend(
            str(chunk.get("section", "")) for _ in range(max(0, section_weight))
        )
        weighted_parts.append(str(chunk.get("text", "")))
        return tokenize("\n".join(weighted_parts))


def make_snippet(text: str, query: str = "", limit: int = 240) -> str:
    """Return a compact snippet, preferring the first query-term hit."""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized

    query_terms = tokenize(query)
    lower_text = normalized.lower()
    hit_positions = [lower_text.find(term) for term in query_terms if lower_text.find(term) >= 0]
    if hit_positions:
        center = min(hit_positions)
        start = max(0, center - limit // 3)
    else:
        start = 0

    end = min(len(normalized), start + limit)
    snippet = normalized[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(normalized):
        snippet += "..."
    return snippet
