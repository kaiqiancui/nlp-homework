#!/usr/bin/env python3
"""Search embedded chunks with cosine similarity."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_embeddings import DEFAULT_EMBEDDINGS_PATH
from src.embedding import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, EmbeddingError, OllamaEmbedder
from src.retriever import make_snippet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic search over Ollama embeddings.")
    parser.add_argument("query", help="Search query.")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH, help="Embeddings JSONL.")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model for query.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to show.")
    parser.add_argument("--snippet-chars", type=int, default=240, help="Maximum snippet characters.")
    parser.add_argument(
        "--keep-alive",
        default="0",
        help='Ollama keep_alive value for query embedding. Use empty string to omit.',
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds.")
    return parser.parse_args()


def load_embedding_records(path: Path) -> list[dict[str, Any]]:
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

            dim = len(record["embedding"])
            if expected_dim is None:
                expected_dim = dim
            elif dim != expected_dim:
                raise ValueError(f"Embedding dimension mismatch at {path}:{line_number}")
            records.append(record)
    return records


def cosine_similarity(left: list[float], right: list[float]) -> float:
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


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        print("Error: --top-k must be positive", file=sys.stderr)
        return 2

    try:
        records = load_embedding_records(args.embeddings)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not records:
        print("No embeddings found.")
        return 0

    keep_alive = args.keep_alive if args.keep_alive != "" else None
    embedder = OllamaEmbedder(
        model=args.model,
        base_url=args.ollama_url,
        keep_alive=keep_alive,
        timeout=args.timeout,
    )
    try:
        query_embedding = embedder.embed_query(args.query)
        scored = [
            (cosine_similarity(query_embedding, record["embedding"]), record)
            for record in records
        ]
    except (EmbeddingError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    scored.sort(key=lambda item: (-item[0], str(item[1].get("chunk_id", ""))))
    for rank, (score, record) in enumerate(scored[: args.top_k], start=1):
        print("=" * 80)
        print(f"rank: {rank}")
        print(f"score: {score:.6f}")
        print(f"chunk_id: {record.get('chunk_id', '')}")
        print(f"title: {record.get('title', '')}")
        print(f"section: {record.get('section', '')}")
        print(f"url: {record.get('url', '')}")
        print(f"snippet: {make_snippet(str(record.get('text', '')), args.query, args.snippet_chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
