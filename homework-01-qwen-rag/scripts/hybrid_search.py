#!/usr/bin/env python3
"""Search chunks with BM25 + semantic Reciprocal Rank Fusion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, EmbeddingError
from src.hybrid_retriever import DEFAULT_EMBEDDINGS_PATH, HybridRetriever
from src.retriever import DEFAULT_CHUNKS_PATH, make_snippet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid search over local chunks.")
    parser.add_argument("query", help="Search query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to show.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks.jsonl.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=DEFAULT_EMBEDDINGS_PATH,
        help="Path to embeddings JSONL.",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument(
        "--keep-alive",
        default="0",
        help='Ollama keep_alive for query embedding. Use empty string to omit.',
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds.")
    parser.add_argument("--snippet-chars", type=int, default=240, help="Maximum snippet characters.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        print("Error: --top-k must be positive", file=sys.stderr)
        return 2

    keep_alive = args.keep_alive if args.keep_alive != "" else None
    try:
        retriever = HybridRetriever.from_jsonl(
            chunks_path=args.chunks,
            embeddings_path=args.embeddings_path,
            embedding_model=args.embedding_model,
            ollama_url=args.ollama_url,
            keep_alive=keep_alive,
            timeout=args.timeout,
        )
        results = retriever.search(args.query, top_k=args.top_k)
    except (EmbeddingError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not results:
        print("No matching chunks found.")
        return 0

    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print("=" * 80)
        print(f"rank: {rank}")
        print(f"rrf_score: {result.score:.6f}")
        print(f"chunk_id: {chunk.get('chunk_id', '')}")
        print(f"title: {chunk.get('title', '')}")
        print(f"section: {chunk.get('section', '')}")
        print(f"url: {chunk.get('url', '')}")
        print(f"snippet: {make_snippet(str(chunk.get('text', '')), args.query, args.snippet_chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
