#!/usr/bin/env python3
"""Search local chunks with a standard-library BM25 retriever."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import DEFAULT_CHUNKS_PATH, BM25Retriever, make_snippet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search chunks with BM25. This does not call an LLM.")
    parser.add_argument("query", help="Search query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to show.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks.jsonl.")
    parser.add_argument("--snippet-chars", type=int, default=240, help="Maximum snippet characters.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        retriever = BM25Retriever.from_jsonl(args.chunks)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    results = retriever.search(args.query, top_k=args.top_k)
    if not results:
        print("No matching chunks found.")
        return 0

    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print("=" * 80)
        print(f"rank: {rank}")
        print(f"score: {result.score:.4f}")
        print(f"chunk_id: {chunk.get('chunk_id', '')}")
        print(f"title: {chunk.get('title', '')}")
        print(f"section: {chunk.get('section', '')}")
        print(f"url: {chunk.get('url', '')}")
        print(f"snippet: {make_snippet(str(chunk.get('text', '')), args.query, args.snippet_chars)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

