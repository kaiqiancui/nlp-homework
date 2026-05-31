#!/usr/bin/env python3
"""Inspect generated chunks by keyword or random sampling."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data/processed/chunks.jsonl"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"Chunks file not found: {path}")
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return chunks


def clip_text(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def print_chunk(chunk: dict[str, Any], index: int, text_limit: int) -> None:
    print("=" * 80)
    print(f"[{index}] {chunk.get('chunk_id', '')}")
    print(f"title: {chunk.get('title', '')}")
    print(f"section: {chunk.get('section', '')}")
    print(f"source: {chunk.get('source_path', '')}")
    if chunk.get("url"):
        print(f"url: {chunk.get('url')}")
    print(f"chars: {chunk.get('char_count', '')}")
    print(clip_text(str(chunk.get("text", "")), text_limit))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect chunks from a JSONL file.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="chunks.jsonl path.")
    parser.add_argument("--keyword", help="Filter chunks containing this keyword.")
    parser.add_argument("--limit", type=int, default=5, help="Number of chunks to show.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--text-limit", type=int, default=500, help="Maximum displayed text characters per chunk.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks = load_chunks(args.chunks)
    if args.keyword:
        keyword = args.keyword.lower()
        chunks = [
            chunk
            for chunk in chunks
            if keyword in str(chunk.get("text", "")).lower()
            or keyword in str(chunk.get("title", "")).lower()
            or keyword in str(chunk.get("section", "")).lower()
        ]

    if not chunks:
        print("No chunks matched.")
        return

    random.seed(args.seed)
    sample_size = min(max(0, args.limit), len(chunks))
    selected = random.sample(chunks, sample_size)
    for index, chunk in enumerate(selected, start=1):
        print_chunk(chunk, index, args.text_limit)


if __name__ == "__main__":
    main()
