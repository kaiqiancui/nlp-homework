#!/usr/bin/env python3
"""Build a JSONL embedding index from processed chunks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA_URL, EmbeddingError, OllamaEmbedder
from src.retriever import DEFAULT_CHUNKS_PATH, load_chunks

DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "data/processed/embeddings.jsonl"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data/processed/embeddings_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Ollama embeddings for local chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks.jsonl.")
    parser.add_argument("--output", type=Path, default=DEFAULT_EMBEDDINGS_PATH, help="Output JSONL path.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output manifest JSON path.",
    )
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--batch-size", type=int, default=4, help="Chunks to embed per request.")
    parser.add_argument("--limit", type=int, help="Only embed the first N chunks for debugging.")
    parser.add_argument(
        "--keep-alive",
        default="0",
        help='Ollama keep_alive value, e.g. "0", "1m", "5m". Use empty string to omit.',
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout per batch in seconds.")
    return parser.parse_args()


def batched(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def embedding_text(chunk: dict[str, Any]) -> str:
    parts = [
        str(chunk.get("title", "")).strip(),
        str(chunk.get("section", "")).strip(),
        str(chunk.get("text", "")).strip(),
    ]
    return "\n\n".join(part for part in parts if part)


def write_jsonl_record(file, chunk: dict[str, Any], embedding: list[float], model: str) -> None:
    record = dict(chunk)
    record["embedding"] = embedding
    record["embedding_model"] = model
    record["embedding_dim"] = len(embedding)
    file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        print("Error: --batch-size must be positive", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 0:
        print("Error: --limit must be non-negative", file=sys.stderr)
        return 2

    try:
        chunks = load_chunks(args.chunks)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    source_count = len(chunks)
    if args.limit is not None:
        chunks = chunks[: args.limit]

    keep_alive = args.keep_alive if args.keep_alive != "" else None
    embedder = OllamaEmbedder(
        model=args.model,
        base_url=args.ollama_url,
        keep_alive=keep_alive,
        timeout=args.timeout,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp_manifest = args.manifest.with_suffix(args.manifest.suffix + ".tmp")

    started = time.time()
    count = 0
    dimension: int | None = None
    try:
        with tmp_output.open("w", encoding="utf-8") as file:
            for batch_number, batch in enumerate(batched(chunks, args.batch_size), start=1):
                texts = [embedding_text(chunk) for chunk in batch]
                embeddings = embedder.embed(texts)
                for chunk, embedding in zip(batch, embeddings, strict=True):
                    if dimension is None:
                        dimension = len(embedding)
                    elif len(embedding) != dimension:
                        raise EmbeddingError(
                            f"Embedding dimension changed: {len(embedding)} != {dimension}"
                        )
                    write_jsonl_record(file, chunk, embedding, args.model)
                    count += 1
                print(
                    f"embedded {count}/{len(chunks)} chunks "
                    f"(batch {batch_number}, dim {dimension})",
                    flush=True,
                )

        elapsed = time.time() - started
        manifest = {
            "model": args.model,
            "ollama_url": args.ollama_url,
            "keep_alive": keep_alive,
            "source_chunks_path": str(args.chunks),
            "source_chunk_count": source_count,
            "embedded_chunk_count": count,
            "limit": args.limit,
            "batch_size": args.batch_size,
            "embedding_dim": dimension,
            "output_path": str(args.output),
            "elapsed_seconds": round(elapsed, 3),
            "created_at_unix": round(time.time(), 3),
        }
        with tmp_manifest.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write("\n")

        tmp_output.replace(args.output)
        tmp_manifest.replace(args.manifest)
    except (EmbeddingError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {count} embeddings to {args.output}")
    print(f"Wrote manifest to {args.manifest}")
    print(f"Elapsed: {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
