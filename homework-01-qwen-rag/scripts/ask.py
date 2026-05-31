#!/usr/bin/env python3
"""Retrieve local evidence and ask Ollama for a grounded answer."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding import DEFAULT_EMBED_MODEL, EmbeddingError
from src.hybrid_retriever import (
    DEFAULT_EMBEDDINGS_PATH,
    HybridRetriever,
    SemanticRetriever,
)
from src.retriever import DEFAULT_CHUNKS_PATH, BM25Retriever, SearchResult, make_snippet


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval, then ask Ollama using retrieved evidence.")
    parser.add_argument("query", help="Question to answer.")
    parser.add_argument(
        "--retriever",
        choices=("bm25", "semantic", "hybrid"),
        default="hybrid",
        help="Retrieval strategy to use before generation.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of evidence chunks to retrieve.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks.jsonl.")
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=DEFAULT_EMBEDDINGS_PATH,
        help="Path to precomputed embeddings JSONL for semantic or hybrid retrieval.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help="Ollama embedding model used for semantic query embedding.",
    )
    parser.add_argument(
        "--keep-alive",
        default="0",
        help='Ollama keep_alive for the embedding query. Default "0" unloads it before generation.',
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL), help="Ollama base URL.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Ollama request timeout in seconds.")
    parser.add_argument("--num-predict", type=int, default=256, help="Maximum tokens Ollama should generate.")
    parser.add_argument("--temperature", type=float, default=0.1, help="Ollama sampling temperature.")
    return parser.parse_args()


def build_prompt(query: str, results: list[SearchResult]) -> str:
    evidence_blocks = []
    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        evidence_blocks.append(
            "\n".join(
                [
                    f"[{index}] chunk_id: {chunk.get('chunk_id', '')}",
                    f"title: {chunk.get('title', '')}",
                    f"section: {chunk.get('section', '')}",
                    f"url: {chunk.get('url', '')}",
                    f"text: {chunk.get('text', '')}",
                ]
            )
        )
    evidence = "\n\n".join(evidence_blocks)
    return f"""你是一个严谨的 RAG 问答助手。请只根据下面提供的证据回答问题。

要求：
- 不要使用证据之外的知识。
- 每个关键结论后引用对应的 chunk_id。
- 如果证据不足或资料中没有明确说明，请回答“资料中未明确说明”。
- 回答要简洁、准确。

问题：
{query}

证据：
{evidence}
"""


def call_ollama(
    prompt: str,
    *,
    model: str,
    base_url: str,
    timeout: float,
    num_predict: int,
    temperature: float,
) -> str:
    endpoint = base_url.rstrip("/") + "/api/generate"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "temperature": temperature,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {details or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {endpoint}. Start Ollama or set OLLAMA_URL. Details: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Ollama request timed out after {timeout} seconds.") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Ollama returned invalid JSON: {exc}") from exc

    if "error" in parsed:
        raise RuntimeError(f"Ollama error: {parsed['error']}")
    answer = parsed.get("response")
    if not isinstance(answer, str):
        raise RuntimeError("Ollama response did not include a text 'response' field.")
    return answer.strip()


def retrieve_evidence(args: argparse.Namespace) -> list[SearchResult]:
    keep_alive = args.keep_alive if args.keep_alive != "" else None
    if args.retriever == "bm25":
        return BM25Retriever.from_jsonl(args.chunks).search(args.query, top_k=args.top_k)

    if args.retriever == "semantic":
        semantic = SemanticRetriever.from_jsonl(
            args.embeddings_path,
            model=args.embedding_model,
            base_url=args.ollama_url,
            keep_alive=keep_alive,
            timeout=args.timeout,
        )
        return semantic.search(args.query, top_k=args.top_k)

    hybrid = HybridRetriever.from_jsonl(
        chunks_path=args.chunks,
        embeddings_path=args.embeddings_path,
        embedding_model=args.embedding_model,
        ollama_url=args.ollama_url,
        keep_alive=keep_alive,
        timeout=args.timeout,
    )
    return hybrid.search(args.query, top_k=args.top_k)


def print_evidence(results: list[SearchResult], query: str) -> None:
    print("Retrieved evidence:")
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"- [{rank}] score={result.score:.4f} chunk_id={chunk.get('chunk_id', '')}")
        print(f"  title={chunk.get('title', '')}")
        print(f"  section={chunk.get('section', '')}")
        print(f"  url={chunk.get('url', '')}")
        print(f"  snippet={make_snippet(str(chunk.get('text', '')), query, 180)}")


def main() -> int:
    args = parse_args()
    try:
        results = retrieve_evidence(args)
    except (EmbeddingError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not results:
        print("No matching chunks found. Cannot ask Ollama without evidence.")
        return 0

    print(f"Retriever: {args.retriever}")
    print_evidence(results, args.query)
    print("\nAnswer:", flush=True)

    prompt = build_prompt(args.query, results)
    try:
        print(
            call_ollama(
                prompt,
                model=args.model,
                base_url=args.ollama_url,
                timeout=args.timeout,
                num_predict=args.num_predict,
                temperature=args.temperature,
            )
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
