"""Ollama embedding helpers for local semantic search."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence


DEFAULT_EMBED_MODEL = "qwen3-embedding:0.6b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class EmbeddingError(RuntimeError):
    """Raised when Ollama cannot produce usable embeddings."""


@dataclass(frozen=True)
class OllamaEmbedder:
    """Small standard-library client for Ollama's /api/embed endpoint."""

    model: str = DEFAULT_EMBED_MODEL
    base_url: str = DEFAULT_OLLAMA_URL
    keep_alive: str | None = "0"
    timeout: float = 120.0

    def embed(self, texts: Sequence[str] | str) -> list[list[float]]:
        """Embed one or more strings and return one vector per input."""
        if isinstance(texts, str):
            inputs = [texts]
        else:
            inputs = list(texts)

        if not inputs:
            return []
        if any(not isinstance(text, str) for text in inputs):
            raise TypeError("OllamaEmbedder.embed expects strings")

        payload: dict[str, Any] = {"model": self.model, "input": inputs}
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        response = self._post_json("/api/embed", payload)
        embeddings = _extract_embeddings(response)
        if len(embeddings) != len(inputs):
            raise EmbeddingError(
                f"Ollama returned {len(embeddings)} embeddings for {len(inputs)} inputs"
            )
        _validate_dimensions(embeddings)
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        embeddings = self.embed(text)
        if not embeddings:
            raise EmbeddingError("Ollama returned no embedding for query")
        return embeddings[0]

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise EmbeddingError(f"Could not connect to Ollama at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise EmbeddingError(f"Ollama returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise EmbeddingError("Ollama returned a non-object JSON response")
        if "error" in parsed:
            raise EmbeddingError(str(parsed["error"]))
        return parsed


def _extract_embeddings(response: dict[str, Any]) -> list[list[float]]:
    """Accept current and older Ollama embed response shapes."""
    raw = response.get("embeddings")
    if raw is None:
        raw = response.get("embedding")
        if raw is not None and raw and isinstance(raw, list) and isinstance(raw[0], (int, float)):
            raw = [raw]

    if raw is None:
        raise EmbeddingError(f"Ollama response missing embeddings field: {sorted(response)}")
    if not isinstance(raw, list):
        raise EmbeddingError("Ollama embeddings field is not a list")

    embeddings: list[list[float]] = []
    for index, vector in enumerate(raw):
        if not isinstance(vector, list) or not vector:
            raise EmbeddingError(f"Embedding {index} is empty or not a list")
        try:
            embeddings.append([float(value) for value in vector])
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(f"Embedding {index} contains non-numeric values") from exc
    return embeddings


def _validate_dimensions(embeddings: Sequence[Sequence[float]]) -> None:
    if not embeddings:
        return
    dimension = len(embeddings[0])
    if dimension <= 0:
        raise EmbeddingError("Embedding dimension is zero")
    for index, vector in enumerate(embeddings[1:], start=1):
        if len(vector) != dimension:
            raise EmbeddingError(
                f"Embedding dimension mismatch at index {index}: {len(vector)} != {dimension}"
            )
