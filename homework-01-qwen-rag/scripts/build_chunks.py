#!/usr/bin/env python3
"""Build local document chunks from Markdown, text, and simple JSON sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/sources"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data/processed/chunks.jsonl"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data/processed/manifest.json"

SUPPORTED_SUFFIXES = {".md", ".txt", ".json"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class SourceDoc:
    doc_id: str
    title: str
    url: str
    source_path: str
    text: str


@dataclass(frozen=True)
class Section:
    name: str
    text: str


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def stable_id(*parts: str, length: int = 16) -> str:
    raw = "\n".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:length]


def title_from_text(path: Path, text: str, fallback: str | None = None) -> str:
    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            return match.group(2).strip()
    if fallback:
        return fallback.strip()
    return path.stem


def extract_json_text(item: dict[str, Any]) -> str:
    for key in ("text", "content"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def iter_json_docs(path: Path, input_dir: Path) -> Iterable[SourceDoc]:
    try:
        payload = json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        records = []

    rel_path = path.relative_to(input_dir).as_posix() if path.is_relative_to(input_dir) else path.name
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        text = normalize_text(extract_json_text(record))
        if not text:
            continue
        title = str(record.get("title") or title_from_text(path, text)).strip()
        url = str(record.get("url") or "").strip()
        doc_id = stable_id(rel_path, str(index), title, url)
        yield SourceDoc(
            doc_id=doc_id,
            title=title,
            url=url,
            source_path=f"data/sources/{rel_path}",
            text=text,
        )


def iter_source_docs(input_dir: Path) -> Iterable[SourceDoc]:
    if not input_dir.exists():
        return

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.suffix.lower() == ".json":
            yield from iter_json_docs(path, input_dir)
            continue

        text = normalize_text(read_text(path))
        if not text:
            continue
        rel_path = path.relative_to(input_dir).as_posix() if path.is_relative_to(input_dir) else path.name
        title = title_from_text(path, text)
        yield SourceDoc(
            doc_id=stable_id(rel_path, title),
            title=title,
            url="",
            source_path=f"data/sources/{rel_path}",
            text=text,
        )


def split_sections(text: str) -> list[Section]:
    current_lines: list[str] = []
    heading_stack: list[tuple[int, str]] = []
    sections: list[Section] = []

    def current_name() -> str:
        names = [name for _, name in heading_stack]
        return " > ".join(names) if names else "正文"

    def flush() -> None:
        section_text = normalize_text("\n".join(current_lines))
        if section_text:
            sections.append(Section(name=current_name(), text=section_text))
        current_lines.clear()

    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack[:] = [(old_level, old_title) for old_level, old_title in heading_stack if old_level < level]
            heading_stack.append((level, title))
        else:
            current_lines.append(line)

    flush()
    if not sections and text.strip():
        return [Section(name="正文", text=normalize_text(text))]
    return sections


def split_paragraphs(text: str) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    return paragraphs or [text.strip()]


def split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start += step
    return [chunk for chunk in chunks if chunk]


def tail_overlap(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    return text[-overlap:].lstrip()


def chunk_section(section: Section, chunk_size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    for paragraph in split_paragraphs(section.text):
        pieces.extend(split_long_text(paragraph, chunk_size, overlap))

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer}\n\n{piece}".strip() if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue

        if buffer:
            chunks.append(buffer)
            prefix = tail_overlap(buffer, overlap)
            buffer = f"{prefix}\n\n{piece}".strip() if prefix else piece
        else:
            chunks.append(piece)
            buffer = ""

        while len(buffer) > chunk_size:
            forced = buffer[:chunk_size].strip()
            chunks.append(forced)
            prefix = tail_overlap(forced, overlap)
            buffer = f"{prefix}{buffer[chunk_size:]}".strip()

    if buffer:
        chunks.append(buffer)
    return chunks


def build_chunks(docs: Iterable[SourceDoc], chunk_size: int, overlap: int) -> tuple[list[dict[str, Any]], int]:
    chunks: list[dict[str, Any]] = []
    doc_count = 0
    for doc in docs:
        doc_count += 1
        chunk_index = 0
        for section in split_sections(doc.text):
            for text in chunk_section(section, chunk_size, overlap):
                chunk_id = f"{doc.doc_id}-{chunk_index:04d}"
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "url": doc.url,
                        "source_path": doc.source_path,
                        "section": section.name,
                        "chunk_index": chunk_index,
                        "text": text,
                        "char_count": len(text),
                    }
                )
                chunk_index += 1
    return chunks, doc_count


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_manifest(
    path: Path,
    doc_count: int,
    chunk_count: int,
    input_dir: Path,
    output_path: Path,
    chunk_size: int,
    overlap: int,
) -> None:
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "document_count": doc_count,
        "chunk_count": chunk_count,
        "input_dir": project_path(input_dir),
        "output_path": project_path(output_path),
        "parameters": {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "supported_suffixes": sorted(SUPPORTED_SUFFIXES),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build chunks from local source documents.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Directory containing .md, .txt, .json files.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output chunks JSONL path.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Output manifest JSON path.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Target maximum chunk size in characters.")
    parser.add_argument("--overlap", type=int, default=120, help="Character overlap between adjacent chunks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        raise SystemExit("--overlap must be >= 0 and smaller than --chunk-size")

    chunks, doc_count = build_chunks(iter_source_docs(args.input_dir), args.chunk_size, args.overlap)
    write_jsonl(args.output, chunks)
    write_manifest(args.manifest, doc_count, len(chunks), args.input_dir, args.output, args.chunk_size, args.overlap)
    print(f"Processed {doc_count} document(s), wrote {len(chunks)} chunk(s) to {args.output}")
    print(f"Wrote manifest to {args.manifest}")


if __name__ == "__main__":
    main()
