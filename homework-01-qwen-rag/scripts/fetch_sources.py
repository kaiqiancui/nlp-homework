#!/usr/bin/env python3
"""Fetch official Agent/RAG source pages and convert them into local JSON docs.

This script intentionally shells out to curl with ``-k`` so it can work around
local Python certificate-store issues while still preserving raw HTML for audit.
"""

from __future__ import annotations

import argparse
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "raw" / "html"
DEFAULT_SOURCE_DIR = ROOT / "data" / "sources"
DEFAULT_METADATA_PATH = ROOT / "data" / "metadata" / "sources.json"

PROXY_ENV = {
    "HTTP_PROXY": "http://127.0.0.1:7890",
    "HTTPS_PROXY": "http://127.0.0.1:7890",
    "ALL_PROXY": "socks5://127.0.0.1:7890",
    "NO_PROXY": "localhost,127.0.0.1",
}

SOURCES: list[dict[str, Any]] = [
    {
        "slug": "anthropic_building_effective_agents",
        "title": "Building effective agents",
        "source": "Anthropic",
        "date": "2024-12-19",
        "url": "https://www.anthropic.com/engineering/building-effective-agents",
        "required": True,
    },
    {
        "slug": "openai_introducing_deep_research",
        "title": "Introducing deep research",
        "source": "OpenAI",
        "date": "2025-02-02",
        "url": "https://openai.com/index/introducing-deep-research/",
        "required": True,
    },
    {
        "slug": "openai_new_tools_for_building_agents",
        "title": "New tools for building agents",
        "source": "OpenAI",
        "date": "2025-03-11",
        "url": "https://openai.com/index/new-tools-for-building-agents/",
        "required": True,
    },
    {
        "slug": "anthropic_model_context_protocol",
        "title": "Introducing the Model Context Protocol",
        "source": "Anthropic",
        "date": "2024-11-25",
        "url": "https://www.anthropic.com/news/model-context-protocol",
        "required": True,
    },
    {
        "slug": "anthropic_multi_agent_research_system",
        "title": "How we built our multi-agent research system",
        "source": "Anthropic",
        "date": "2025-06-13",
        "url": "https://www.anthropic.com/engineering/built-multi-agent-research-system",
        "required": True,
    },
    {
        "slug": "microsoft_agentic_retrieval_azure_search",
        "title": "Agentic retrieval in Azure AI Search",
        "source": "Microsoft Learn",
        "date": "2026-04",
        "url": "https://learn.microsoft.com/en-us/azure/search/search-agentic-retrieval-concept",
        "required": True,
    },
    {
        "slug": "qwen_agent_features",
        "title": "Qwen-Agent Features",
        "source": "Qwen",
        "date": "2026-03-04",
        "url": "https://qwenlm.github.io/Qwen-Agent/en/guide/get_started/features/",
        "required": True,
    },
    {
        "slug": "qwen_agent_rag",
        "title": "Qwen-Agent RAG",
        "source": "Qwen",
        "date": "2026-03-04",
        "url": "https://qwenlm.github.io/Qwen-Agent/en/guide/core_moduls/rag/",
        "required": True,
    },
    {
        "slug": "qwen3_blog",
        "title": "Qwen3: Think Deeper, Act Faster",
        "source": "Qwen",
        "date": "2025-04-29",
        "url": "https://qwenlm.github.io/blog/qwen3/",
        "required": True,
    },
    {
        "slug": "qwen3_coder_blog",
        "title": "Qwen3-Coder: Agentic Coding in the World",
        "source": "Qwen",
        "date": "2025-07-22",
        "url": "https://qwenlm.github.io/blog/qwen3-coder/",
        "required": True,
    },
    {
        "slug": "openai_computer_using_agent",
        "title": "Computer-Using Agent",
        "source": "OpenAI",
        "date": "2025-01-23",
        "url": "https://openai.com/index/computer-using-agent/",
        "required": False,
    },
    {
        "slug": "openai_deep_research_system_card",
        "title": "Deep research System Card",
        "source": "OpenAI",
        "date": "2025-02-25",
        "url": "https://openai.com/index/deep-research-system-card/",
        "required": False,
    },
    {
        "slug": "google_gemini_2_agentic_era",
        "title": "Introducing Gemini 2.0: our new AI model for the agentic era",
        "source": "Google",
        "date": "2024-12-11",
        "url": "https://blog.google/innovation-and-ai/models-and-research/google-deepmind/google-gemini-ai-update-december-2024/",
        "required": False,
    },
    {
        "slug": "huggingface_open_deep_research",
        "title": "Open Deep Research",
        "source": "Hugging Face",
        "date": "2025",
        "url": "https://huggingface.co/blog/open-deep-research",
        "required": False,
    },
]

BLOCK_TAGS = {
    "article",
    "blockquote",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "p",
    "pre",
    "section",
    "table",
    "td",
    "th",
    "tr",
    "ul",
    "ol",
}
SKIP_TAGS = {"script", "style", "svg", "noscript", "form", "nav", "header", "footer", "aside"}


class ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.pre_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "br":
            self._newline()
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._newline()
            self.parts.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self._newline()
            self.parts.append("- ")
        elif tag == "pre":
            self.pre_depth += 1
            self._newline()
        elif tag in BLOCK_TAGS:
            self._newline()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag == "pre" and self.pre_depth:
            self.pre_depth -= 1
        if tag in BLOCK_TAGS:
            self._newline()

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.pre_depth:
            text = data
        else:
            text = re.sub(r"\s+", " ", data)
        if text.strip():
            self.parts.append(text)

    def _newline(self) -> None:
        if not self.parts or self.parts[-1].endswith("\n"):
            return
        self.parts.append("\n")

    def text(self) -> str:
        return clean_text("".join(self.parts))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch official Agent/RAG source pages.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--limit", type=int, help="Fetch only the first N sources.")
    parser.add_argument("--required-only", action="store_true", help="Skip optional sources.")
    return parser.parse_args()


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n\n".join(lines).strip()


def extract_region(markup: str) -> str:
    for tag in ("main", "article"):
        match = re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", markup, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1)
    body = re.search(r"<body\b[^>]*>(.*?)</body>", markup, flags=re.IGNORECASE | re.DOTALL)
    return body.group(1) if body else markup


def extract_text(markup: str) -> str:
    parser = ReadableTextParser()
    parser.feed(extract_region(markup))
    parser.close()
    text = parser.text()
    return drop_repeated_boilerplate(text)


def drop_repeated_boilerplate(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    seen_short: dict[str, int] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        key = stripped.lower()
        if len(stripped) <= 80:
            seen_short[key] = seen_short.get(key, 0) + 1
            if seen_short[key] > 3:
                continue
        output.append(stripped)
    return "\n\n".join(output).strip()


def trim_to_first_h1(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines[:80]):
        if line.startswith("# "):
            return "\n".join(lines[index:]).strip()
    return text


def remove_between(text: str, start_heading: str, end_heading: str) -> str:
    start = text.find(start_heading)
    if start < 0:
        return text
    end = text.find(end_heading, start + len(start_heading))
    if end < 0:
        return text[:start].strip()
    return (text[:start] + "\n\n" + text[end:]).strip()


def truncate_from_any(text: str, headings: tuple[str, ...]) -> str:
    indexes = [text.find(heading) for heading in headings if text.find(heading) >= 0]
    return text[: min(indexes)].strip() if indexes else text


def prune_source_text(item: dict[str, Any], text: str) -> str:
    text = trim_to_first_h1(text)
    if item["slug"] == "openai_introducing_deep_research":
        text = remove_between(text, "## GPT-4o", "## How it works")
        text = remove_between(text, "### GAIA task examples", "### Expert-Level Tasks")
        text = remove_between(text, "### Expert-level task examples", "## Limitations")
    text = truncate_from_any(
        text,
        (
            "## Authors",
            "## Contributors",
            "## Leadership",
            "# Authors",
            "# Contributors",
            "# Leadership",
        ),
    )
    return clean_text(text)


def run_curl(item: dict[str, Any], raw_path: Path, timeout: int) -> tuple[str, str]:
    env = os.environ.copy()
    env.update(PROXY_ENV)
    cmd = [
        "curl",
        "-k",
        "-L",
        "--compressed",
        "--http1.1",
        "--retry",
        "2",
        "--retry-delay",
        "2",
        "--max-time",
        str(timeout),
        "-A",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
        "-H",
        "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "-H",
        "Accept-Language: en-US,en;q=0.9",
        "-H",
        "Upgrade-Insecure-Requests: 1",
        "-o",
        str(raw_path),
        "-w",
        "%{http_code}\t%{url_effective}",
        item["url"],
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"curl failed with exit {proc.returncode}: {stderr}")
    fields = proc.stdout.strip().split("\t", 1)
    http_code = fields[0] if fields else ""
    effective_url = fields[1] if len(fields) > 1 else item["url"]
    if http_code.startswith(("4", "5")):
        raise RuntimeError(f"curl returned HTTP {http_code} for {effective_url}")
    return http_code, effective_url


def write_doc(item: dict[str, Any], raw_path: Path, source_dir: Path, effective_url: str) -> tuple[Path, int]:
    markup = raw_path.read_text(encoding="utf-8", errors="replace")
    text = prune_source_text(item, extract_text(markup))
    doc = {
        "slug": item["slug"],
        "title": item["title"],
        "source": item["source"],
        "date": item["date"],
        "url": item["url"],
        "effective_url": effective_url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_path": project_path(raw_path),
        "text": text,
    }
    source_dir.mkdir(parents=True, exist_ok=True)
    out_path = source_dir / f"{item['slug']}.json"
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path, len(text)


def write_metadata(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def selected_sources(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = [row for row in SOURCES if not args.required_only or row["required"]]
    if args.limit is not None:
        rows = rows[: args.limit]
    return rows


def main() -> None:
    args = parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.source_dir.mkdir(parents=True, exist_ok=True)

    status_rows: list[dict[str, Any]] = []
    for item in selected_sources(args):
        raw_path = args.raw_dir / f"{item['slug']}.html"
        row: dict[str, Any] = {
            "slug": item["slug"],
            "title": item["title"],
            "url": item["url"],
            "source": item["source"],
            "date": item["date"],
            "required": item["required"],
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
        print(f"Fetching {item['slug']} ...", flush=True)
        try:
            http_code, effective_url = run_curl(item, raw_path, args.timeout)
            out_path, text_chars = write_doc(item, raw_path, args.source_dir, effective_url)
            row.update(
                {
                    "status": "ok" if text_chars >= 1500 else "warning_low_text",
                    "http_code": http_code,
                    "effective_url": effective_url,
                    "raw_path": project_path(raw_path),
                    "source_path": project_path(out_path),
                    "text_chars": text_chars,
                }
            )
            print(f"  -> {row['status']} ({text_chars} chars)", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep per-source status.
            row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  -> failed: {row['error']}", flush=True)
        status_rows.append(row)
        write_metadata(args.metadata, status_rows)

    ok_count = sum(1 for row in status_rows if row["status"] in {"ok", "warning_low_text"})
    fail_count = sum(1 for row in status_rows if row["status"] == "failed")
    print(f"Done. fetched={ok_count}, failed={fail_count}, metadata={args.metadata}")
    if any(row["status"] == "failed" and row["required"] for row in status_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
