#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_ROOT="${DEMO_OUT_DIR:-$ROOT/runs/demo_outputs}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$OUT_ROOT/$RUN_ID"

GEN_MODEL="${GEN_MODEL:-qwen3:4b-instruct}"
EMBED_MODEL="${EMBED_MODEL:-qwen3-embedding:0.6b}"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
TOP_K="${TOP_K:-5}"
TIMEOUT="${TIMEOUT:-180}"
TEMPERATURE="${TEMPERATURE:-0.1}"
KEEP_ALIVE="${KEEP_ALIVE:-0}"
STOP_AFTER_CASE="${STOP_AFTER_CASE:-1}"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/run_demos.sh list
  ./scripts/run_demos.sh preflight
  ./scripts/run_demos.sh smoke
  ./scripts/run_demos.sh demo1
  ./scripts/run_demos.sh demo2
  ./scripts/run_demos.sh demo3
  ./scripts/run_demos.sh demo4
  ./scripts/run_demos.sh all

Demos:
  demo1  English Azure agentic retrieval question
  demo2  Chinese cross-language agentic retrieval question
  demo3  Anthropic workflow vs autonomous agent question
  demo4  Qwen-Agent RAG module question

Environment overrides:
  GEN_MODEL=qwen3:4b-instruct
  EMBED_MODEL=qwen3-embedding:0.6b
  OLLAMA_URL=http://127.0.0.1:11434
  TOP_K=5
  TIMEOUT=180
  STOP_AFTER_CASE=1
  DEMO_OUT_DIR=/path/to/output
EOF
}

list_demos() {
  cat <<'EOF'
demo1: What is agentic retrieval in Azure AI Search?
demo2: 什么是智能体检索？
demo3: 为什么 Anthropic 建议优先使用 workflow，而不是一开始就构建复杂 autonomous agent？
demo4: Qwen-Agent 的 RAG 模块支持什么能力？
EOF
}

ensure_file() {
  local path="$1"
  local hint="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    echo "Hint: $hint" >&2
    exit 1
  fi
}

preflight() {
  ensure_file "data/processed/chunks.jsonl" "python3 scripts/build_chunks.py --chunk-size 1000 --overlap 120"
  ensure_file "data/processed/embeddings.jsonl" "python3 scripts/build_embeddings.py --batch-size 4"

  if ! command -v ollama >/dev/null 2>&1; then
    echo "Missing ollama command. Start/install Ollama first." >&2
    exit 1
  fi
  if ! ollama show "$GEN_MODEL" >/dev/null 2>&1; then
    echo "Ollama model not found: $GEN_MODEL" >&2
    echo "Hint: ollama pull $GEN_MODEL" >&2
    exit 1
  fi
  if ! ollama show "$EMBED_MODEL" >/dev/null 2>&1; then
    echo "Ollama embedding model not found: $EMBED_MODEL" >&2
    echo "Hint: ollama pull $EMBED_MODEL" >&2
    exit 1
  fi

  echo "Preflight OK"
  echo "Project: $ROOT"
  echo "Generation model: $GEN_MODEL"
  echo "Embedding model: $EMBED_MODEL"
  echo "Output root: $OUT_ROOT"
}

stop_models() {
  if command -v ollama >/dev/null 2>&1; then
    ollama stop "$EMBED_MODEL" >/dev/null 2>&1 || true
    ollama stop "$GEN_MODEL" >/dev/null 2>&1 || true
  fi
  echo "Stopped Ollama demo models if they were loaded."
}

run_search_smoke() {
  mkdir -p "$OUT_DIR"
  local outfile="$OUT_DIR/00_hybrid_search_smoke.txt"
  {
    echo "### Smoke Test: hybrid retrieval only"
    echo "Started at: $(date)"
    echo "Output file: $outfile"
    echo
    echo "$ python3 scripts/hybrid_search.py \"What is agentic retrieval in Azure AI Search?\" --top-k $TOP_K --embedding-model $EMBED_MODEL --embeddings-path data/processed/embeddings.jsonl --keep-alive $KEEP_ALIVE --timeout $TIMEOUT"
    echo
  } | tee "$outfile"

  set +e
  python3 scripts/hybrid_search.py \
    "What is agentic retrieval in Azure AI Search?" \
    --top-k "$TOP_K" \
    --embedding-model "$EMBED_MODEL" \
    --embeddings-path data/processed/embeddings.jsonl \
    --keep-alive "$KEEP_ALIVE" \
    --timeout "$TIMEOUT" 2>&1 | tee -a "$outfile"
  local status=${PIPESTATUS[0]}
  set -e

  echo | tee -a "$outfile"
  echo "Exit status: $status" | tee -a "$outfile"
  stop_models | tee -a "$outfile"
  return "$status"
}

run_ask_case() {
  local slug="$1"
  local title="$2"
  local query="$3"
  local num_predict="$4"

  mkdir -p "$OUT_DIR"
  local outfile="$OUT_DIR/${slug}.txt"

  {
    echo "### Demo: $title"
    echo "Started at: $(date)"
    echo "Project: $ROOT"
    echo "Output file: $outfile"
    echo "Question: $query"
    echo "Retriever: hybrid"
    echo "Generation model: $GEN_MODEL"
    echo "Embedding model: $EMBED_MODEL"
    echo
    echo "$ /usr/bin/time -p python3 scripts/ask.py \"$query\" --retriever hybrid --top-k $TOP_K --embedding-model $EMBED_MODEL --embeddings-path data/processed/embeddings.jsonl --keep-alive $KEEP_ALIVE --model $GEN_MODEL --num-predict $num_predict --temperature $TEMPERATURE --timeout $TIMEOUT"
    echo
  } | tee "$outfile"

  set +e
  /usr/bin/time -p python3 scripts/ask.py \
    "$query" \
    --retriever hybrid \
    --top-k "$TOP_K" \
    --embedding-model "$EMBED_MODEL" \
    --embeddings-path data/processed/embeddings.jsonl \
    --keep-alive "$KEEP_ALIVE" \
    --model "$GEN_MODEL" \
    --num-predict "$num_predict" \
    --temperature "$TEMPERATURE" \
    --timeout "$TIMEOUT" 2>&1 | tee -a "$outfile"
  local status=${PIPESTATUS[0]}
  set -e

  echo | tee -a "$outfile"
  echo "Exit status: $status" | tee -a "$outfile"
  if [[ "$STOP_AFTER_CASE" == "1" ]]; then
    stop_models | tee -a "$outfile"
  fi
  echo "Saved output: $outfile"
  return "$status"
}

run_demo_by_name() {
  local name="$1"
  case "$name" in
    demo1|1|agentic-en)
      run_ask_case \
        "01_agentic_retrieval_en" \
        "English Azure agentic retrieval" \
        "What is agentic retrieval in Azure AI Search?" \
        "220"
      ;;
    demo2|2|agentic-zh)
      run_ask_case \
        "02_agentic_retrieval_zh" \
        "Chinese cross-language agentic retrieval" \
        "什么是智能体检索？" \
        "240"
      ;;
    demo3|3|workflow)
      run_ask_case \
        "03_anthropic_workflow_vs_agent" \
        "Anthropic workflow vs autonomous agent" \
        "为什么 Anthropic 建议优先使用 workflow，而不是一开始就构建复杂 autonomous agent？" \
        "260"
      ;;
    demo4|4|qwen-rag)
      run_ask_case \
        "04_qwen_agent_rag" \
        "Qwen-Agent RAG module" \
        "Qwen-Agent 的 RAG 模块支持什么能力？" \
        "240"
      ;;
    *)
      echo "Unknown demo: $name" >&2
      usage >&2
      exit 2
      ;;
  esac
}

main() {
  local action="${1:-}"
  case "$action" in
    ""|-h|--help|help)
      usage
      ;;
    list)
      list_demos
      ;;
    preflight)
      preflight
      ;;
    smoke)
      preflight
      run_search_smoke
      ;;
    all)
      preflight
      local status=0
      run_demo_by_name demo1 || status=$?
      run_demo_by_name demo2 || status=$?
      run_demo_by_name demo3 || status=$?
      run_demo_by_name demo4 || status=$?
      echo
      echo "All demo outputs are under: $OUT_DIR"
      exit "$status"
      ;;
    demo1|1|agentic-en|demo2|2|agentic-zh|demo3|3|workflow|demo4|4|qwen-rag)
      preflight
      run_demo_by_name "$action"
      ;;
    *)
      echo "Unknown action: $action" >&2
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
